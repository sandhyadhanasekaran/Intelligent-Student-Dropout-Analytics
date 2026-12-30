"""
model.py - dropout risk prediction (Module 3) + explainability helpers (SHAP).

Backwards compatible with the original project: train_model / predict_student_risk /
batch_predict / compute_shap_values / get_available_features / EXTENDED_FEATURE_COLS.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except Exception:
    XGBOOST_AVAILABLE = False

FEATURE_COLS = [
    "age", "gender", "attendance", "marks", "parent_income",
    "engagement_score", "financial_stress", "academic_risk_combo", "income_bracket",
]
EXTENDED_FEATURE_COLS = FEATURE_COLS + [
    "lms_logins_weekly", "assignments_submitted",
    "days_since_last_login", "peer_interaction_score",
]

# Domain knowledge given to the model: -1 = "higher value can only LOWER the risk",
# +1 = "higher value can only RAISE the risk". Keeps the What-If simulator trustworthy
# (e.g. improving attendance can never make the predicted risk go up).
MONOTONIC_DIRECTION = {
    "attendance": -1, "marks": -1, "engagement_score": -1, "lms_logins_weekly": -1,
    "assignments_submitted": -1, "peer_interaction_score": -1, "parent_income": -1, "income_bracket": -1,
    "days_since_last_login": 1, "academic_risk_combo": 1, "financial_stress": 1,
}

LEVELS = ["Low", "Moderate", "High", "Critical"]
LEVEL_BINS = [-0.001, 0.3, 0.5, 0.7, 1.001]


def get_available_features(df):
    """Return whichever feature columns exist in the dataframe."""
    available = [c for c in EXTENDED_FEATURE_COLS if c in df.columns]
    if not available:
        available = [c for c in FEATURE_COLS if c in df.columns]
    return available


def _final_estimator(model):
    return list(model.named_steps.values())[-1] if hasattr(model, "named_steps") else model


def model_features(model, df=None):
    """The exact feature list (and order) the fitted model was trained on."""
    names = getattr(model, "feature_names_in_", None)
    if names is None:
        names = getattr(_final_estimator(model), "feature_names_in_", None)
    if names is not None:
        return list(names)
    return get_available_features(df) if df is not None else []


def _design_matrix(model, df):
    feats = model_features(model, df)
    return df.reindex(columns=feats, fill_value=0).fillna(0)


# ─────────────────────────────────────────────────────────────────────────────
# Training
# ─────────────────────────────────────────────────────────────────────────────
def train_model(df, model_type="forest"):
    feature_cols = get_available_features(df)
    X = df[feature_cols]
    y = df["dropout"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    cst = [MONOTONIC_DIRECTION.get(c, 0) for c in feature_cols]

    def build(cls, **kw):
        """Try with monotonic constraints; very old scikit-learn versions fall back to unconstrained."""
        try:
            return cls(monotonic_cst=cst, **kw)
        except TypeError:
            return cls(**kw)

    if model_type == "logistic":
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
    elif model_type == "tree":
        model = build(DecisionTreeClassifier, max_depth=5, random_state=42)
    elif model_type == "xgboost" and XGBOOST_AVAILABLE:
        model = XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.1, eval_metric="logloss",
                              random_state=42, monotone_constraints=tuple(cst))
    elif model_type == "gradient":
        model = HistGradientBoostingClassifier(max_iter=100, max_depth=4, learning_rate=0.1,
                                               monotonic_cst=cst, random_state=42)
    else:  # default: Random Forest
        model = build(RandomForestClassifier, n_estimators=150, max_depth=6, random_state=42, n_jobs=-1)

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    probs = model.predict_proba(X_test)[:, 1]
    accuracy = accuracy_score(y_test, predictions)
    auc = roc_auc_score(y_test, probs)
    cm = confusion_matrix(y_test, predictions)
    report = classification_report(y_test, predictions, zero_division=0)
    return model, accuracy, auc, cm, report, X[feature_cols]


# ─────────────────────────────────────────────────────────────────────────────
# Prediction
# ─────────────────────────────────────────────────────────────────────────────
def risk_level_from_prob(prob: float) -> str:
    if prob >= 0.7:
        return "Critical"
    if prob >= 0.5:
        return "High"
    if prob >= 0.3:
        return "Moderate"
    return "Low"


def predict_student_risk(model, student_data: pd.DataFrame):
    """Returns (predicted_label, probability_percent, risk_level)."""
    X = _design_matrix(model, student_data)
    prob = float(model.predict_proba(X)[0][1])
    return int(prob >= 0.5), round(prob * 100, 1), risk_level_from_prob(prob)


def batch_predict(model, df: pd.DataFrame):
    """Run predictions on a whole dataframe, return a copy with risk columns added."""
    probs = model.predict_proba(_design_matrix(model, df))[:, 1]
    out = df.copy()
    out["risk_score"] = (probs * 100).round(1)
    out["risk_level"] = pd.cut(probs, bins=LEVEL_BINS, labels=LEVELS).astype(str)
    out["predicted_dropout"] = (probs >= 0.5).astype(int)
    return out


def predict_with_overrides(model, base_row: dict, overrides: dict | None = None):
    """
    What-If engine: take a student's current row, change some values, re-predict.
    Derived features (engagement_score, academic_risk_combo) are recomputed automatically.
    Returns (probability_percent, risk_level).
    """
    row = {**base_row, **(overrides or {})}
    row["engagement_score"] = ((row["attendance"] / 100) * 0.5 + (row["marks"] / 100) * 0.5) * 100
    row["academic_risk_combo"] = int(row["attendance"] < 60) + int(row["marks"] < 50)
    feats = model_features(model)
    X = pd.DataFrame([[row.get(f, 0) for f in feats]], columns=feats)
    prob = float(model.predict_proba(X)[0][1])
    return round(prob * 100, 1), risk_level_from_prob(prob)


# ─────────────────────────────────────────────────────────────────────────────
# Explainability (SHAP with a model-agnostic fallback)
# ─────────────────────────────────────────────────────────────────────────────
def occlusion_contributions(model, X_row: pd.DataFrame, background: pd.DataFrame | None = None):
    """
    Model-agnostic, SIGNED contribution of each feature for one student:
    replace the feature by a typical (median) value and see how much the risk changes.
    Positive = pushes risk UP for this student.
    """
    X_row = X_row.iloc[[0]].astype(float)   # float so medians can be swapped in (int columns would reject them)
    base = background.median() if background is not None else X_row.iloc[0] * 0
    base = base.reindex(X_row.columns).fillna(0)
    p_full = float(model.predict_proba(X_row)[0][1])
    variants = pd.concat([X_row] * len(X_row.columns), ignore_index=True)
    for i, col in enumerate(X_row.columns):
        variants.loc[i, col] = base[col]
    p_var = model.predict_proba(variants)[:, 1]
    return {col: float(p_full - p_var[i]) for i, col in enumerate(X_row.columns)}


def explain_instance(model, X_row: pd.DataFrame, background: pd.DataFrame | None = None):
    """Returns (contributions_dict, method_name). Uses real SHAP when available."""
    est = _final_estimator(model)
    if est is model:  # tree models only; pipelines (logistic) use the fallback
        try:
            import shap
            explainer = shap.TreeExplainer(model)
            sv = explainer.shap_values(X_row)
            if isinstance(sv, list):
                sv = sv[1]
            sv = np.asarray(sv)
            if sv.ndim == 3:
                sv = sv[:, :, 1]
            return dict(zip(X_row.columns, map(float, sv[0]))), "SHAP (TreeExplainer)"
        except Exception:
            pass
    return occlusion_contributions(model, X_row, background), "SHAP-style occlusion (install `shap` for exact values)"


def compute_shap_values(model, X_sample, background=None):
    """Original API: returns {feature: contribution}."""
    return explain_instance(model, X_sample, background)[0]


def global_importance(model, X: pd.DataFrame, max_rows=200):
    """Mean |SHAP| per feature if shap is installed, else the model's own importances."""
    try:
        import shap
        sample = X.sample(min(max_rows, len(X)), random_state=0)
        sv = shap.TreeExplainer(model).shap_values(sample)
        if isinstance(sv, list):
            sv = sv[1]
        sv = np.asarray(sv)
        if sv.ndim == 3:
            sv = sv[:, :, 1]
        return pd.Series(np.abs(sv).mean(0), index=sample.columns).sort_values(), "Mean |SHAP value|"
    except Exception:
        pass
    est = _final_estimator(model)
    if hasattr(est, "feature_importances_"):
        return pd.Series(est.feature_importances_, index=X.columns).sort_values(), "Model feature importance"
    if hasattr(est, "coef_"):
        return pd.Series(np.abs(est.coef_[0]), index=X.columns).sort_values(), "|Coefficient| (scaled)"
    try:  # model-agnostic: average |occlusion contribution| over a sample of students
        sample = X.sample(min(60, len(X)), random_state=0)
        rows = [occlusion_contributions(model, sample.iloc[[i]], X) for i in range(len(sample))]
        return pd.DataFrame(rows).abs().mean().sort_values(), "Mean |contribution| (occlusion)"
    except Exception:
        return None, ""
