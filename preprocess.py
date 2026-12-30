"""
preprocess.py - data loading, cleaning, feature engineering and demo-data generation.

Two kinds of data are used by the system:
  1. STUDENT table  (one row per student)  : static + latest behavioural features + `dropout` label
  2. WEEKLY table   (one row per student-week): attendance, LMS logins, assignment submission rate
     -> this is what powers Engagement Velocity, Isolation Forest, ARIMA forecasting.
"""

import numpy as np
import pandas as pd

FIRST_NAMES = [
    "Aarav", "Ananya", "Arjun", "Divya", "Ishaan", "Kavya", "Karthik", "Meera", "Nikhil", "Priya",
    "Rahul", "Riya", "Sanjay", "Sneha", "Vikram", "Lakshmi", "Harish", "Pooja", "Suresh", "Deepa",
    "Naveen", "Anjali", "Gokul", "Keerthi", "Manoj", "Nithya", "Prakash", "Revathi", "Sathish", "Tamil",
    "Vijay", "Yamini", "Bala", "Charan", "Dhanush", "Elango", "Fathima", "Gayathri", "Hari", "Indira",
]

WEEKLY_REQUIRED = ["student_id", "week", "attendance"]


# ─────────────────────────────────────────────────────────────────────────────
# Feature engineering (shared by training, batch upload and single-student input)
# ─────────────────────────────────────────────────────────────────────────────
def encode_gender(series: pd.Series) -> pd.Series:
    """Male -> 1, Female -> 0. Works for text, already-numeric or missing values."""
    if pd.api.types.is_numeric_dtype(series):
        return series.fillna(0).astype(int)
    mapped = series.astype(str).str.strip().str.lower().map(
        {"m": 1, "male": 1, "1": 1, "f": 0, "female": 0, "0": 0}
    )
    return mapped.fillna(0).astype(int)


def add_engineered_features(df: pd.DataFrame, income_q25=None) -> pd.DataFrame:
    """Create engagement_score, financial_stress, academic_risk_combo, income_bracket."""
    df = df.copy()
    if "gender" in df.columns:
        df["gender"] = encode_gender(df["gender"])

    df["engagement_score"] = ((df["attendance"] / 100) * 0.5 + (df["marks"] / 100) * 0.5) * 100

    if income_q25 is None:
        income_q25 = df["parent_income"].quantile(0.25)
    df["financial_stress"] = (df["parent_income"] < income_q25).astype(int)

    df["academic_risk_combo"] = (df["attendance"] < 60).astype(int) + (df["marks"] < 50).astype(int)

    df["income_bracket"] = (
        pd.cut(df["parent_income"], bins=[0, 20000, 50000, np.inf], labels=[0, 1, 2])
        .astype(float)
        .fillna(0)
    )
    return df


def derive_row_features(profile: dict, income_q25: float) -> dict:
    """Same engineered features, for ONE student typed in by hand."""
    p = dict(profile)
    p["engagement_score"] = ((p["attendance"] / 100) * 0.5 + (p["marks"] / 100) * 0.5) * 100
    p["financial_stress"] = int(p["parent_income"] < income_q25)
    p["academic_risk_combo"] = int(p["attendance"] < 60) + int(p["marks"] < 50)
    p["income_bracket"] = 0 if p["parent_income"] < 20000 else (1 if p["parent_income"] < 50000 else 2)
    return p


def ensure_identity(df: pd.DataFrame) -> pd.DataFrame:
    """Guarantee `student_id` and `name` columns exist."""
    df = df.copy()
    if "student_id" not in df.columns:
        df.insert(0, "student_id", [f"S{i + 1:04d}" for i in range(len(df))])
    df["student_id"] = df["student_id"].astype(str)
    if "name" not in df.columns:
        df.insert(1, "name", df["student_id"])
    return df


def prepare_students(df: pd.DataFrame) -> pd.DataFrame:
    """Clean an uploaded or generated student table so every other module can trust it."""
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    needed = ["age", "gender", "attendance", "marks", "parent_income"]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"CSV is missing required column(s): {', '.join(missing)}")

    for col in df.select_dtypes(include="number").columns:
        if df[col].isna().any():                     # only touch columns that really have gaps
            df[col] = df[col].astype(float).fillna(df[col].mean())
    df = ensure_identity(df)
    df = df.drop_duplicates(subset="student_id", keep="first")
    df = add_engineered_features(df)
    return df.reset_index(drop=True)


def load_and_clean_data(path):
    """Backwards-compatible loader (CSV path or file-like object)."""
    return prepare_students(pd.read_csv(path))


# ─────────────────────────────────────────────────────────────────────────────
# Synthetic demo data
# ─────────────────────────────────────────────────────────────────────────────
def generate_synthetic_data(n=400, seed=42) -> pd.DataFrame:
    """Rich synthetic student dataset for demo purposes."""
    rng = np.random.default_rng(seed)

    age = rng.integers(16, 28, n)
    gender = rng.integers(0, 2, n)
    attendance = rng.normal(68, 18, n).clip(0, 100)
    marks = rng.normal(60, 18, n).clip(0, 100)
    parent_income = rng.lognormal(10, 0.6, n).clip(5000, 100000)

    lms_logins_weekly = rng.normal(8, 4, n).clip(0, 30).astype(int)
    assignments_submitted = rng.normal(75, 20, n).clip(0, 100)
    days_since_last_login = rng.exponential(5, n).clip(0, 60).astype(int)
    peer_interaction_score = rng.normal(60, 20, n).clip(0, 100)

    dropout_prob = (
        (attendance < 60) * 0.35
        + (marks < 50) * 0.30
        + (parent_income < 15000) * 0.15
        + (lms_logins_weekly < 3) * 0.10
        + (days_since_last_login > 14) * 0.10
    ).clip(0, 1)
    dropout = (rng.random(n) < dropout_prob).astype(int)

    initials = np.array(list("ABCDEFGHJKLMNPRSTV"))
    names = [
        f"{FIRST_NAMES[rng.integers(0, len(FIRST_NAMES))]} {initials[rng.integers(0, len(initials))]}."
        for _ in range(n)
    ]

    df = pd.DataFrame({
        "student_id": [f"S{i + 1:04d}" for i in range(n)],
        "name": names,
        "age": age,
        "gender": gender,
        "attendance": attendance.round(1),
        "marks": marks.round(1),
        "parent_income": parent_income.round(0).astype(int),
        "lms_logins_weekly": lms_logins_weekly,
        "assignments_submitted": assignments_submitted.round(1),
        "days_since_last_login": days_since_last_login,
        "peer_interaction_score": peer_interaction_score.round(1),
        "dropout": dropout,
    })
    return prepare_students(df)


def generate_weekly_data(df: pd.DataFrame, weeks=12, seed=42) -> pd.DataFrame:
    """
    Build a week-by-week behaviour history that ENDS at each student's current values.

    - students who dropped out show a gradual decline (silent disengagement)
    - ~7% of the other students show a SUDDEN drop in the last 2 weeks
      (these are what the Isolation Forest should catch)
    """
    rng = np.random.default_rng(seed + 1)
    n = len(df)
    att_now = df["attendance"].to_numpy(float)
    lms_now = df["lms_logins_weekly"].to_numpy(float) if "lms_logins_weekly" in df else np.full(n, 8.0)
    asg_now = df["assignments_submitted"].to_numpy(float) if "assignments_submitted" in df else np.full(n, 75.0)
    dropout = df["dropout"].to_numpy(int) if "dropout" in df else np.zeros(n, dtype=int)

    decline = np.where(dropout == 1, rng.uniform(8, 35, n), rng.uniform(-6, 8, n))
    sudden = (dropout == 0) & (rng.random(n) < 0.07)

    prog = np.linspace(0, 1, weeks)[None, :]

    def path(now, delta, noise):
        start = now + delta
        return start[:, None] + (now - start)[:, None] * prog + rng.normal(0, noise, (n, weeks))

    att = path(att_now, decline, 2.5)
    lms = path(lms_now, decline * 0.15, 0.8)
    asg = path(asg_now, decline * 0.8, 4.0)

    k = int(sudden.sum())
    if k and weeks > 3:
        att[sudden, : weeks - 2] = (att_now[sudden] + rng.uniform(25, 40, k))[:, None] + rng.normal(0, 2, (k, weeks - 2))
        lms[sudden, : weeks - 2] = (lms_now[sudden] + rng.uniform(4, 8, k))[:, None] + rng.normal(0, 0.6, (k, weeks - 2))
        asg[sudden, : weeks - 2] = (asg_now[sudden] + rng.uniform(20, 35, k))[:, None] + rng.normal(0, 3, (k, weeks - 2))

    weekly = pd.DataFrame({
        "student_id": np.repeat(df["student_id"].to_numpy(), weeks),
        "week": np.tile(np.arange(1, weeks + 1), n),
        "attendance": att.clip(0, 100).round(1).ravel(),
        "lms_logins_weekly": lms.clip(0, 30).round().astype(int).ravel(),
        "assignments_submitted": asg.clip(0, 100).round(1).ravel(),
    })
    return weekly


def prepare_weekly(weekly: pd.DataFrame, students: pd.DataFrame) -> pd.DataFrame:
    """Validate an uploaded weekly CSV and fill optional columns from the student table."""
    w = weekly.copy()
    w.columns = [str(c).strip() for c in w.columns]
    missing = [c for c in WEEKLY_REQUIRED if c not in w.columns]
    if missing:
        raise ValueError(f"Weekly CSV is missing required column(s): {', '.join(missing)}")
    w["student_id"] = w["student_id"].astype(str)
    w = w[w["student_id"].isin(students["student_id"])]
    static = students.set_index("student_id")
    if "lms_logins_weekly" not in w.columns:
        w["lms_logins_weekly"] = w["student_id"].map(static["lms_logins_weekly"]) if "lms_logins_weekly" in static else 8
    if "assignments_submitted" not in w.columns:
        w["assignments_submitted"] = w["student_id"].map(static["assignments_submitted"]) if "assignments_submitted" in static else 75
    w = w.sort_values(["student_id", "week"]).reset_index(drop=True)
    counts = w.groupby("student_id")["week"].count()
    if counts.empty or counts.max() < 4:
        raise ValueError("Weekly CSV needs at least 4 weeks of data per student.")
    return w[["student_id", "week", "attendance", "lms_logins_weekly", "assignments_submitted"]]


def fill_missing_history(students: pd.DataFrame, weekly: pd.DataFrame, min_weeks: int = 4):
    """
    Every student needs a weekly history for velocity / forecasting. Students with fewer than `min_weeks`
    recorded weeks get a FLAT history at their current values ("assumed stable"), so nothing crashes
    and they simply show zero velocity. Returns (weekly, number_of_students_filled).
    """
    have = weekly.groupby("student_id")["week"].nunique() if len(weekly) else pd.Series(dtype=int)
    enough = set(have[have >= min_weeks].index)
    short = students[~students["student_id"].isin(enough)]
    if short.empty:
        return weekly, 0
    weeks = int(weekly["week"].max()) if len(weekly) else 12
    flat = pd.DataFrame({
        "student_id": np.repeat(short["student_id"].to_numpy(), weeks),
        "week": np.tile(np.arange(1, weeks + 1), len(short)),
        "attendance": np.repeat(short["attendance"].to_numpy(float), weeks),
        "lms_logins_weekly": np.repeat(short["lms_logins_weekly"].to_numpy(float) if "lms_logins_weekly" in short else np.full(len(short), 8.0), weeks),
        "assignments_submitted": np.repeat(short["assignments_submitted"].to_numpy(float) if "assignments_submitted" in short else np.full(len(short), 75.0), weeks),
    })
    keep = weekly[weekly["student_id"].isin(enough)]
    out = pd.concat([keep, flat], ignore_index=True).sort_values(["student_id", "week"]).reset_index(drop=True)
    return out, int(len(short))
