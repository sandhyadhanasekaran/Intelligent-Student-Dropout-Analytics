"""
engagement.py - Module 4: Engagement and Behaviour Analysis.

  (a) Engagement Velocity   - speed + direction of change in weekly engagement
  (b) Isolation Forest      - detects sudden / unusual behaviour changes (unsupervised)
  (c) K-Means clustering    - groups students with similar risk patterns
"""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

# ─────────────────────────────────────────────────────────────────────────────
# (a) Engagement Velocity
# ─────────────────────────────────────────────────────────────────────────────
LMS_FULL_ENGAGEMENT = 10  # logins/week that count as "fully engaged"


def engagement_index(attendance, lms_logins, assignments):
    """0-100 engagement score from the three behavioural signals."""
    lms_part = np.clip(np.asarray(lms_logins, float) / LMS_FULL_ENGAGEMENT, 0, 1) * 100
    return 0.4 * np.asarray(attendance, float) + 0.3 * lms_part + 0.3 * np.asarray(assignments, float)


def add_engagement(weekly: pd.DataFrame) -> pd.DataFrame:
    w = weekly.copy().sort_values(["student_id", "week"])
    w["engagement"] = engagement_index(w["attendance"], w["lms_logins_weekly"], w["assignments_submitted"])
    return w


def _matrix(weekly, col):
    m = weekly.pivot(index="student_id", columns="week", values=col).sort_index(axis=1)
    return m.ffill(axis=1).bfill(axis=1)


def _slope(matrix: pd.DataFrame, window: int) -> np.ndarray:
    """Least-squares slope (points per week) over the last `window` weeks, per student."""
    arr = matrix.iloc[:, -window:].to_numpy(float)
    w = arr.shape[1]
    if w < 2:
        return np.zeros(len(arr))
    x = np.arange(w) - (w - 1) / 2
    return ((arr - arr.mean(axis=1, keepdims=True)) * x).sum(axis=1) / (x ** 2).sum()


def trend_label(v: float) -> str:
    if v <= -3:
        return "Rapid decline"
    if v <= -1:
        return "Declining"
    if v < 1:
        return "Stable"
    return "Improving"


def compute_velocity(weekly: pd.DataFrame, window: int = 4) -> pd.DataFrame:
    """
    One row per student:
      velocity          points/week slope of engagement over the last `window` weeks (negative = falling)
      engagement_now    mean engagement of the last 2 weeks
      recent_drop       (baseline weeks) - (last 2 weeks): large positive = sudden fall
      volatility        std-dev of week-to-week changes
      attendance_velocity / lms_velocity / assignment_velocity
    """
    w = add_engagement(weekly)
    E = _matrix(w, "engagement")
    A = _matrix(w, "attendance")
    L = _matrix(w, "lms_logins_weekly")
    S = _matrix(w, "assignments_submitted")

    n_weeks = E.shape[1]
    last2 = E.iloc[:, -2:].mean(axis=1)
    if n_weeks >= 6:
        base = E.iloc[:, -6:-2].mean(axis=1)
    else:
        base = E.iloc[:, : max(n_weeks - 2, 1)].mean(axis=1)

    out = pd.DataFrame({
        "student_id": E.index,
        "velocity": _slope(E, window).round(2),
        "engagement_now": last2.to_numpy().round(1),
        "recent_drop": (base - last2).to_numpy().round(1),
        "volatility": E.diff(axis=1).std(axis=1).fillna(0).to_numpy().round(2),
        "attendance_velocity": _slope(A, window).round(2),
        "lms_velocity": _slope(L, window).round(2),
        "assignment_velocity": _slope(S, window).round(2),
    }).reset_index(drop=True)
    out["trend"] = out["velocity"].map(trend_label)
    return out


# ─────────────────────────────────────────────────────────────────────────────
# (b) Isolation Forest - sudden behaviour change
# ─────────────────────────────────────────────────────────────────────────────
ANOMALY_FEATURES = ["velocity", "recent_drop", "volatility", "engagement_now",
                    "attendance_velocity", "lms_velocity"]


def detect_anomalies(vel: pd.DataFrame, contamination: float = 0.08, seed: int = 42) -> pd.DataFrame:
    """
    Isolation Forest isolates 'odd' students in very few random splits.
    Returns student_id, anomaly (bool), anomaly_score (0-100, higher = more unusual), anomaly_type.
    """
    X = StandardScaler().fit_transform(vel[ANOMALY_FEATURES].fillna(0))
    iso = IsolationForest(n_estimators=200, contamination=contamination, random_state=seed)
    pred = iso.fit_predict(X)
    raw = -iso.score_samples(X)
    score = (raw - raw.min()) / (raw.max() - raw.min() + 1e-9) * 100
    is_anom = pred == -1
    declining = (vel["recent_drop"].to_numpy() > 5) | (vel["velocity"].to_numpy() < -1)
    kind = np.where(~is_anom, "Normal", np.where(declining, "Sudden decline", "Unusual pattern"))
    return pd.DataFrame({
        "student_id": vel["student_id"].to_numpy(),
        "anomaly": is_anom,
        "anomaly_score": score.round(1),
        "anomaly_type": kind,
    })


# ─────────────────────────────────────────────────────────────────────────────
# (c) K-Means - risk-pattern clusters
# ─────────────────────────────────────────────────────────────────────────────
CLUSTER_FEATURES = ["risk_score", "velocity", "engagement_now", "attendance", "marks"]

_TRAIT_TEXT = {
    "attendance": ("low attendance", "Attendance mentoring and barrier check (transport, health, work)"),
    "marks": ("low marks", "Academic tutoring / catch-up plan"),
    "engagement_now": ("low engagement", "Re-engagement outreach (instructor check-in, LMS nudges)"),
    "velocity": ("falling engagement", "Early check-in: engagement is dropping week by week"),
    "risk_score": ("high predicted risk", "Counsellor meeting and personalised intervention plan"),
}


def silhouette_scan(frame: pd.DataFrame, ks=range(2, 7), seed: int = 42) -> pd.DataFrame:
    X = StandardScaler().fit_transform(frame[CLUSTER_FEATURES].fillna(0))
    rows = []
    for k in ks:
        if k < len(frame):
            labels = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(X)
            rows.append({"k": k, "silhouette": round(float(silhouette_score(X, labels)), 3)})
    return pd.DataFrame(rows)


def cluster_students(frame: pd.DataFrame, k: int = 4, seed: int = 42):
    """
    frame needs: student_id + CLUSTER_FEATURES.
    Returns (assign_df, profile_df, silhouette). assign_df has cluster_name, pc1, pc2.
    """
    k = int(min(max(k, 2), 6, len(frame) - 1))
    scaler = StandardScaler()
    X = scaler.fit_transform(frame[CLUSTER_FEATURES].fillna(0))
    km = KMeans(n_clusters=k, n_init=10, random_state=seed)
    labels = km.fit_predict(X)
    sil = float(silhouette_score(X, labels)) if k > 1 else 0.0

    work = frame.copy()
    work["cluster_id"] = labels
    order = work.groupby("cluster_id")["risk_score"].mean().sort_values().index.tolist()

    means = work.groupby("cluster_id")[CLUSTER_FEATURES].mean()
    g_mean, g_std = frame[CLUSTER_FEATURES].mean(), frame[CLUSTER_FEATURES].std().replace(0, 1)
    z = (means - g_mean) / g_std

    def describe(cid):
        """Name + trait + support focus, derived from the cluster's real statistics."""
        risk, vel = means.loc[cid, "risk_score"], means.loc[cid, "velocity"]
        zr = z.loc[cid]
        bad = {"attendance": -zr["attendance"], "marks": -zr["marks"],
               "engagement_now": -zr["engagement_now"], "velocity": -zr["velocity"]}
        key = max(bad, key=bad.get)
        has_trait = bad[key] >= 0.4
        if vel <= -3:
            return "Silent decliners", "engagement falling fast although risk looks low", \
                "Early check-in now: engagement is dropping week by week"
        if risk >= 60:
            base = "Critical pattern"
        elif risk >= 35:
            base = "At-risk"
        elif risk >= 15 or vel <= -1:
            base = "Watchlist"
        else:
            base = "Stable"
        if base == "Stable":
            return base, "healthy engagement and low risk", "Routine monitoring"
        if has_trait:
            trait, focus = _TRAIT_TEXT[key]
        else:
            trait, focus = "close to the cohort average", "Light-touch check-ins"
        return base, trait, focus

    info = {cid: describe(cid) for cid in order}
    # make names unique: if two clusters share a base name, add the trait
    base_counts = pd.Series([v[0] for v in info.values()]).value_counts()
    names = {}
    for cid in order:
        base, trait, _ = info[cid]
        names[cid] = f"{base} - {trait}" if base_counts[base] > 1 else base
    seen = {}
    for cid in order:  # still identical (e.g. two 'Stable' groups)? number them
        seen[names[cid]] = seen.get(names[cid], 0) + 1
        if list(names.values()).count(names[cid]) > 1:
            names[cid] = f"{names[cid]} #{seen[names[cid]]}"
    work["cluster_name"] = work["cluster_id"].map(names)

    prof_rows = []
    for cid in order:
        _, trait, focus = info[cid]
        prof_rows.append({
            "cluster": names[cid],
            "students": int((work["cluster_id"] == cid).sum()),
            "avg_risk_%": round(means.loc[cid, "risk_score"], 1),
            "avg_engagement": round(means.loc[cid, "engagement_now"], 1),
            "avg_velocity": round(means.loc[cid, "velocity"], 2),
            "avg_attendance": round(means.loc[cid, "attendance"], 1),
            "avg_marks": round(means.loc[cid, "marks"], 1),
            "main_trait": trait,
            "suggested_support": focus,
        })
    profile = pd.DataFrame(prof_rows)

    pcs = PCA(n_components=2, random_state=seed).fit_transform(X)
    assign = work[["student_id", "cluster_id", "cluster_name"]].copy()
    assign["pc1"], assign["pc2"] = pcs[:, 0], pcs[:, 1]
    return assign, profile, sil
