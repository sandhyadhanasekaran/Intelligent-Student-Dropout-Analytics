"""
interventions.py - Module 6: record support given to a student and measure whether it worked.

Stored in a small SQLite file (data/interventions.db) so the history survives app restarts.
"""

import os
import sqlite3
from datetime import datetime

import numpy as np
import pandas as pd

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "interventions.db")

INTERVENTION_TYPES = [
    "Counselling session", "Academic mentoring / tutoring", "Attendance follow-up (call/visit)",
    "Financial aid / scholarship guidance", "Parent / guardian meeting",
    "LMS re-engagement outreach", "Peer buddy programme", "Health / wellbeing referral",
]

# Typical improvement used to pre-fill follow-up sliders and to build demo data
TYPICAL_GAIN = {
    "Counselling session": {"attendance": 8, "lms_logins_weekly": 2, "assignments_submitted": 8, "marks": 3},
    "Academic mentoring / tutoring": {"attendance": 4, "lms_logins_weekly": 2, "assignments_submitted": 14, "marks": 9},
    "Attendance follow-up (call/visit)": {"attendance": 16, "lms_logins_weekly": 1, "assignments_submitted": 4, "marks": 2},
    "Financial aid / scholarship guidance": {"attendance": 9, "lms_logins_weekly": 1, "assignments_submitted": 6, "marks": 3},
    "Parent / guardian meeting": {"attendance": 11, "lms_logins_weekly": 1, "assignments_submitted": 7, "marks": 3},
    "LMS re-engagement outreach": {"attendance": 3, "lms_logins_weekly": 5, "assignments_submitted": 12, "marks": 2},
    "Peer buddy programme": {"attendance": 7, "lms_logins_weekly": 2, "assignments_submitted": 8, "marks": 4},
    "Health / wellbeing referral": {"attendance": 10, "lms_logins_weekly": 2, "assignments_submitted": 6, "marks": 2},
}

COLUMNS = [
    "id", "student_id", "student_name", "intervention_type", "notes", "counsellor", "created_at",
    "risk_before", "engagement_before", "attendance_before", "lms_before", "assignments_before", "marks_before",
    "status", "followup_at",
    "risk_after", "engagement_after", "attendance_after", "lms_after", "assignments_after", "marks_after",
    "verdict",
]

SCHEMA = """
CREATE TABLE IF NOT EXISTS interventions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    student_id TEXT, student_name TEXT, intervention_type TEXT, notes TEXT, counsellor TEXT,
    created_at TEXT,
    risk_before REAL, engagement_before REAL, attendance_before REAL, lms_before REAL,
    assignments_before REAL, marks_before REAL,
    status TEXT DEFAULT 'Open', followup_at TEXT,
    risk_after REAL, engagement_after REAL, attendance_after REAL, lms_after REAL,
    assignments_after REAL, marks_after REAL,
    verdict TEXT
)
"""


def _conn():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.execute(SCHEMA)
    return conn


def verdict_for(risk_before, risk_after, eng_before, eng_after) -> str:
    """Effective / Slight improvement / No change / Worsened."""
    d_risk = risk_before - risk_after            # positive = risk went DOWN (good)
    d_eng = eng_after - eng_before               # positive = engagement went UP (good)
    if d_risk >= 10 or (d_risk >= 5 and d_eng >= 5):
        return "Effective"
    if d_risk >= 3 or (abs(d_risk) < 3 and d_eng >= 5):
        return "Slight improvement"
    if d_risk <= -3 or d_eng <= -5:
        return "Worsened"
    return "No change"


def log_intervention(student_id, student_name, intervention_type, notes, counsellor, snapshot: dict) -> int:
    """snapshot keys: risk, engagement, attendance, lms, assignments, marks (values BEFORE support)."""
    with _conn() as c:
        cur = c.execute(
            """INSERT INTO interventions (student_id, student_name, intervention_type, notes, counsellor,
               created_at, risk_before, engagement_before, attendance_before, lms_before,
               assignments_before, marks_before, status)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?, 'Open')""",
            (str(student_id), str(student_name), str(intervention_type), str(notes), str(counsellor),
             datetime.now().strftime("%Y-%m-%d %H:%M"),
             float(snapshot["risk"]), float(snapshot["engagement"]), float(snapshot["attendance"]),
             float(snapshot["lms"]), float(snapshot["assignments"]), float(snapshot["marks"])),
        )
        return int(cur.lastrowid)


def record_followup(intervention_id: int, after: dict) -> str:
    """after keys: risk, engagement, attendance, lms, assignments, marks. Returns the verdict."""
    with _conn() as c:
        row = c.execute("SELECT risk_before, engagement_before FROM interventions WHERE id=?",
                        (int(intervention_id),)).fetchone()
        if row is None:
            raise ValueError("Intervention not found")
        verdict = verdict_for(row[0], after["risk"], row[1], after["engagement"])
        c.execute(
            """UPDATE interventions SET status='Follow-up done', followup_at=?, risk_after=?,
               engagement_after=?, attendance_after=?, lms_after=?, assignments_after=?,
               marks_after=?, verdict=? WHERE id=?""",
            (datetime.now().strftime("%Y-%m-%d %H:%M"), after["risk"], after["engagement"],
             after["attendance"], after["lms"], after["assignments"], after["marks"],
             verdict, int(intervention_id)),
        )
    return verdict


def list_interventions() -> pd.DataFrame:
    with _conn() as c:
        df = pd.read_sql_query("SELECT * FROM interventions ORDER BY id DESC", c)
    if df.empty:
        return pd.DataFrame(columns=COLUMNS)
    df["risk_change"] = (df["risk_after"] - df["risk_before"]).round(1)
    df["engagement_change"] = (df["engagement_after"] - df["engagement_before"]).round(1)
    return df


def clear_all():
    with _conn() as c:
        c.execute("DELETE FROM interventions")
        c.execute("DELETE FROM sqlite_sequence WHERE name='interventions'")


def effectiveness_summary(df: pd.DataFrame) -> dict:
    done = df[df["status"] == "Follow-up done"] if len(df) else df
    if done is None or len(done) == 0:
        return {"logged": int(len(df)), "followed_up": 0, "effective_pct": 0.0,
                "avg_risk_drop": 0.0, "avg_engagement_gain": 0.0}
    return {
        "logged": int(len(df)),
        "followed_up": int(len(done)),
        "effective_pct": round(float(100 * done["verdict"].isin(["Effective", "Slight improvement"]).mean()), 1),
        "avg_risk_drop": round(float((done["risk_before"] - done["risk_after"]).mean()), 1),
        "avg_engagement_gain": round(float((done["engagement_after"] - done["engagement_before"]).mean()), 1),
    }


def by_type_summary(df: pd.DataFrame) -> pd.DataFrame:
    done = df[df["status"] == "Follow-up done"]
    if done.empty:
        return pd.DataFrame(columns=["intervention_type", "cases", "avg_risk_drop", "avg_engagement_gain", "success_%"])
    g = done.groupby("intervention_type")
    out = pd.DataFrame({
        "cases": g.size(),
        "avg_risk_drop": (g["risk_before"].mean() - g["risk_after"].mean()).round(1),
        "avg_engagement_gain": (g["engagement_after"].mean() - g["engagement_before"].mean()).round(1),
        "success_%": g["verdict"].apply(lambda s: round(100 * s.isin(["Effective", "Slight improvement"]).mean(), 0)),
    }).reset_index()
    return out.sort_values("avg_risk_drop", ascending=False)


def seed_demo(roster: pd.DataFrame, predict_fn, engagement_fn, n: int = 14, seed: int = 7) -> int:
    """
    Create demo history so the effectiveness charts are not empty.
    roster must hold: student_id, name, risk_score, attendance, marks, lms_logins_weekly,
    assignments_submitted, engagement_now. predict_fn(row_dict, overrides)->risk %;
    engagement_fn(att, lms, asg)->engagement.
    """
    rng = np.random.default_rng(seed)
    pool = roster.sort_values("risk_score", ascending=False).head(max(n * 2, n))
    chosen = pool.sample(min(n, len(pool)), random_state=seed)
    count = 0
    for _, r in chosen.iterrows():
        itype = INTERVENTION_TYPES[rng.integers(0, len(INTERVENTION_TYPES))]
        gain = TYPICAL_GAIN[itype]
        base = r.to_dict()
        before = {
            "risk": float(r["risk_score"]), "engagement": float(r["engagement_now"]),
            "attendance": float(r["attendance"]), "lms": float(r.get("lms_logins_weekly", 8)),
            "assignments": float(r.get("assignments_submitted", 75)), "marks": float(r["marks"]),
        }
        iid = log_intervention(r["student_id"], r["name"], itype,
                               "(demo) Auto-generated sample intervention", "Demo counsellor", before)
        if rng.random() < 0.85:  # most have a follow-up; a few stay open
            eff = rng.normal(0.55, 0.75)  # results vary: some help a lot, some do nothing
            att = float(np.clip(r["attendance"] + gain["attendance"] * eff, 0, 100))
            lms = float(np.clip(before["lms"] + gain["lms_logins_weekly"] * eff, 0, 30))
            asg = float(np.clip(before["assignments"] + gain["assignments_submitted"] * eff, 0, 100))
            mk = float(np.clip(r["marks"] + gain["marks"] * eff, 0, 100))
            risk_after = predict_fn(base, {"attendance": att, "lms_logins_weekly": lms,
                                           "assignments_submitted": asg, "marks": mk})
            record_followup(iid, {"risk": risk_after, "engagement": float(engagement_fn(att, lms, asg)),
                                  "attendance": att, "lms": lms, "assignments": asg, "marks": mk})
        count += 1
    return count
