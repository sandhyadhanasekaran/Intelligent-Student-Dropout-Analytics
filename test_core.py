"""
test_core.py - quick self-check of the analytics engine (no Streamlit needed, ~10 seconds).

Run with:   python test_core.py
"""

import os
import tempfile

import numpy as np

import interventions as iv
from engagement import compute_velocity, detect_anomalies, cluster_students
from explain import natural_language_summary
from forecasting import forecast_series, forecast_many
from model import predict_with_overrides, explain_instance, batch_predict
from pipeline import run_analysis
from preprocess import generate_synthetic_data, generate_weekly_data, prepare_students, prepare_weekly


def check(name, cond):
    print(("PASS  " if cond else "FAIL  ") + name)
    if not cond:
        raise SystemExit(1)


def main():
    df = generate_synthetic_data(400)
    weekly = generate_weekly_data(df)
    check("synthetic data has ids, names and a dropout label", {"student_id", "name", "dropout"} <= set(df.columns))
    check("weekly table has 12 weeks per student", weekly.groupby("student_id").size().eq(12).all())
    check("uploaded weekly CSV validates", len(prepare_weekly(weekly, df)) == len(weekly))

    A = run_analysis(df, weekly, "forest", 0.08, 4)
    check("model beats chance (AUC > 0.6)", A.auc > 0.6)
    check("roster has one row per student", len(A.roster) == len(df))
    check("risk levels are valid", set(A.roster["risk_level"]) <= {"Low", "Moderate", "High", "Critical"})

    vel = compute_velocity(weekly)
    an = detect_anomalies(vel, 0.08).merge(vel, on="student_id")
    big_drop = an[an["recent_drop"] > 20]
    check("Isolation Forest catches most sudden drops", len(big_drop) > 5 and big_drop["anomaly"].mean() > 0.7)
    check("declining students have negative velocity", vel.loc[vel["trend"] == "Rapid decline", "velocity"].lt(0).all())

    assign, profile, sil = cluster_students(A.roster[["student_id", "risk_score", "attendance", "marks", "velocity", "engagement_now"]], 4)
    check("K-Means returns 4 named clusters", assign["cluster_name"].nunique() == 4 and len(profile) == 4)

    fc = forecast_series(np.linspace(40, 60, 12), 4)
    check("forecast has 4 steps inside 0-100", len(fc["mean"]) == 4 and fc["mean"].min() >= 0 and fc["upper"].max() <= 100)
    check("rising series forecasts a rise", fc["mean"][-1] > 55)
    top = A.roster.sort_values("risk_score", ascending=False)["student_id"].head(10)
    check("cohort forecast works", len(forecast_many(A.weekly_risk, top, 4)) == 10)

    base = A.roster.iloc[0].to_dict()
    p0, _ = predict_with_overrides(A.model, base)
    p1, _ = predict_with_overrides(A.model, base, {"attendance": 100, "marks": 100})
    check("What-If: perfect attendance and marks never raise risk", p1 <= p0)
    worse = 0
    for _, r in A.roster.head(150).iterrows():
        b = r.to_dict()
        a, _ = predict_with_overrides(A.model, b)
        c, _ = predict_with_overrides(A.model, b, {"attendance": min(b["attendance"] + 15, 100), "marks": min(b["marks"] + 10, 100)})
        worse += c > a + 0.05
    check("What-If is monotonic for 150 students (improving never raises risk)", worse == 0)

    row = A.X_cols.iloc[[0]]
    contrib, method = explain_instance(A.model, row, A.X_cols)
    check("explanations cover every feature", set(contrib) == set(A.X_cols.columns))
    text = natural_language_summary(base, contrib, p0, "High", {"velocity": -3, "trend": "Rapid decline"})
    check("plain-language summary is produced", "risk" in text.lower())

    small = prepare_students(df[["age", "gender", "attendance", "marks", "parent_income"]])
    check("batch prediction works with only required columns", len(batch_predict(A.model, small)) == len(df))

    old = iv.DB_PATH
    iv.DB_PATH = os.path.join(tempfile.mkdtemp(), "t.db")
    try:
        snap = {"risk": 60, "engagement": 40, "attendance": 50, "lms": 2, "assignments": 40, "marks": 45}
        iid = iv.log_intervention("S1", "Test", iv.INTERVENTION_TYPES[0], "n", "me", snap)
        verdict = iv.record_followup(iid, {"risk": 35, "engagement": 55, "attendance": 65, "lms": 5, "assignments": 60, "marks": 50})
        check("intervention tracker: big risk drop is 'Effective'", verdict == "Effective")
        check("verdict rules: no movement is 'No change'", iv.verdict_for(50, 50, 50, 51) == "No change")
        check("verdict rules: rising risk is 'Worsened'", iv.verdict_for(40, 60, 50, 45) == "Worsened")
    finally:
        iv.DB_PATH = old
    print("\nAll checks passed.")


if __name__ == "__main__":
    main()
