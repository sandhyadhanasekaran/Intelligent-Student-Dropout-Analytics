"""
pipeline.py - runs the whole analytics chain once and returns one `Analysis` object.

    data -> preprocessing -> Random Forest risk -> engagement velocity -> Isolation Forest
         -> K-Means -> weekly risk series (for ARIMA) -> master roster

Kept free of Streamlit code so it can be unit-tested and reused from notebooks.
"""

from dataclasses import dataclass, field

import pandas as pd

from engagement import (add_engagement, cluster_students, compute_velocity, detect_anomalies)
from forecasting import weekly_risk_table
from model import batch_predict, train_model


@dataclass
class Analysis:
    model: object
    accuracy: float
    auc: float
    cm: object
    report: str
    X_cols: pd.DataFrame
    df_predicted: pd.DataFrame
    roster: pd.DataFrame          # one row per student with EVERYTHING (risk, velocity, anomaly, cluster)
    weekly: pd.DataFrame          # weekly behaviour + engagement
    weekly_risk: pd.DataFrame     # weekly model risk (input to ARIMA)
    velocity: pd.DataFrame
    anomalies: pd.DataFrame
    cluster_assign: pd.DataFrame
    cluster_profile: pd.DataFrame
    silhouette: float
    income_q25: float
    meta: dict = field(default_factory=dict)


def run_analysis(df: pd.DataFrame, weekly: pd.DataFrame, model_type: str = "forest",
                 contamination: float = 0.08, k_clusters: int = 4) -> Analysis:
    if "dropout" not in df.columns:
        raise ValueError("The student CSV needs a `dropout` column (1 = dropped out, 0 = retained) to train the model.")
    if df["dropout"].nunique() < 2:
        raise ValueError("`dropout` must contain both 0 and 1 values to train the model.")

    model, accuracy, auc, cm, report, X_cols = train_model(df, model_type=model_type)
    df_pred = batch_predict(model, df)

    weekly_e = add_engagement(weekly)
    weekly_risk = weekly_risk_table(model, df, weekly)
    vel = compute_velocity(weekly)
    anomalies = detect_anomalies(vel, contamination=contamination)

    frame = df_pred[["student_id", "risk_score", "attendance", "marks"]].merge(
        vel[["student_id", "velocity", "engagement_now"]], on="student_id", how="inner")
    assign, profile, sil = cluster_students(frame, k=k_clusters)

    roster = (
        df_pred
        .merge(vel, on="student_id", how="left")
        .merge(anomalies, on="student_id", how="left")
        .merge(assign[["student_id", "cluster_name"]], on="student_id", how="left")
    )
    roster["anomaly"] = roster["anomaly"].fillna(False).astype(bool)
    roster["anomaly_type"] = roster["anomaly_type"].fillna("Normal")
    roster["trend"] = roster["trend"].fillna("Stable")
    roster["cluster_name"] = roster["cluster_name"].fillna("-")

    return Analysis(
        model=model, accuracy=accuracy, auc=auc, cm=cm, report=report, X_cols=X_cols,
        df_predicted=df_pred, roster=roster, weekly=weekly_e, weekly_risk=weekly_risk,
        velocity=vel, anomalies=anomalies, cluster_assign=assign, cluster_profile=profile,
        silhouette=sil, income_q25=float(df["parent_income"].quantile(0.25)),
        meta={"model_type": model_type, "contamination": contamination, "k": k_clusters},
    )
