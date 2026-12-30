"""
forecasting.py - Module 5 (part a): Risk Forecasting with ARIMA.

Idea:
  1. For every week of a student's history, ask the trained model "what would the dropout
     risk have been using THAT week's behaviour?"  -> a weekly risk time series.
  2. Fit ARIMA to that series and forecast the next few weeks.
If statsmodels is missing (or a series is too short/flat) we fall back to a simple damped
linear-trend forecast and say so in the `method` column.
"""

import warnings

import numpy as np
import pandas as pd

from model import model_features

STATIC_COLS = ["age", "gender", "marks", "parent_income", "financial_stress",
               "income_bracket", "days_since_last_login", "peer_interaction_score"]

CRITICAL_RISK = 70.0


def weekly_risk_table(model, students: pd.DataFrame, weekly: pd.DataFrame) -> pd.DataFrame:
    """student_id, week, risk (0-100) for every student-week."""
    static = students[["student_id"] + [c for c in STATIC_COLS if c in students.columns]]
    m = weekly.merge(static, on="student_id", how="inner")
    m["engagement_score"] = ((m["attendance"] / 100) * 0.5 + (m["marks"] / 100) * 0.5) * 100
    m["academic_risk_combo"] = (m["attendance"] < 60).astype(int) + (m["marks"] < 50).astype(int)
    X = m.reindex(columns=model_features(model), fill_value=0).fillna(0)
    probs = model.predict_proba(X)[:, 1]
    out = m[["student_id", "week"]].copy()
    out["risk"] = (probs * 100).round(1)
    return out.sort_values(["student_id", "week"]).reset_index(drop=True)


def _trend_forecast(y: np.ndarray, steps: int) -> dict:
    """Fallback: linear trend over the last <=6 points with widening uncertainty."""
    tail = y[-6:] if len(y) >= 3 else y
    if len(tail) >= 2:
        x = np.arange(len(tail))
        slope, intercept = np.polyfit(x, tail, 1)
        resid = tail - (slope * x + intercept)
        sd = float(resid.std()) if len(tail) > 2 else 2.0
        last_fit = slope * (len(tail) - 1) + intercept
    else:
        slope, last_fit, sd = 0.0, float(tail[-1]), 2.0
    h = np.arange(1, steps + 1)
    damp = np.cumsum(0.85 ** h)               # damped trend: effect of the slope fades
    mean = last_fit + slope * damp
    band = 1.28 * max(sd, 1.0) * np.sqrt(h)
    return {
        "mean": np.clip(mean, 0, 100), "lower": np.clip(mean - band, 0, 100),
        "upper": np.clip(mean + band, 0, 100), "method": "Linear trend (fallback)",
    }


def forecast_series(y, steps: int = 4, order=(1, 1, 1)) -> dict:
    """Forecast `steps` future points. Returns dict(mean, lower, upper, method)."""
    y = np.asarray(y, float)
    if len(y) >= 8 and np.ptp(y) > 1e-6:
        try:
            from statsmodels.tsa.arima.model import ARIMA
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = ARIMA(y, order=order).fit()
                fc = res.get_forecast(steps)
                mean = np.asarray(fc.predicted_mean, float)
                ci = np.asarray(fc.conf_int(alpha=0.2), float)
            if np.all(np.isfinite(mean)) and np.all(np.isfinite(ci)):
                return {
                    "mean": np.clip(mean, 0, 100), "lower": np.clip(ci[:, 0], 0, 100),
                    "upper": np.clip(ci[:, 1], 0, 100), "method": f"ARIMA{order}",
                }
        except Exception:
            pass
    return _trend_forecast(y, steps)


def student_history(risk_long: pd.DataFrame, student_id: str) -> pd.DataFrame:
    return risk_long[risk_long["student_id"] == student_id].sort_values("week")


def forecast_student(risk_long: pd.DataFrame, student_id: str, steps: int = 4):
    """Returns (history_df, forecast_dict, future_weeks)."""
    h = student_history(risk_long, student_id)
    fc = forecast_series(h["risk"].to_numpy(), steps)
    last_week = int(h["week"].max()) if len(h) else 0
    return h, fc, np.arange(last_week + 1, last_week + steps + 1)


def forecast_many(risk_long: pd.DataFrame, student_ids, steps: int = 4) -> pd.DataFrame:
    rows = []
    for sid in student_ids:
        h = student_history(risk_long, sid)
        if len(h) < 3:
            continue
        fc = forecast_series(h["risk"].to_numpy(), steps)
        now = float(h["risk"].iloc[-1])
        end = float(fc["mean"][-1])
        change = end - now
        above = np.where(fc["mean"] >= CRITICAL_RISK)[0]
        rows.append({
            "student_id": sid,
            "risk_now": round(now, 1),
            f"risk_in_{steps}_weeks": round(end, 1),
            "change": round(change, 1),
            "outlook": "Worsening" if change >= 5 else ("Improving" if change <= -5 else "Steady"),
            "critical_alert": ("Already critical" if now >= CRITICAL_RISK
                               else (f"Critical in {int(above[0]) + 1} wk" if len(above) else "-")),
            "method": fc["method"],
        })
    return pd.DataFrame(rows)
