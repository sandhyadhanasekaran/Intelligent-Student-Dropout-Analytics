"""
student_insights.py - everything a STUDENT is allowed to see, in friendly language.

Design rules (deliberate):
  * never show a dropout probability, a "Critical" label, a cluster name or an anomaly score
  * never mention income, gender or age as a reason (sensitive, and not something the student can act on)
  * compare to the CLASS AVERAGE only, never to named students and never as a rank
  * every message is encouraging and ends in something the student can DO
"""

import numpy as np
import pandas as pd

STATUS = {
    "on_track": {"label": "On track", "emoji": "🟢", "bg": "#ecfdf5", "border": "#10b981",
                 "message": "You're doing well. Keep up your good habits!"},
    "keep_going": {"label": "Keep going", "emoji": "🟡", "bg": "#fffbeb", "border": "#f59e0b",
                   "message": "A few small changes can make a big difference. See your focus areas below."},
    "lets_talk": {"label": "Let's talk", "emoji": "🟠", "bg": "#fff7ed", "border": "#f97316",
                  "message": "Your teachers want to support you, and you're not alone. Use 'Ask for help' whenever you're ready."},
}

# targets used for the goal bars
TARGETS = {"attendance": 75.0, "assignments_submitted": 80.0, "lms_logins_weekly": 5.0}


def friendly_status(risk_level: str, trend: str = "Stable", anomaly: str = "Normal") -> dict:
    """Map the teacher-side analysis to one of three gentle student-side messages."""
    if risk_level in ("High", "Critical"):
        key = "lets_talk"
    elif risk_level == "Moderate" or trend in ("Rapid decline", "Declining") or anomaly == "Sudden decline":
        key = "keep_going"
    else:
        key = "on_track"
    out = dict(STATUS[key], key=key)
    if anomaly == "Sudden decline" and key != "lets_talk":
        out["message"] = "Your activity dipped recently. A small push this week can get you back on track."
    return out


def class_averages(roster: pd.DataFrame) -> dict:
    cols = {"attendance": "attendance", "marks": "marks", "assignments": "assignments_submitted",
            "lms": "lms_logins_weekly", "engagement": "engagement_now"}
    return {k: float(roster[c].mean()) for k, c in cols.items() if c in roster.columns}


def _delta(ws: pd.DataFrame, col: str):
    """Recent 2 weeks vs the 2 weeks before the last 4 (a fair 'how am I moving' number)."""
    s = ws.sort_values("week")[col].astype(float).to_numpy()
    if len(s) < 4:
        return None
    recent = s[-2:].mean()
    before = s[-6:-4].mean() if len(s) >= 6 else s[:2].mean()
    return float(recent - before)


def snapshot(row: dict, ws: pd.DataFrame, avg: dict) -> dict:
    """Current values, change over the last weeks, and class averages for the things students control."""
    ws = ws.copy()
    if len(ws) and "engagement" not in ws.columns:
        from engagement import add_engagement
        ws = add_engagement(ws)
    items = [("attendance", "Attendance", row.get("attendance"), "%", "attendance", "attendance"),
             ("marks", "Average marks", row.get("marks"), "", "marks", None),
             ("assignments", "Assignments submitted", row.get("assignments_submitted"), "%", "assignments", "assignments_submitted"),
             ("lms", "Learning-portal logins / week", row.get("lms_logins_weekly"), "", "lms", "lms_logins_weekly"),
             ("engagement", "Overall engagement", row.get("engagement_now"), "", "engagement", "engagement")]
    out = {}
    for key, label, now, unit, avg_key, wcol in items:
        if now is None or (isinstance(now, float) and np.isnan(now)):
            continue
        out[key] = {"label": label, "now": float(now), "unit": unit, "class_avg": avg.get(avg_key),
                    "delta": _delta(ws, wcol) if (wcol and len(ws) and wcol in ws.columns) else None}
    return out


# ── focus areas: only things a student can act on ────────────────────────────
def _tip(feature, v):
    v = float(v)
    tips = {
        "attendance": ("Attendance", f"You're at {v:.0f}%. Aim for 75% or more. Every class you attend counts."),
        "marks": ("Marks", f"Your average is {v:.0f}. Ask a mentor or a classmate to help with the subjects you find hard."),
        "assignments_submitted": ("Assignments", f"You've submitted {v:.0f}%. Finishing the pending ones is the fastest way to improve."),
        "lms_logins_weekly": ("Learning portal", f"You log in {v:.0f} times a week. Try 4 to 5 short visits a week to stay on top of things."),
        "days_since_last_login": ("Stay connected", f"It's been {v:.0f} days since your last login. A quick visit today helps."),
        "peer_interaction_score": ("Classmates", "Join a study group or a club. Learning with others makes it easier."),
    }
    return tips.get(feature)


def focus_tips(row: dict, contributions: dict, max_tips: int = 3) -> list:
    """Top actionable areas, ordered by how much they matter. Sensitive/unactionable factors are skipped."""
    ranked = [f for f, c in sorted(contributions.items(), key=lambda t: -t[1]) if c > 0]
    out = []
    for f in ranked:
        if f in row and (t := _tip(f, row[f])):
            out.append({"area": t[0], "tip": t[1]})
        if len(out) == max_tips:
            break
    return out


def strengths(row: dict, avg: dict) -> list:
    out = []
    if row.get("attendance", 0) >= 85:
        out.append(f"Great attendance ({row['attendance']:.0f}%)")
    elif avg.get("attendance") and row.get("attendance", 0) >= avg["attendance"] + 5:
        out.append("Your attendance is above the class average")
    if row.get("marks", 0) >= 70:
        out.append(f"Strong marks ({row['marks']:.0f})")
    elif avg.get("marks") and row.get("marks", 0) >= avg["marks"] + 5:
        out.append("Your marks are above the class average")
    if row.get("assignments_submitted", 0) >= 85:
        out.append("You submit your assignments on time")
    if row.get("lms_logins_weekly", 0) >= 8:
        out.append("You are very active on the learning portal")
    if row.get("peer_interaction_score", 0) >= 70:
        out.append("You are well connected with classmates")
    return out


def badges(row: dict, snap: dict, velocity: float | None) -> tuple:
    """(earned, next_up). Each item is (emoji, title, how)."""
    earned, nxt = [], []
    checks = [
        ("🎯", "Great attendance", "Reach 85% attendance", row.get("attendance", 0) >= 85, row.get("attendance", 0), "%"),
        ("📚", "Assignment ace", "Submit 90% of assignments", row.get("assignments_submitted", 0) >= 90, row.get("assignments_submitted", 0), "%"),
        ("💻", "Active learner", "Log in 8 times a week", row.get("lms_logins_weekly", 0) >= 8, row.get("lms_logins_weekly", 0), ""),
    ]
    for emoji, title, how, ok, now, unit in checks:
        if ok:
            earned.append((emoji, title, how))
        else:
            nxt.append((emoji, title, f"{how} (you're at {now:.0f}{unit})"))
    if velocity is not None and velocity >= 1.0:
        earned.append(("📈", "On the rise", "Your engagement is improving week by week"))
    eng = snap.get("engagement", {}).get("delta")
    if eng is not None and eng >= 8:
        earned.append(("🌟", "Big mover", "Engagement is up 8+ points recently"))
    return earned, nxt


def outlook(velocity: float | None, recent_change: float | None = None) -> str:
    """velocity = engagement points per week; recent_change = engagement change over the last few weeks."""
    if velocity is None:
        return "We need a few more weeks of data to show your trend."
    if -1 < velocity < 1 and recent_change is not None:
        if recent_change <= -5:
            return "↘️ Your activity has dipped a little recently. Small steps this week can bring it back up."
        if recent_change >= 5:
            return "📈 Your activity has picked up recently. Keep it going!"
    if velocity >= 1:
        return "📈 You're moving in the right direction. Keep it going!"
    if velocity <= -3:
        return "📉 Your activity has been slipping quickly. A small push now can turn it around, and your teachers can help."
    if velocity <= -1:
        return "↘️ Your activity has dipped a little. Small steps this week can bring it back up."
    return "➡️ Your activity has been steady."


def friendly_support(itype: str, status: str, verdict) -> tuple:
    """Student-safe description of a support session (teacher's private notes are never shown)."""
    if status != "Follow-up done" or not isinstance(verdict, str):
        return itype, "Planned or in progress"
    msg = {"Effective": "It helped a lot 🎉", "Slight improvement": "It helped a bit 👍",
           "No change": "Keep working with your mentor", "Worsened": "Your mentor will try a different approach"}
    return itype, msg.get(verdict, "Completed")
