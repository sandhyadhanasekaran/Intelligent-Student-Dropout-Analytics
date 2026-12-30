"""
explain.py - Module 5 (part b): turn SHAP numbers into plain-language summaries for faculty.
"""

FEATURE_LABELS = {
    "age": "Age", "gender": "Gender", "attendance": "Attendance",
    "marks": "Average marks", "parent_income": "Family income",
    "engagement_score": "Overall engagement", "financial_stress": "Financial stress",
    "academic_risk_combo": "Combined academic risk", "income_bracket": "Income bracket",
    "lms_logins_weekly": "LMS logins per week", "assignments_submitted": "Assignment submission rate",
    "days_since_last_login": "Days since last login", "peer_interaction_score": "Peer interaction",
}


def label(feature: str) -> str:
    return FEATURE_LABELS.get(feature, feature.replace("_", " ").capitalize())


def describe_value(feature: str, v) -> str:
    """Human phrase for a feature value, flagging unsafe levels."""
    try:
        v = float(v)
    except (TypeError, ValueError):
        return f"{label(feature).lower()} is {v}"
    if feature == "attendance":
        return f"attendance is {v:.0f}%" + (" (below the 60% minimum)" if v < 60 else "")
    if feature == "marks":
        return f"average marks are {v:.0f}" + (" (below the pass level of 50)" if v < 50 else "")
    if feature == "lms_logins_weekly":
        return f"only {v:.0f} LMS logins per week" if v < 3 else f"{v:.0f} LMS logins per week"
    if feature == "assignments_submitted":
        return f"assignment submission is {v:.0f}%" + (" (many missing)" if v < 50 else "")
    if feature == "days_since_last_login":
        return f"{v:.0f} days since the last login" + (" (over 2 weeks away)" if v > 14 else "")
    if feature == "peer_interaction_score":
        return f"peer interaction score is {v:.0f}" + (" (socially isolated)" if v < 40 else "")
    if feature == "parent_income":
        return f"family income is about Rs {v:,.0f} per month" + (" (financial pressure)" if v < 15000 else "")
    if feature == "engagement_score":
        return f"overall engagement is {v:.0f}/100"
    if feature == "financial_stress":
        return "the student is in the lowest income quarter" if v >= 1 else "no financial-stress flag"
    if feature == "academic_risk_combo":
        return f"{int(v)} academic warning sign(s) (low attendance / low marks)"
    if feature == "income_bracket":
        return ["low", "middle", "high"][int(min(max(v, 0), 2))] + " income bracket"
    return f"{label(feature).lower()} = {v:.1f}"


def natural_language_summary(profile: dict, contributions: dict, prob: float, level: str,
                             velocity: dict | None = None, forecast: dict | None = None,
                             anomaly: dict | None = None, cluster: str | None = None,
                             name: str | None = None) -> str:
    """
    contributions: {feature: signed contribution}; positive pushes risk UP.
    velocity : {'velocity': float, 'trend': str}
    forecast : {'now': float, 'end': float, 'steps': int}
    anomaly  : {'type': str, 'score': float}
    """
    who = name or "This student"
    drivers = sorted([(f, c) for f, c in contributions.items() if c > 0], key=lambda t: -t[1])[:3]
    helpers = sorted([(f, c) for f, c in contributions.items() if c < 0], key=lambda t: t[1])[:2]

    lines = [f"**{who} is at {level} risk ({prob:.1f}% dropout probability).**"]
    if drivers:
        bullets = "\n".join(f"- {describe_value(f, profile.get(f))}" for f, _ in drivers)
        lines.append("**Why - the biggest risk drivers:**\n" + bullets)
    if helpers:
        bullets = "\n".join(f"- {describe_value(f, profile.get(f))}" for f, _ in helpers)
        lines.append("**In their favour:**\n" + bullets)

    if velocity:
        v = velocity.get("velocity", 0.0)
        tr = velocity.get("trend", "Stable")
        if v <= -1:
            lines.append(f"**Engagement trend:** {tr.lower()}, falling about {abs(v):.1f} points per week.")
        elif v >= 1:
            lines.append(f"**Engagement trend:** improving, up about {v:.1f} points per week.")
        else:
            lines.append("**Engagement trend:** stable over recent weeks.")
    if anomaly and anomaly.get("type") not in (None, "Normal"):
        lines.append(f"**Behaviour alert:** flagged as '{anomaly['type']}' (anomaly score {anomaly.get('score', 0):.0f}/100), "
                     "so the behaviour changed unusually fast.")
    if forecast:
        d = forecast["end"] - forecast["now"]
        word = "rise" if d >= 5 else ("fall" if d <= -5 else "stay about the same")
        tail = f" from {forecast['now']:.0f}% to {forecast['end']:.0f}%" if abs(d) >= 5 else ""
        lines.append(f"**Forecast:** risk is expected to {word}{tail} over the next {forecast['steps']} weeks.")
    if cluster:
        lines.append(f"**Group:** belongs to the '{cluster}' cluster.")
    return "\n\n".join(lines)
