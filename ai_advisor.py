"""
ai_advisor.py - AI-powered intervention recommendations using the Claude API.

Generates a personalised, actionable plan for an at-risk student. If no API key is set
(or the call fails) a rule-based plan is returned instead, so the app always works.
"""

import os

import requests

ANTHROPIC_API_URL = "https://api.anthropic.com/v1/messages"
DEFAULT_MODEL = "claude-sonnet-5-5"   # override with the ANTHROPIC_MODEL environment variable

LABEL_MAP = {
    "age": "Age",
    "gender": "Gender",
    "attendance": "Attendance %",
    "marks": "Average Marks",
    "parent_income": "Family Monthly Income (INR)",
    "lms_logins_weekly": "LMS Logins per Week",
    "assignments_submitted": "Assignment Submission Rate %",
    "days_since_last_login": "Days Since Last Portal Login",
    "peer_interaction_score": "Peer Interaction Score",
    "engagement_score": "Engagement Score",
    "financial_stress": "Financial Stress Indicator",
}


def get_intervention_advice_with_source(student_profile: dict, risk_score: float, risk_level: str,
                                        context: dict | None = None):
    """Returns (markdown_text, source) where source is 'claude', 'fallback' or 'fallback (reason)'."""
    api_key = os.getenv("ANTHROPIC_API_KEY", "")
    if not api_key:
        return _fallback_advice(student_profile, risk_score, risk_level, context), "fallback (no API key set)"

    headers = {
        "x-api-key": api_key,
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    }
    payload = {
        "model": os.getenv("ANTHROPIC_MODEL", DEFAULT_MODEL),
        "max_tokens": 700,
        "system": (
            "You are an expert educational counselor and student success advisor. "
            "Provide specific, actionable, empathetic intervention plans for students at risk of "
            "dropping out. Be constructive and solution-focused. Use clear sections with bullet "
            "points. Keep it under 400 words."
        ),
        "messages": [{"role": "user", "content": _build_prompt(student_profile, risk_score, risk_level, context)}],
    }
    try:
        resp = requests.post(ANTHROPIC_API_URL, headers=headers, json=payload, timeout=30)
        resp.raise_for_status()
        return resp.json()["content"][0]["text"], "claude"
    except Exception as e:  # network, auth, quota ... never crash the app
        return _fallback_advice(student_profile, risk_score, risk_level, context), f"fallback (API error: {type(e).__name__})"


def get_intervention_advice(student_profile: dict, risk_score: float, risk_level: str,
                            context: dict | None = None) -> str:
    """Original API: returns only the text."""
    return get_intervention_advice_with_source(student_profile, risk_score, risk_level, context)[0]


def _build_prompt(profile: dict, risk_score: float, risk_level: str, context: dict | None) -> str:
    lines = ["Student Risk Assessment Report",
             f"Risk Level: {risk_level} ({risk_score:.1f}% dropout probability)", "", "Student Profile:"]
    for key, label in LABEL_MAP.items():
        if key in profile:
            val = profile[key]
            if key == "gender":
                val = "Male" if val == 1 else "Female"
            elif key == "financial_stress":
                val = "Yes (High)" if val == 1 else "No"
            lines.append(f"  - {label}: {val}")

    if context:
        lines += ["", "Behaviour and trend analysis:"]
        if context.get("trend"):
            lines.append(f"  - Engagement trend: {context['trend']} ({context.get('velocity', 0):+.1f} points/week)")
        if context.get("anomaly") and context["anomaly"] != "Normal":
            lines.append(f"  - Behaviour alert: {context['anomaly']}")
        if context.get("forecast"):
            lines.append(f"  - 4-week risk forecast: {context['forecast']}")
        if context.get("cluster"):
            lines.append(f"  - Peer group (K-Means): {context['cluster']}")
        if context.get("top_factors"):
            lines.append(f"  - Top SHAP risk factors: {', '.join(context['top_factors'])}")
        if context.get("history"):
            lines.append(f"  - Earlier support already tried: {context['history']}")

    lines += [
        "",
        "Based on this profile, provide:",
        "1. **Root Cause Analysis** - the 2-3 most likely reasons this student is at risk",
        "2. **Immediate Actions** (this week) - 3 specific steps the counselor should take",
        "3. **Medium-term Plan** (next month) - 3 strategies to re-engage this student",
        "4. **Support Resources** - which specific support services to connect this student with",
        "5. **Success Metrics** - how to measure whether the intervention is working",
    ]
    return "\n".join(lines)


def _fallback_advice(profile: dict, risk_score: float, risk_level: str, context: dict | None = None) -> str:
    """Rule-based plan used when the AI service is unavailable."""
    context = context or {}
    attendance = profile.get("attendance", 100)
    marks = profile.get("marks", 100)
    income = profile.get("parent_income", 50000)
    lms = profile.get("lms_logins_weekly", 10)
    days_away = profile.get("days_since_last_login", 0)
    assignments = profile.get("assignments_submitted", 100)
    peer = profile.get("peer_interaction_score", 100)

    causes, actions, resources = [], [], []

    if attendance < 60:
        causes.append("Critically low attendance: the student may be disengaging from campus life")
        actions.append("Schedule an urgent face-to-face meeting this week")
        actions.append("Investigate barriers: transportation, health, work commitments")
        resources.append("Student welfare office for attendance support")
    if marks < 50:
        causes.append("Academic underperformance: the student may feel overwhelmed or lost")
        actions.append("Assign a peer tutor or academic mentor immediately")
        actions.append("Review missed work and create a catch-up plan")
        resources.append("Academic support centre / tutoring services")
    if income < 15000:
        causes.append("Financial hardship may be forcing the student to prioritise work over studies")
        actions.append("Connect with the financial aid office for emergency grants or scholarships")
        resources.append("Financial aid office, scholarship portal, work-study programmes")
    if lms is not None and lms < 3:
        causes.append("Minimal LMS engagement: not participating in online coursework")
        actions.append("Send a personal check-in message from the course instructor")
    if days_away is not None and days_away > 14:
        causes.append("No portal login for over 2 weeks: the student may have mentally withdrawn")
        actions.append("Reach out by phone and WhatsApp, not just email")
    if assignments is not None and assignments < 50:
        causes.append("Many assignments missing, so the student is falling behind")
        actions.append("Agree a short, realistic deadline plan for pending submissions")
    if peer is not None and peer < 40:
        causes.append("Low peer interaction: the student may feel isolated")
        resources.append("Peer buddy programme / student clubs")
    if context.get("trend") in ("Rapid decline", "Declining"):
        causes.append(f"Engagement is {context['trend'].lower()} week after week, so act before it falls further")
    if context.get("anomaly") == "Sudden decline":
        actions.insert(0, "Contact the student within 48 hours: behaviour changed suddenly, something may have happened")

    out = [f"**Risk Level: {risk_level} ({risk_score:.1f}%)**\n", "**Root Cause Analysis:**"]
    out += [f"- {c}" for c in (causes or ["No single dominant factor, so monitor closely"])[:3]]
    out.append("\n**Immediate Actions (This Week):**")
    out += [f"- {a}" for a in (actions or ["Schedule a welfare check-in meeting"])[:3]]
    out.append("\n**Support Resources:**")
    out += [f"- {r}" for r in (resources or ["General student support services"])[:3]]
    out.append("\n**Success Metrics:**")
    out += ["- Attendance improves to above 70% within 4 weeks",
            "- All pending assignments submitted within 2 weeks",
            "- Risk score drops below 40% at the next monthly review",
            "- Engagement velocity turns positive (use the Interventions tab to record the follow-up)"]
    return "\n".join(out)
