"""
app.py - Intelligent Silent Student Dropout Analytics System (v2)

Run with:   streamlit run app.py

Pipeline (matches the review slides):
  Student data -> Preprocessing -> Dropout Risk Prediction (Random Forest)
     -> Engagement Velocity | Anomaly Detection (Isolation Forest) | Risk-pattern Clustering (K-Means)
     -> Risk Trajectory Forecasting (ARIMA) -> Explainable AI (SHAP) -> Personalised Intervention
     -> What-If Simulation -> Intervention Effectiveness Tracker -> Early-Warning Dashboard
"""

import io
import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import auth
import charts as ch
import interventions as iv
import portal
from ai_advisor import get_intervention_advice_with_source
from data_cleaning import clean_students, clean_weekly, profile as data_profile
from engagement import engagement_index, silhouette_scan
from explain import label as feat_label, natural_language_summary
from forecasting import forecast_many, forecast_student
from interview_tab import render_interview_tab
from model import (batch_predict, explain_instance, global_importance, model_features,
                   predict_with_overrides)
from pipeline import run_analysis
from student_view import render_student_dashboard
from preprocess import (derive_row_features, fill_missing_history, generate_synthetic_data,
                        generate_weekly_data, prepare_students, prepare_weekly)

SAMPLE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sample_data")

# ─── PAGE CONFIG ─────────────────────────────────────────────────────────────
st.set_page_config(page_title="Dropout Analytics System", page_icon="🎓", layout="wide",
                   initial_sidebar_state="expanded")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600&display=swap');
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
.hero-header { background: linear-gradient(135deg,#1a1a2e 0%,#16213e 50%,#0f3460 100%);
  border-radius:16px; padding:28px 36px; margin-bottom:22px; position:relative; overflow:hidden; }
.hero-header::before { content:''; position:absolute; top:-50%; right:-10%; width:400px; height:400px;
  background: radial-gradient(circle, rgba(99,102,241,0.18) 0%, transparent 70%); pointer-events:none; }
.hero-title { font-size:1.9rem; font-weight:600; color:#f1f5f9; margin:0 0 6px 0; letter-spacing:-0.5px; }
.hero-sub { font-size:0.95rem; color:#94a3b8; margin:0; }
.badge-critical { background:#fee2e2; color:#dc2626; padding:3px 10px; border-radius:20px; font-size:0.75rem; font-weight:600; }
.badge-high     { background:#fef3c7; color:#d97706; padding:3px 10px; border-radius:20px; font-size:0.75rem; font-weight:600; }
.badge-moderate { background:#e0f2fe; color:#0369a1; padding:3px 10px; border-radius:20px; font-size:0.75rem; font-weight:600; }
.badge-low      { background:#dcfce7; color:#16a34a; padding:3px 10px; border-radius:20px; font-size:0.75rem; font-weight:600; }
.chip { display:inline-block; padding:3px 10px; border-radius:20px; font-size:0.75rem; font-weight:600; margin:2px 6px 2px 0; }
.chip-red{background:#fee2e2;color:#b91c1c;} .chip-amber{background:#fef3c7;color:#b45309;}
.chip-green{background:#dcfce7;color:#15803d;} .chip-blue{background:#e0f2fe;color:#0369a1;}
.chip-grey{background:#f1f5f9;color:#475569;}
.section-header { font-size:1.1rem; font-weight:600; padding-bottom:6px; border-bottom:2px solid #6366f1;
  display:inline-block; margin-bottom:14px; }
.alert-critical { background:#fff1f2; border-left:4px solid #e11d48; border-radius:8px; padding:12px 16px; margin:6px 0; color:#1e293b; }
.alert-high { background:#fffbeb; border-left:4px solid #f59e0b; border-radius:8px; padding:12px 16px; margin:6px 0; color:#1e293b; }
.alert-info { background:#eef2ff; border-left:4px solid #6366f1; border-radius:8px; padding:12px 16px; margin:6px 0; color:#1e293b; }
.score-card { background:#f8fafc; border:1px solid #e2e8f0; border-radius:12px; padding:20px 24px; color:#1e293b; }
.stButton > button { border-radius:8px; font-weight:500; }
</style>
""", unsafe_allow_html=True)

def hero(title, sub):
    st.markdown(f"""
<div class="hero-header">
  <p class="hero-title">{title}</p>
  <p class="hero-sub">{sub}</p>
</div>
""", unsafe_allow_html=True)


MODEL_MAP = {"Random Forest (Recommended)": "forest", "Gradient Boosting": "gradient",
             "Decision Tree": "tree", "Logistic Regression": "logistic"}
TREND_CHIP = {"Rapid decline": "red", "Declining": "amber", "Stable": "grey", "Improving": "green"}


def clamp(v, lo, hi):
    """Keep slider defaults inside the slider range, even for odd values in uploaded CSVs."""
    return int(min(max(v, lo), hi))


def show(fig):
    st.pyplot(fig)
    plt.close(fig)


def badge(level):
    return f'<span class="badge-{str(level).lower()}">{level} risk</span>'


def chip(text, kind="grey"):
    return f'<span class="chip chip-{kind}">{text}</span>'


# ─── DATA LOADING (cached) ───────────────────────────────────────────────────
@st.cache_data(show_spinner="Cleaning student data...")
def load_students(kind, csv_bytes):
    """Returns (students, cleaning_report_or_None). Sample and uploaded files are cleaned automatically."""
    if kind == "demo":
        return generate_synthetic_data(n=400), None
    raw = pd.read_csv(os.path.join(SAMPLE_DIR, "raw_students.csv")) if kind == "sample" else pd.read_csv(io.BytesIO(csv_bytes))
    clean, report = clean_students(raw)
    return prepare_students(clean), report


@st.cache_data(show_spinner="Cleaning weekly data...")
def load_weekly(students, kind, weekly_bytes):
    """Returns (weekly, source_label, cleaning_report_or_None, students_with_assumed_history)."""
    if kind == "sample":
        raw, label = pd.read_csv(os.path.join(SAMPLE_DIR, "raw_weekly.csv")), "included sample file (cleaned automatically)"
    elif weekly_bytes:
        raw, label = pd.read_csv(io.BytesIO(weekly_bytes)), "uploaded weekly CSV (cleaned automatically)"
    else:
        return generate_weekly_data(students), "simulated from current values (upload a weekly CSV for real history)", None, 0
    clean, report = clean_weekly(raw, valid_ids=students["student_id"])
    weekly = prepare_weekly(clean, students)
    weekly, n_assumed = fill_missing_history(students, weekly)
    return weekly, label, report, n_assumed


@st.cache_data(show_spinner="Running the cleaning pipeline...")
def clean_pair(student_bytes, weekly_bytes):
    """For the Data Cleaning tab: returns (clean_students, report, clean_weekly_or_None, weekly_report_or_None)."""
    cs, rs = clean_students(pd.read_csv(io.BytesIO(student_bytes)))
    cw = rw = None
    if weekly_bytes:
        cw, rw = clean_weekly(pd.read_csv(io.BytesIO(weekly_bytes)), valid_ids=cs["student_id"])
    return cs, rs, cw, rw


def frame_key(*frames):
    return "-".join(str(int(pd.util.hash_pandas_object(f, index=True).sum() % 10**12)) for f in frames)


@st.cache_resource(show_spinner="Training model and analysing behaviour...")
def get_analysis(_df, _weekly, data_key, model_type, contamination, k):
    return run_analysis(_df, _weekly, model_type=model_type, contamination=contamination, k_clusters=k)


@st.cache_data(show_spinner="Fitting forecasts...")
def cohort_forecast(_risk_long, cache_key, ids, steps):
    return forecast_many(_risk_long, list(ids), steps)


@st.cache_data(show_spinner="Loading your data...")
def load_published_frames(stamp):
    """The data the teacher published (stamp = publish time, so the cache refreshes after a new publish)."""
    students_raw, weekly = portal.load_published()
    return prepare_students(students_raw), weekly


# ─── LOGIN GATE ──────────────────────────────────────────────────────────────
auth.ensure_default_teacher()
user = st.session_state.get("auth")


def _logout():
    st.session_state.pop("auth", None)


def login_screen():
    hero("🎓 Student Success Portal", "Teachers and students sign in here")
    _, mid, _ = st.columns([1, 2, 1])
    with mid:
        who = st.radio("I am a", ["Student", "Teacher"], horizontal=True, key="login_role")
        with st.form(f"login_form_{who}"):
            if who == "Student":
                uid = st.text_input("Student ID", placeholder="for example S0012", key="login_student_id")
                secret = st.text_input("PIN", type="password", key="login_student_pin")
            else:
                uid = st.text_input("Username", key="login_teacher_name")
                secret = st.text_input("Password", type="password", key="login_teacher_pw")
            go = st.form_submit_button("Sign in")
        if go:
            u, msg = auth.authenticate(uid, secret)
            if u is None:
                st.error(msg)
            elif u["role"] != who.lower():
                st.error("Wrong ID or password. Please check and try again.")
            else:
                st.session_state["auth"] = u
                st.rerun()
                st.stop()
        st.caption("Students: your Student ID and PIN come from your teacher.")
        if auth.default_password_in_use():
            st.info("First time here? Teacher login is **teacher** / **teacher123**. Change the password after you sign in.")


def student_portal(u):
    with st.sidebar:
        st.markdown(f"**👋 {u['display_name']}**")
        st.caption("Student portal")
        st.button("Sign out", key="logout_btn", on_click=_logout)
    hero("🎓 My Progress Portal", "Your progress · Your goals · Your support")
    pub = portal.published_info()
    if pub is None:
        st.info("Your teacher hasn't published the data yet. Please check back soon.")
        return
    try:
        students_p, weekly_p = load_published_frames(pub["published_at"])
        A_s = get_analysis(students_p, weekly_p, frame_key(students_p, weekly_p), "forest", 0.08, 4)
    except Exception:
        st.error("Something went wrong while loading your page. Please tell your teacher.")
        return
    render_student_dashboard(A_s, u["student_id"])


if user is None:
    login_screen()
    st.stop()
if user["role"] == "student":
    student_portal(user)
    st.stop()

# ─── TEACHER DASHBOARD FROM HERE ─────────────────────────────────────────────
hero("🎓 Intelligent Student Dropout Analytics System", "Detect · Understand · Forecast · Explain · Help · Measure the help")

# ─── SIDEBAR ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(f"**👩‍🏫 {user['display_name']}**")
    st.caption("Teacher dashboard")
    st.button("Sign out", key="logout_btn", on_click=_logout)
    if auth.default_password_in_use():
        st.warning("You are using the default password. Change it in **Portal & Accounts**.")
    st.divider()
    st.markdown("### ⚙️ System settings")
    data_source = st.radio("Data source", ["Use Demo Data (Synthetic)", "Use Sample College Dataset (1,500 students)", "Upload CSV"],
                           help="Demo = quick synthetic class. Sample = the included raw college dataset (cleaned automatically). "
                                "Upload = your own CSV (also cleaned automatically).")
    source_kind = {"Use Demo Data (Synthetic)": "demo", "Use Sample College Dataset (1,500 students)": "sample",
                   "Upload CSV": "upload"}[data_source]
    student_file = weekly_file = None
    if source_kind == "upload":
        student_file = st.file_uploader("Student CSV (needs a `dropout` column)", type=["csv"], key="student_csv")
        weekly_file = st.file_uploader("Weekly behaviour CSV (optional)", type=["csv"], key="weekly_csv",
                                       help="student_id, week, attendance, lms_logins_weekly, assignments_submitted. "
                                            "If omitted, a weekly history is simulated from current values.")

    model_choice = st.selectbox("Prediction model", list(MODEL_MAP), help="Random Forest is the default.")
    threshold = st.slider("Risk alert threshold", 0.0, 1.0, 0.5, 0.05,
                          help="Students above this probability are flagged as at-risk.")
    st.markdown("**Behaviour analysis**")
    contamination = st.slider("Isolation Forest sensitivity", 0.02, 0.20, 0.08, 0.01,
                              help="Expected share of students with unusual behaviour. Higher = more alerts.")
    k_clusters = st.slider("K-Means clusters (K)", 2, 6, 4)
    horizon = st.slider("Forecast horizon (weeks)", 2, 8, 4)

    anthropic_key = st.text_input("Anthropic API key (optional)", type="password",
                                  help="Enables Claude-written intervention plans. Without it a rule-based plan is used.")
    if anthropic_key:
        os.environ["ANTHROPIC_API_KEY"] = anthropic_key

    with st.expander("📋 CSV templates"):
        st.download_button("Student template", key="dl_tpl_students", file_name="student_template.csv", mime="text/csv",
                           data=pd.DataFrame({
                               "student_id": ["S001", "S002", "S003"], "name": ["Alice", "Bob", "Carol"],
                               "age": [19, 21, 20], "gender": ["F", "M", "F"], "attendance": [42.0, 88.0, 65.0],
                               "marks": [38.0, 78.0, 55.0], "parent_income": [12000, 45000, 28000],
                               "lms_logins_weekly": [1, 12, 5], "assignments_submitted": [40.0, 92.0, 70.0],
                               "days_since_last_login": [21, 2, 8], "peer_interaction_score": [30.0, 75.0, 55.0],
                               "dropout": [1, 0, 0]}).to_csv(index=False))
        st.download_button("Weekly template", key="dl_tpl_weekly", file_name="weekly_template.csv", mime="text/csv",
                           data=pd.DataFrame({
                               "student_id": ["S001"] * 4, "week": [1, 2, 3, 4], "attendance": [70, 62, 50, 42],
                               "lms_logins_weekly": [6, 4, 2, 1], "assignments_submitted": [80, 60, 50, 40]}).to_csv(index=False))

    st.divider()
    st.markdown("### 📘 Guide")
    st.markdown("""
- **Early Warning** - who needs help first
- **Student 360** - why, trend, forecast, what-if
- **Engagement & Behaviour** - velocity, anomalies, clusters
- **Risk Forecast** - next weeks for the whole class
- **Interventions** - log support and measure results
    """)


if source_kind == "upload" and student_file is None:
    st.info("📂 Upload a student CSV in the sidebar (or switch to demo / sample data) to continue. "
            "Messy files are fine: they are cleaned automatically.")
    st.stop()

try:
    students, student_report = load_students(source_kind, student_file.getvalue() if student_file is not None else None)
    weekly_raw, weekly_source, weekly_report, n_assumed = load_weekly(
        students, source_kind, weekly_file.getvalue() if weekly_file is not None else None)
    data_key = frame_key(students, weekly_raw)
    A = get_analysis(students, weekly_raw, data_key, MODEL_MAP[model_choice], contamination, k_clusters)
except FileNotFoundError as e:
    st.error(f"⚠️ A sample data file is missing: {e.filename}. Run `python dataset_builder.py` to create it.")
    st.stop()
except ValueError as e:
    st.error(f"⚠️ {e}")
    st.stop()

roster = A.roster
model = A.model
at_risk = roster[roster["risk_score"] >= threshold * 100]
sudden = roster[roster["anomaly_type"] == "Sudden decline"]
analysis_key = f"{data_key}-{MODEL_MAP[model_choice]}"
st.caption(f"Weekly behaviour data: {weekly_source}")
if n_assumed:
    st.caption(f"ℹ️ {n_assumed} students had fewer than 4 weeks of data, so they are assumed stable at their current values.")
if student_report is not None:
    with st.expander("🧹 This data was cleaned automatically on load (click for the summary)"):
        sm = student_report.summary()
        q1, q2, q3, q4, q5 = st.columns(5)
        q1.metric("Rows in → out", f"{sm['rows_in']} → {sm['rows_out']}")
        q2.metric("Values repaired", sm["values_repaired"])
        q3.metric("Impossible values removed", sm["invalid_removed"])
        q4.metric("Missing values filled", sm["values_imputed"])
        q5.metric("Duplicates removed", sm["duplicates_removed"])
        st.caption("Full details, charts and downloads are in the **🧹 Data Cleaning** tab.")

# ─── TOP METRICS ─────────────────────────────────────────────────────────────
m1, m2, m3, m4, m5, m6 = st.columns(6)
m1.metric("Model accuracy", f"{A.accuracy * 100:.1f}%")
m2.metric("ROC-AUC", f"{A.auc:.3f}")
m3.metric("Students", len(roster))
m4.metric("At-risk flagged", len(at_risk), delta=f"{len(at_risk) / len(roster) * 100:.0f}% of class", delta_color="off")
m5.metric("Critical", int((roster["risk_level"] == "Critical").sum()))
m6.metric("Sudden-decline alerts", len(sudden))
st.divider()

tabs = st.tabs([
    "🚨 Early Warning", "🎯 Student 360", "📉 Engagement & Behaviour", "🔮 Risk Forecast",
    "🛠️ Interventions", "📊 Cohort Analytics", "📂 Batch Predictor", "🔬 Model Explainability",
    "🧹 Data Cleaning", "📨 Help Requests", "👥 Portal & Accounts", "👁️ Student Preview", "🎙️ Interview Intelligence",
])
(tab_warn, tab_s360, tab_eng, tab_fc, tab_iv, tab_cohort, tab_batch, tab_model, tab_clean,
 tab_help, tab_portal, tab_preview, tab_interview) = tabs

# ════════════════════════════════════════════════════════════════════════════
# TAB 1 - EARLY WARNING DASHBOARD
# ════════════════════════════════════════════════════════════════════════════
with tab_warn:
    st.markdown('<div class="section-header">Early Warning Dashboard</div>', unsafe_allow_html=True)

    crit = roster[roster["risk_level"] == "Critical"]
    high = roster[roster["risk_level"] == "High"]
    rapid = roster[roster["trend"] == "Rapid decline"]
    if len(crit):
        st.markdown(f'<div class="alert-critical">🚨 <b>{len(crit)} CRITICAL students</b> need immediate intervention this week '
                    f'(average risk {crit["risk_score"].mean():.1f}%).</div>', unsafe_allow_html=True)
    if len(high):
        st.markdown(f'<div class="alert-high">⚠️ <b>{len(high)} HIGH-risk students</b> should be scheduled for counselling '
                    f'(average risk {high["risk_score"].mean():.1f}%).</div>', unsafe_allow_html=True)
    if len(sudden):
        st.markdown(f'<div class="alert-info">📉 <b>{len(sudden)} students show a sudden behaviour decline</b> '
                    f'(Isolation Forest); {len(rapid)} have rapidly falling engagement. '
                    f'Some of them still have a low risk score, so check them early.</div>', unsafe_allow_html=True)

    f1, f2, f3, f4, f5 = st.columns([2, 2, 2, 2, 1])
    levels_sel = f1.multiselect("Risk level", ["Critical", "High", "Moderate", "Low"], default=["Critical", "High"], key="w_levels")
    trend_sel = f2.multiselect("Engagement trend", ["Rapid decline", "Declining", "Stable", "Improving"],
                               default=["Rapid decline", "Declining", "Stable", "Improving"], key="w_trend")
    cluster_names = sorted(roster["cluster_name"].unique())
    cluster_sel = f3.multiselect("Cluster", cluster_names, default=cluster_names, key="w_cluster")
    dept_sel = None
    if "department" in roster.columns:
        dept_options = sorted(roster["department"].astype(str).unique())
        dept_sel = f4.multiselect("Department", dept_options, default=dept_options, key="w_dept")
    only_alerts = f5.checkbox("Behaviour alerts only", value=False, key="w_alerts")

    view = roster[roster["risk_level"].isin(levels_sel) & roster["trend"].isin(trend_sel) & roster["cluster_name"].isin(cluster_sel)]
    if dept_sel is not None:
        view = view[view["department"].astype(str).isin(dept_sel)]
    if only_alerts:
        view = view[view["anomaly"]]
    # also show silent decliners that the risk filter would hide
    view = view.sort_values(["risk_score"], ascending=False)

    cols = [c for c in ["student_id", "name", "department", "risk_score", "risk_level", "trend", "velocity", "anomaly_type", "cluster_name",
                        "attendance", "marks", "lms_logins_weekly", "days_since_last_login"] if c in view.columns]
    st.dataframe(
        view[cols].rename(columns={"student_id": "ID", "name": "Name", "risk_score": "Risk %", "risk_level": "Level",
                                   "trend": "Engagement trend", "velocity": "Velocity (pts/wk)", "anomaly_type": "Behaviour alert",
                                   "cluster_name": "Cluster", "department": "Dept", "attendance": "Attendance %", "marks": "Marks",
                                   "lms_logins_weekly": "LMS/wk", "days_since_last_login": "Days away"}),
        hide_index=True, height=380,
        column_config={"Risk %": st.column_config.ProgressColumn("Risk %", min_value=0, max_value=100, format="%.1f")},
    )
    st.caption(f"Showing {len(view)} of {len(roster)} students. Pick any ID in the **Student 360** tab for the full story.")
    st.download_button("📥 Export list (CSV)", data=view[cols].to_csv(index=False), key="dl_warn",
                       file_name=f"at_risk_students_{datetime.now().strftime('%Y%m%d')}.csv", mime="text/csv")

    g1, g2 = st.columns(2)
    with g1:
        show(ch.fig_level_counts(A.df_predicted))
    with g2:
        show(ch.fig_group_trend(A.weekly, roster, threshold))

# ════════════════════════════════════════════════════════════════════════════
# TAB 2 - STUDENT 360 (risk, SHAP, trend, forecast, what-if, AI advisor, log intervention)
# ════════════════════════════════════════════════════════════════════════════
with tab_s360:
    st.markdown('<div class="section-header">Student 360° - risk, reasons, trend, forecast and action</div>', unsafe_allow_html=True)

    mode = st.radio("Student source", ["Pick from roster", "Enter manually"], horizontal=True, key="s360_mode")
    has_history = mode == "Pick from roster"

    if has_history:
        ordered = roster.sort_values("risk_score", ascending=False)
        lookup = ordered.set_index("student_id")
        sid = st.selectbox("Select student (highest risk first)", ordered["student_id"].tolist(), key="s360_pick",
                           format_func=lambda i: f"{i} · {lookup.loc[i, 'name']} · {lookup.loc[i, 'risk_score']:.0f}% {lookup.loc[i, 'risk_level']}")
        row = lookup.loc[sid]
        sname = str(row["name"])
        base = {k: (v.item() if hasattr(v, "item") else v) for k, v in row.to_dict().items()}
        base["student_id"] = sid
    else:
        sid, sname, row = "MANUAL", "This student", None
        c1, c2, c3 = st.columns(3)
        age_in = c1.number_input("Age", 15, 30, 19, key="man_age")
        gender_in = c2.selectbox("Gender", ["Male", "Female"], key="man_gender")
        att_in = c3.slider("Attendance %", 0, 100, 55, key="man_att")
        c4, c5, c6 = st.columns(3)
        marks_in = c4.slider("Average marks", 0, 100, 45, key="man_marks")
        income_in = c5.number_input("Parental income (₹)", 5000, 100000, 15000, step=1000, key="man_income")
        lms_in = c6.slider("LMS logins / week", 0, 30, 2, key="man_lms")
        c7, c8, c9 = st.columns(3)
        asg_in = c7.slider("Assignment submission %", 0, 100, 50, key="man_asg")
        days_in = c8.slider("Days since last login", 0, 60, 15, key="man_days")
        peer_in = c9.slider("Peer interaction score", 0, 100, 45, key="man_peer")
        base = derive_row_features({
            "age": age_in, "gender": 1 if gender_in == "Male" else 0, "attendance": att_in, "marks": marks_in,
            "parent_income": income_in, "lms_logins_weekly": lms_in, "assignments_submitted": asg_in,
            "days_since_last_login": days_in, "peer_interaction_score": peer_in}, A.income_q25)

    # ── prediction + explanation ──
    prob, level = predict_with_overrides(model, base)
    feats = model_features(model)
    X_row = pd.DataFrame([[base.get(f, 0) for f in feats]], columns=feats)
    contrib, shap_method = explain_instance(model, X_row, A.X_cols)

    velocity_info = anomaly_info = cluster_name = fc_info = None
    hist = fc = fut = None
    if has_history:
        velocity_info = {"velocity": float(row["velocity"]), "trend": row["trend"]}
        anomaly_info = {"type": row["anomaly_type"], "score": float(row["anomaly_score"])}
        cluster_name = row["cluster_name"]
        hist, fc, fut = forecast_student(A.weekly_risk, sid, horizon)
        fc_info = {"now": float(hist["risk"].iloc[-1]), "end": float(fc["mean"][-1]), "steps": horizon}

    left, right = st.columns([1, 1])
    with left:
        chips = ""
        if has_history:
            chips += chip(f"Trend: {row['trend']}", TREND_CHIP.get(row["trend"], "grey"))
            if row["anomaly_type"] != "Normal":
                chips += chip(f"⚡ {row['anomaly_type']}", "red")
            chips += chip(f"Cluster: {cluster_name}", "blue")
        st.markdown(f"""
        <div class="score-card">
          <div style="font-size:0.8rem;color:#64748b;">{sid} · {sname}</div>
          <div style="font-size:0.8rem;color:#64748b;margin-top:6px">DROPOUT PROBABILITY</div>
          <div style="font-size:3rem;font-weight:700;line-height:1">{prob}%</div>
          <div style="margin:8px 0">{badge(level)}</div>
          <div>{chips}</div>
        </div>""", unsafe_allow_html=True)
        st.markdown("")
        st.markdown(natural_language_summary(base, contrib, prob, level, velocity_info, fc_info, anomaly_info,
                                             cluster_name, name=sname))
    with right:
        show(ch.fig_shap(contrib))
        st.caption(f"Explanation method: {shap_method}")

    if has_history:
        st.markdown("##### 📈 Behaviour over time")
        show(ch.fig_student_behaviour(A.weekly[A.weekly["student_id"] == sid], A.weekly))
        fa, fb = st.columns([3, 2])
        with fa:
            show(ch.fig_forecast(hist, fc, fut, title=f"Next {horizon} weeks"))
        with fb:
            st.markdown("**Forecast**")
            st.metric("Risk now", f"{fc_info['now']:.0f}%")
            st.metric(f"Risk in {horizon} weeks", f"{fc_info['end']:.0f}%", delta=f"{fc_info['end'] - fc_info['now']:+.0f} pts",
                      delta_color="inverse")
            st.caption(f"Method: {fc['method']}")

    # ── What-If ──
    st.markdown("---")
    st.markdown("##### 🎯 What-If simulator")
    st.caption("Move the sliders to see how the predicted risk would change. It updates live.")
    att0, marks0 = int(round(base["attendance"])), int(round(base["marks"]))
    lms0 = int(round(base.get("lms_logins_weekly", 5)))
    asg0 = int(round(base.get("assignments_submitted", 60)))
    days0 = int(round(base.get("days_since_last_login", 10)))
    wi_l, wi_r = st.columns([3, 2])
    with wi_l:
        a1, a2 = st.columns(2)
        sim_att = a1.slider("If attendance becomes...", 0, 100, clamp(att0 + 15, 0, 100), key=f"wi_att_{sid}")
        sim_marks = a2.slider("If marks become...", 0, 100, clamp(marks0 + 10, 0, 100), key=f"wi_marks_{sid}")
        a3, a4 = st.columns(2)
        sim_lms = a3.slider("If LMS logins/week become...", 0, 30, clamp(lms0 + 3, 0, 30), key=f"wi_lms_{sid}")
        sim_asg = a4.slider("If assignment submission becomes...", 0, 100, clamp(asg0 + 15, 0, 100), key=f"wi_asg_{sid}")
        sim_days = st.slider("If days since last login become...", 0, 60, clamp(days0 - 7, 0, 60), key=f"wi_days_{sid}")
    sim_prob, sim_level = predict_with_overrides(model, base, {
        "attendance": sim_att, "marks": sim_marks, "lms_logins_weekly": sim_lms,
        "assignments_submitted": sim_asg, "days_since_last_login": sim_days})
    with wi_r:
        delta = prob - sim_prob
        if delta > 0.05:
            st.success(f"✅ Risk drops from **{prob}%** to **{sim_prob}%** (−{delta:.1f} points, now {sim_level}).")
        elif delta < -0.05:
            st.warning(f"⚠️ Risk would rise to **{sim_prob}%** (+{abs(delta):.1f} points).")
        else:
            st.info(f"Risk stays at **{sim_prob}%** with these changes.")
        show(ch.fig_whatif(prob, sim_prob))

    # ── AI advisor + log intervention ──
    st.markdown("---")
    adv_col, log_col = st.columns(2)
    with adv_col:
        st.markdown("##### 🤖 AI intervention advisor")
        if st.button("Generate personalised plan", key=f"ai_btn_{sid}"):
            ctx = {}
            if has_history:
                past = iv.list_interventions()
                past = past[past["student_id"] == sid]["intervention_type"].tolist()
                ctx = {"trend": row["trend"], "velocity": float(row["velocity"]), "anomaly": row["anomaly_type"],
                       "cluster": cluster_name, "forecast": f"{fc_info['now']:.0f}% now, {fc_info['end']:.0f}% in {horizon} weeks",
                       "top_factors": [feat_label(f) for f, v in sorted(contrib.items(), key=lambda t: -t[1])[:3] if v > 0],
                       "history": ", ".join(past) if past else ""}
            with st.spinner("Preparing the intervention plan..."):
                st.session_state[f"advice_{sid}"] = get_intervention_advice_with_source(base, prob, level, ctx)
        saved = st.session_state.get(f"advice_{sid}")
        if saved:
            text, source = saved
            st.caption("Written by Claude" if source == "claude" else f"Rule-based plan - {source}")
            st.markdown(text)
            st.download_button("📄 Download plan", data=text, key=f"dl_plan_{sid}",
                               file_name=f"intervention_plan_{sid}_{datetime.now().strftime('%Y%m%d_%H%M')}.txt", mime="text/plain")
    with log_col:
        st.markdown("##### 📝 Log an intervention")
        if not has_history:
            st.info("Pick a student from the roster to log support for them.")
        else:
            with st.form(f"log_form_{sid}"):
                itype = st.selectbox("Type of support", iv.INTERVENTION_TYPES)
                notes = st.text_area("Notes", placeholder="What was discussed or agreed?", height=90)
                who = st.text_input("Counsellor / mentor", value="")
                submitted = st.form_submit_button("Log intervention")
            if submitted:
                snap = {"risk": prob, "engagement": float(row["engagement_now"]), "attendance": float(base["attendance"]),
                        "lms": float(base.get("lms_logins_weekly", 0)), "assignments": float(base.get("assignments_submitted", 0)),
                        "marks": float(base["marks"])}
                new_id = iv.log_intervention(sid, sname, itype, notes, who, snap)
                st.success(f"Logged #{new_id}. Record the follow-up later in the **Interventions** tab to measure the result.")

# ════════════════════════════════════════════════════════════════════════════
# TAB 3 - ENGAGEMENT AND BEHAVIOUR (velocity, Isolation Forest, K-Means)
# ════════════════════════════════════════════════════════════════════════════
with tab_eng:
    st.markdown('<div class="section-header">Engagement & Behaviour Analysis</div>', unsafe_allow_html=True)

    st.markdown("#### 1 · Engagement Velocity")
    st.caption("Engagement = 40% attendance + 30% LMS activity + 30% assignments. Velocity is how many points per week it is "
               "rising or falling over the last 4 weeks, like a speedometer for disengagement.")
    v1, v2 = st.columns(2)
    with v1:
        show(ch.fig_velocity_hist(A.velocity))
    with v2:
        counts = roster["trend"].value_counts().reindex(["Rapid decline", "Declining", "Stable", "Improving"]).fillna(0).astype(int)
        st.bar_chart(counts)
        st.metric("Students declining or worse", int(counts["Rapid decline"] + counts["Declining"]))
    st.markdown("**Fastest-falling engagement**")
    fall = roster.sort_values("velocity").head(15)
    st.dataframe(fall[["student_id", "name", "velocity", "trend", "engagement_now", "risk_score", "risk_level"]].rename(columns={
        "student_id": "ID", "name": "Name", "velocity": "Velocity", "trend": "Trend", "engagement_now": "Engagement now",
        "risk_score": "Risk %", "risk_level": "Level"}), hide_index=True)

    st.markdown("---")
    st.markdown("#### 2 · Sudden behaviour changes (Isolation Forest)")
    st.caption("Isolation Forest is unsupervised: it finds students whose weekly pattern is easy to 'isolate' from everyone else. "
               "Use the sensitivity slider in the sidebar to change how many are flagged.")
    k1, k2 = st.columns([3, 2])
    with k1:
        show(ch.fig_anomaly_scatter(roster))
    with k2:
        st.metric("Flagged students", int(roster["anomaly"].sum()))
        st.metric("Sudden declines", len(sudden))
        st.metric("Flagged but low risk score", int(((roster["anomaly_type"] == "Sudden decline") & (roster["risk_score"] < 30)).sum()),
                  help="Students the risk model alone would miss.")
    flagged = roster[roster["anomaly"]].sort_values("anomaly_score", ascending=False)
    if len(flagged):
        st.dataframe(flagged[["student_id", "name", "anomaly_type", "anomaly_score", "recent_drop", "velocity", "risk_score", "risk_level"]].rename(columns={
            "student_id": "ID", "name": "Name", "anomaly_type": "Alert type", "anomaly_score": "Anomaly score",
            "recent_drop": "Recent drop", "velocity": "Velocity", "risk_score": "Risk %", "risk_level": "Level"}), hide_index=True, height=260)
        pick = st.selectbox("Inspect a flagged student", flagged["student_id"].tolist(), key="eng_pick",
                            format_func=lambda i: f"{i} · {flagged.set_index('student_id').loc[i, 'name']}")
        show(ch.fig_student_behaviour(A.weekly[A.weekly["student_id"] == pick], A.weekly))

    st.markdown("---")
    st.markdown("#### 3 · Risk-pattern clusters (K-Means)")
    st.caption("Students with similar risk patterns are grouped so that each group can get the kind of support it needs. "
               f"Silhouette score for K={k_clusters}: **{A.silhouette:.2f}** (closer to 1 = better separated).")
    cl1, cl2 = st.columns([3, 2])
    with cl1:
        show(ch.fig_clusters(A.cluster_assign))
    with cl2:
        if st.checkbox("Show silhouette scan (helps choose K)", key="sil_scan"):
            scan = silhouette_scan(roster[["student_id", "risk_score", "attendance", "marks", "velocity", "engagement_now"]])
            show(ch.fig_silhouette(scan))
    st.dataframe(A.cluster_profile.rename(columns={
        "cluster": "Cluster", "students": "Students", "avg_risk_%": "Avg risk %", "avg_engagement": "Avg engagement",
        "avg_velocity": "Avg velocity", "avg_attendance": "Avg attendance", "avg_marks": "Avg marks",
        "main_trait": "Main trait", "suggested_support": "Suggested support"}), hide_index=True)

# ════════════════════════════════════════════════════════════════════════════
# TAB 4 - RISK FORECAST (ARIMA)
# ════════════════════════════════════════════════════════════════════════════
with tab_fc:
    st.markdown('<div class="section-header">Risk Trajectory Forecast</div>', unsafe_allow_html=True)
    st.caption("For each student the model's risk is computed for every past week, ARIMA learns the pattern of that series, and "
               f"forecasts the next {horizon} weeks. Use it to act BEFORE a student becomes critical.")
    topn = st.slider("Forecast the top N students by current risk", 10, 80, 25, 5, key="fc_topn")
    ids = tuple(roster.sort_values("risk_score", ascending=False)["student_id"].head(topn))
    fm = cohort_forecast(A.weekly_risk, analysis_key, ids, horizon)
    if fm.empty:
        st.info("Not enough weekly history to forecast.")
    else:
        if not fm["method"].str.startswith("ARIMA").any():
            st.warning("`statsmodels` is not installed, so a simple linear-trend forecast is used. "
                       "Run `pip install statsmodels` to switch to ARIMA.")
        f1, f2, f3 = st.columns(3)
        f1.metric("Expected to worsen", int((fm["outlook"] == "Worsening").sum()))
        f2.metric("Expected to improve", int((fm["outlook"] == "Improving").sum()))
        f3.metric("Will turn critical soon", int(fm["critical_alert"].str.startswith("Critical in").sum()))
        fc1, fc2 = st.columns([3, 2])
        with fc1:
            show(ch.fig_forecast_cohort(fm, horizon))
        with fc2:
            st.caption(f"Forecast method: {fm['method'].iloc[0]}")
        table = fm.merge(roster[["student_id", "name", "risk_level", "trend"]], on="student_id", how="left")
        end_col = f"risk_in_{horizon}_weeks"
        st.dataframe(table[["student_id", "name", "risk_now", end_col, "change", "outlook", "critical_alert", "risk_level", "trend"]].rename(columns={
            "student_id": "ID", "name": "Name", "risk_now": "Risk now %", end_col: f"Risk in {horizon} wk %", "change": "Change",
            "outlook": "Outlook", "critical_alert": "Critical alert", "risk_level": "Level", "trend": "Engagement trend"}).sort_values("Change", ascending=False),
            hide_index=True, height=380)
        st.download_button("📥 Download forecasts (CSV)", data=table.to_csv(index=False), key="dl_fc",
                           file_name=f"risk_forecast_{datetime.now().strftime('%Y%m%d')}.csv", mime="text/csv")

# ════════════════════════════════════════════════════════════════════════════
# TAB 5 - INTERVENTIONS (log -> follow-up -> effectiveness)
# ════════════════════════════════════════════════════════════════════════════
with tab_iv:
    st.markdown('<div class="section-header">Intervention Tracker - did the support work?</div>', unsafe_allow_html=True)
    st.caption("Log support from the **Student 360** tab. Come back later, record the student's new numbers here, and the system "
               "re-predicts the risk and compares BEFORE and AFTER.")

    log = iv.list_interventions()
    open_log = log[log["status"] == "Open"]

    st.markdown("##### Record a follow-up")
    if open_log.empty:
        st.info("No open interventions. Log one in the Student 360 tab, or load demo history below.")
    else:
        open_ids = open_log["id"].tolist()
        oid = st.selectbox("Open intervention", open_ids, key="iv_open",
                           format_func=lambda i: f"#{i} · {open_log.set_index('id').loc[i, 'student_id']} · "
                                                 f"{open_log.set_index('id').loc[i, 'student_name']} · {open_log.set_index('id').loc[i, 'intervention_type']}")
        rec = open_log.set_index("id").loc[oid]
        srow = roster[roster["student_id"] == rec["student_id"]]
        if srow.empty:
            st.warning("This student is not in the current dataset, so the risk cannot be re-predicted.")
        else:
            sbase = {k: (v.item() if hasattr(v, "item") else v) for k, v in srow.iloc[0].to_dict().items()}
            gain = iv.TYPICAL_GAIN.get(rec["intervention_type"], {})
            st.caption(f"Before support: risk **{rec['risk_before']:.1f}%**, attendance {rec['attendance_before']:.0f}%, "
                       f"LMS {rec['lms_before']:.0f}/wk, assignments {rec['assignments_before']:.0f}%, marks {rec['marks_before']:.0f}. "
                       "Sliders start at a typical improvement; adjust them to the real new values.")
            q1, q2, q3, q4 = st.columns(4)
            new_att = q1.slider("Attendance %", 0, 100, clamp(rec["attendance_before"] + gain.get("attendance", 5), 0, 100), key=f"fu_att_{oid}")
            new_lms = q2.slider("LMS logins/week", 0, 30, clamp(rec["lms_before"] + gain.get("lms_logins_weekly", 1), 0, 30), key=f"fu_lms_{oid}")
            new_asg = q3.slider("Assignments %", 0, 100, clamp(rec["assignments_before"] + gain.get("assignments_submitted", 5), 0, 100), key=f"fu_asg_{oid}")
            new_marks = q4.slider("Marks", 0, 100, clamp(rec["marks_before"] + gain.get("marks", 2), 0, 100), key=f"fu_marks_{oid}")
            if st.button("Save follow-up and measure", key=f"fu_save_{oid}"):
                risk_after, _ = predict_with_overrides(model, sbase, {
                    "attendance": new_att, "lms_logins_weekly": new_lms, "assignments_submitted": new_asg, "marks": new_marks})
                eng_after = float(engagement_index(new_att, new_lms, new_asg))
                verdict = iv.record_followup(int(oid), {"risk": risk_after, "engagement": eng_after, "attendance": new_att,
                                                        "lms": new_lms, "assignments": new_asg, "marks": new_marks})
                st.success(f"Result: **{verdict}**. Risk {rec['risk_before']:.1f}% → {risk_after:.1f}%, "
                           f"engagement {rec['engagement_before']:.0f} → {eng_after:.0f}.")
                log = iv.list_interventions()   # refresh for the tables below

    st.markdown("---")
    summary = iv.effectiveness_summary(log)
    e1, e2, e3, e4 = st.columns(4)
    e1.metric("Interventions logged", summary["logged"])
    e2.metric("Follow-ups recorded", summary["followed_up"])
    e3.metric("Helped (effective or slight)", f"{summary['effective_pct']:.0f}%")
    e4.metric("Average risk reduction", f"{summary['avg_risk_drop']:.1f} pts")

    done = log[log["status"] == "Follow-up done"] if len(log) else log
    g1, g2 = st.columns(2)
    with g1:
        show(ch.fig_before_after(done))
    with g2:
        show(ch.fig_effect_by_type(iv.by_type_summary(log)))

    if len(log):
        show_cols = ["id", "student_id", "student_name", "intervention_type", "created_at", "status", "risk_before", "risk_after",
                     "risk_change", "engagement_change", "verdict", "notes"]
        st.dataframe(log[show_cols].rename(columns={"id": "#", "student_id": "ID", "student_name": "Name", "intervention_type": "Support",
                                                     "created_at": "Logged", "status": "Status", "risk_before": "Risk before",
                                                     "risk_after": "Risk after", "risk_change": "Δ risk", "engagement_change": "Δ engagement",
                                                     "verdict": "Verdict", "notes": "Notes"}), hide_index=True, height=300)
        st.download_button("📥 Download intervention log (CSV)", data=log.to_csv(index=False), key="dl_ivlog",
                           file_name=f"interventions_{datetime.now().strftime('%Y%m%d')}.csv", mime="text/csv")

    d1, d2 = st.columns(2)
    with d1:
        if st.button("Load demo intervention history", key="iv_demo"):
            n_added = iv.seed_demo(roster, lambda b, o: predict_with_overrides(model, b, o)[0], engagement_index, n=14)
            st.success(f"Added {n_added} demo interventions. Switch tabs or interact once to refresh the charts.")
    with d2:
        if st.checkbox("I want to delete ALL logged interventions", key="iv_confirm"):
            if st.button("Delete all", key="iv_clear"):
                iv.clear_all()
                st.warning("All interventions deleted.")

# ════════════════════════════════════════════════════════════════════════════
# TAB 6 - COHORT ANALYTICS
# ════════════════════════════════════════════════════════════════════════════
with tab_cohort:
    st.markdown('<div class="section-header">Cohort Comparison Dashboard</div>', unsafe_allow_html=True)
    show(ch.fig_cohort(A.df_predicted))
    show(ch.fig_risk_hist(A.df_predicted, threshold))

# ════════════════════════════════════════════════════════════════════════════
# TAB 7 - BATCH PREDICTOR
# ════════════════════════════════════════════════════════════════════════════
with tab_batch:
    st.markdown('<div class="section-header">Batch CSV Predictor - score a whole class</div>', unsafe_allow_html=True)
    st.markdown("Upload a roster with `age, gender, attendance, marks, parent_income` (optional: `lms_logins_weekly`, "
                "`assignments_submitted`, `days_since_last_login`, `peer_interaction_score`). The template is in the sidebar.")
    batch_file = st.file_uploader("Upload class roster CSV", type=["csv"], key="batch_uploader")
    if batch_file:
        try:
            batch_df = prepare_students(pd.read_csv(batch_file))
            result = batch_predict(model, batch_df)
            b1, b2, b3, b4 = st.columns(4)
            b1.metric("Uploaded", len(result))
            b2.metric("At risk", int((result["risk_score"] >= threshold * 100).sum()))
            b3.metric("Critical", int((result["risk_level"] == "Critical").sum()))
            b4.metric("Average risk", f"{result['risk_score'].mean():.1f}%")
            cols = [c for c in ["student_id", "name", "age", "attendance", "marks", "parent_income", "risk_score", "risk_level"] if c in result.columns]
            st.dataframe(result[cols].sort_values("risk_score", ascending=False), hide_index=True)
            st.download_button("📥 Download results with risk scores", data=result.to_csv(index=False), key="dl_batch",
                               file_name=f"batch_results_{datetime.now().strftime('%Y%m%d_%H%M')}.csv", mime="text/csv")
        except ValueError as e:
            st.error(f"⚠️ {e}")
    else:
        st.info("💡 No file uploaded. Showing predictions for the current dataset.")
        demo_cols = [c for c in ["student_id", "name", "age", "attendance", "marks", "parent_income", "risk_score", "risk_level"] if c in A.df_predicted.columns]
        st.dataframe(A.df_predicted[demo_cols].head(50), hide_index=True)

# ════════════════════════════════════════════════════════════════════════════
# TAB 8 - MODEL EXPLAINABILITY
# ════════════════════════════════════════════════════════════════════════════
with tab_model:
    st.markdown('<div class="section-header">Model Explainability - what drives predictions?</div>', unsafe_allow_html=True)
    x1, x2 = st.columns(2)
    with x1:
        imp, imp_title = global_importance(model, A.X_cols)
        show(ch.fig_importance(imp, f"{imp_title} - {model_choice.split(' (')[0]}"))
    with x2:
        st.markdown("**Classification report (20% hold-out set)**")
        st.code(A.report, language="text")
        show(ch.fig_confusion(A.cm))
    st.table(pd.DataFrame({"Metric": ["Accuracy", "ROC-AUC", "Silhouette (K-Means)", "Trained on"],
                           "Value": [f"{A.accuracy * 100:.1f}%", f"{A.auc:.3f}", f"{A.silhouette:.2f}",
                                     f"{len(roster)} students, {len(model_features(model))} features"]}))
    st.caption("Local (per-student) explanations are in the Student 360 tab. Note: the demo dataset is synthetic, so the numbers "
               "show that the pipeline works, not real-world accuracy.")

# ════════════════════════════════════════════════════════════════════════════
# TAB 9 - DATA CLEANING (Module 2: preprocessing)
# ════════════════════════════════════════════════════════════════════════════
with tab_clean:
    st.markdown('<div class="section-header">Data Cleaning - from messy records to a model-ready dataset</div>', unsafe_allow_html=True)
    st.caption("Real college data is messy. This step repairs formats, removes impossible values and duplicates, and fills gaps, "
               "and it logs every single change. Try the included raw sample or upload your own raw files.")
    with st.expander("What the cleaner does, step by step"):
        st.markdown("""
1. **Column names:** `Attendance (%)`, `Family Income (Rs/month)` ... become the standard names.
2. **Placeholders:** `NA`, `?`, `-`, `null` become real missing values.
3. **IDs:** `s12`, `S-0012`, ` S0012 `, `12` all become `S0012`.
4. **Text to numbers:** `78%`, `Rs. 25,000`, `₹16,500` become 78 and 25000 and 16500.
5. **Scales:** `0.78` becomes 78% and GPA `7.8` becomes 78 marks.
6. **Impossible values:** attendance 140, age 190, income 99,999,999 and placeholder codes like 999 days are removed.
7. **Categories:** `MALE/m/Male`, `cse/Computer Science`, `Y/TRUE/yes` are mapped to one label each.
8. **Duplicates:** exact copies are dropped; several records of the same student are merged.
9. **Gaps:** rows missing most key values are dropped; the rest are filled with the median / most common value.
10. **Weekly data:** `Week 3` / `W3` parsed, orphan students removed, missing weeks interpolated.
        """)

    src = st.radio("Raw data to clean", ["Included raw sample dataset", "Upload my own raw CSV files"], horizontal=True, key="clean_src")
    raw_s_bytes = raw_w_bytes = None
    if src.startswith("Included"):
        try:
            with open(os.path.join(SAMPLE_DIR, "raw_students.csv"), "rb") as f:
                raw_s_bytes = f.read()
            with open(os.path.join(SAMPLE_DIR, "raw_weekly.csv"), "rb") as f:
                raw_w_bytes = f.read()
        except FileNotFoundError:
            st.error("The sample files are missing. Run `python dataset_builder.py` to create them.")
    else:
        up_s = st.file_uploader("Raw student CSV", type=["csv"], key="clean_up_students")
        up_w = st.file_uploader("Raw weekly CSV (optional)", type=["csv"], key="clean_up_weekly")
        raw_s_bytes = up_s.getvalue() if up_s is not None else None
        raw_w_bytes = up_w.getvalue() if up_w is not None else None

    if raw_s_bytes is None:
        st.info("Choose or upload a raw student CSV to see the cleaning results.")
    else:
        try:
            cs_clean, rs_rep, cw_clean, rw_rep = clean_pair(raw_s_bytes, raw_w_bytes)
        except ValueError as e:
            st.error(f"⚠️ {e}")
            cs_clean = None
        if cs_clean is not None:
            raw_preview = pd.read_csv(io.BytesIO(raw_s_bytes), nrows=2000)
            sm = rs_rep.summary()
            d1, d2, d3, d4, d5 = st.columns(5)
            d1.metric("Rows in → out", f"{sm['rows_in']} → {sm['rows_out']}")
            d2.metric("Values repaired", sm["values_repaired"])
            d3.metric("Impossible removed", sm["invalid_removed"])
            d4.metric("Gaps filled", sm["values_imputed"])
            d5.metric("Duplicates removed", sm["duplicates_removed"])

            st.markdown("##### Before and after")
            pb1, pb2 = st.columns(2)
            with pb1:
                st.markdown("**Raw (first 8 rows)**")
                st.dataframe(raw_preview.head(8), hide_index=True)
            with pb2:
                st.markdown("**Cleaned (first 8 rows)**")
                st.dataframe(cs_clean.head(8), hide_index=True)

            g1, g2 = st.columns([3, 2])
            with g1:
                show(ch.fig_missing(rs_rep))
            with g2:
                st.markdown("**Final quality checks**")
                st.markdown(f"- Missing values left: **{int(cs_clean.isna().sum().sum())}**\n"
                            f"- Duplicate student IDs: **{int(cs_clean['student_id'].duplicated().sum())}**\n"
                            f"- Dropout rate: **{cs_clean['dropout'].mean() * 100:.1f}%**\n"
                            f"- Students: **{len(cs_clean)}**")
                for note in rs_rep.notes:
                    st.caption(note)

            st.markdown("##### Every fix that was applied")
            st.dataframe(rs_rep.frame().rename(columns={"step": "Step", "column": "Column", "issue": "Issue found", "count": "Count", "action": "Action"}),
                         hide_index=True, height=320)

            if cw_clean is not None:
                with st.expander(f"Weekly data: {rw_rep.rows_in} raw rows → {rw_rep.rows_out} clean rows"):
                    st.dataframe(rw_rep.frame().rename(columns={"step": "Step", "column": "Column", "issue": "Issue found", "count": "Count", "action": "Action"}),
                                 hide_index=True)
                    st.dataframe(cw_clean.head(15), hide_index=True)

            st.markdown("##### Download the cleaned files")
            n1, n2, n3 = st.columns(3)
            n1.download_button("📥 clean_students.csv", data=cs_clean.to_csv(index=False), file_name="clean_students.csv", mime="text/csv", key="dl_clean_s")
            if cw_clean is not None:
                n2.download_button("📥 clean_weekly.csv", data=cw_clean.to_csv(index=False), file_name="clean_weekly.csv", mime="text/csv", key="dl_clean_w")
            report_md = rs_rep.to_markdown(data_profile(cs_clean)) + ("\n\n" + rw_rep.to_markdown() if rw_rep is not None else "")
            n3.download_button("📥 cleaning_report.md", data=report_md, file_name="cleaning_report.md", mime="text/markdown", key="dl_clean_r")
            st.caption("To analyse this data: pick **Use Sample College Dataset** in the sidebar, or upload the raw or cleaned files with **Upload CSV**.")

# ════════════════════════════════════════════════════════════════════════════
# TAB - HELP REQUESTS (from students)
# ════════════════════════════════════════════════════════════════════════════
def _send_reply(request_id):
    reply = str(st.session_state.get(f"hr_reply_{request_id}", "")).strip()
    if not reply:
        st.session_state["hr_flash"] = ("warning", "Please write a reply first.")
        return
    portal.update_request(request_id, "Resolved", reply)
    st.session_state["hr_flash"] = ("success", f"Reply sent for request #{request_id}.")


def _mark_seen(request_id):
    portal.update_request(request_id, "Seen")
    st.session_state["hr_flash"] = ("success", f"Request #{request_id} marked as seen.")


with tab_help:
    st.markdown('<div class="section-header">Help requests from students</div>', unsafe_allow_html=True)
    st.caption("Students send these from their own portal. Reply here and they will see your answer on their page.")
    flash = st.session_state.pop("hr_flash", None)
    if flash:
        (st.success if flash[0] == "success" else st.warning)(flash[1])
    counts = portal.request_counts()
    h1, h2, h3 = st.columns(3)
    h1.metric("New", counts["New"])
    h2.metric("Seen", counts["Seen"])
    h3.metric("Resolved", counts["Resolved"])
    flt = st.selectbox("Show", ["New", "Seen", "Resolved", "All"], key="hr_filter")
    reqs = portal.list_requests(status=None if flt == "All" else flt)
    if reqs.empty:
        st.info("No requests to show.")
    else:
        ctx = reqs.merge(roster[["student_id", "risk_level", "trend"]], on="student_id", how="left")
        st.dataframe(ctx[["id", "created_at", "student_id", "student_name", "category", "status", "risk_level", "trend", "message"]].rename(columns={
            "id": "#", "created_at": "Sent", "student_id": "ID", "student_name": "Name", "category": "About", "status": "Status",
            "risk_level": "Risk level", "trend": "Engagement trend", "message": "Message"}), hide_index=True, height=260)
        by_id = reqs.set_index("id")
        pick = st.selectbox("Open a request", reqs["id"].tolist(), key="hr_pick",
                            format_func=lambda i: f"#{i} · {by_id.loc[i, 'student_name']} · {by_id.loc[i, 'category']} · {by_id.loc[i, 'status']}")
        r = by_id.loc[pick]
        st.markdown(f"**{r['student_name']}** ({r['student_id']}) wrote on {r['created_at']}:")
        st.info(r["message"])
        if r["category"] == "Health or wellbeing":
            st.warning("This is about wellbeing. Please follow up personally or involve the college counsellor.")
        if isinstance(r["teacher_reply"], str) and r["teacher_reply"]:
            st.caption(f"Your earlier reply ({r['replied_at']}): {r['teacher_reply']}")
        st.text_area("Your reply to the student", key=f"hr_reply_{pick}", max_chars=1000)
        b1, b2 = st.columns(2)
        b1.button("Send reply and mark resolved", key=f"hr_send_{pick}", on_click=_send_reply, args=(int(pick),))
        b2.button("Just mark as seen", key=f"hr_seen_{pick}", on_click=_mark_seen, args=(int(pick),))

# ════════════════════════════════════════════════════════════════════════════
# TAB - PORTAL AND ACCOUNTS
# ════════════════════════════════════════════════════════════════════════════
with tab_portal:
    st.markdown('<div class="section-header">Student portal: data and accounts</div>', unsafe_allow_html=True)
    st.markdown("Students see **only their own page**. It uses encouraging language and never shows a dropout percentage, "
                "a risk label, income, or any other student.")
    pub = portal.published_info()

    st.markdown("##### 1 · Publish the data students will see")
    if pub:
        st.success(f"Published: **{pub['students']} students** · {pub['published_at']} · source: {pub['source']}")
    else:
        st.warning("Nothing is published yet, so students cannot see anything.")
    if st.button("📢 Publish the current data to the student portal", key="pub_btn"):
        info = portal.publish(students, weekly_raw, source=data_source)
        st.success(f"Published {info['students']} students. Students now see this data.")

    st.markdown("##### 2 · Student accounts")
    st.caption(f"{auth.student_account_count()} student accounts exist. A student signs in with their Student ID and a 6-digit PIN. "
               "PINs are stored hashed, so they are shown **only once** when created. Download the list and hand it out privately.")
    pub = portal.published_info()
    if pub is None:
        st.info("Publish the data first, then create accounts for those students.")
    else:
        pub_students = portal.load_published()[0]
        if st.button("Create accounts for students who don't have one yet", key="acc_btn"):
            with st.spinner("Creating accounts..."):
                st.session_state["new_creds"] = auth.create_student_accounts(pub_students[["student_id", "name"]])
        creds = st.session_state.get("new_creds")
        if creds is not None:
            if len(creds):
                st.warning("Save these PINs now. They cannot be shown again.")
                st.dataframe(creds, hide_index=True, height=240)
                st.download_button("📥 Download student logins (CSV)", data=creds.to_csv(index=False), key="dl_creds",
                                   file_name="student_logins.csv", mime="text/csv")
            else:
                st.info("Every published student already has an account.")
        r1, r2 = st.columns([2, 1])
        reset_id = r1.selectbox("Reset one student's PIN", pub_students["student_id"].tolist(), key="reset_pick",
                                format_func=lambda i: f"{i} · {pub_students.set_index('student_id').loc[i, 'name']}")
        if r2.button("Reset PIN", key="reset_btn"):
            new_pin = auth.reset_student_pin(reset_id)
            st.success(f"New PIN for {reset_id}: **{new_pin}**" if new_pin else f"{reset_id} has no account yet. Create accounts first.")

    st.markdown("##### 3 · Change my password")
    with st.form("pw_form"):
        pw1 = st.text_input("New password (at least 8 characters)", type="password", key="pw_new")
        pw2 = st.text_input("Repeat the new password", type="password", key="pw_new2")
        changed = st.form_submit_button("Change password")
    if changed:
        if pw1 != pw2:
            st.warning("The two passwords don't match.")
        else:
            ok, msg = auth.change_password(user["username"], pw1)
            (st.success if ok else st.warning)(msg)

# ════════════════════════════════════════════════════════════════════════════
# TAB - STUDENT PREVIEW (exactly what a student sees)
# ════════════════════════════════════════════════════════════════════════════
with tab_preview:
    st.markdown('<div class="section-header">Student preview</div>', unsafe_allow_html=True)
    st.caption("See exactly what a student sees on their own page. Great for checking the wording and for demos.")
    prev_ordered = roster.sort_values("risk_score", ascending=False)
    prev_lookup = prev_ordered.set_index("student_id")
    prev_id = st.selectbox("Preview as", prev_ordered["student_id"].tolist(), key="prev_pick",
                           format_func=lambda i: f"{i} · {prev_lookup.loc[i, 'name']}")
    render_student_dashboard(A, prev_id, preview=True)

# ════════════════════════════════════════════════════════════════════════════
# TAB - INTERVIEW INTELLIGENCE
# ════════════════════════════════════════════════════════════════════════════
with tab_interview:
    render_interview_tab()

st.divider()
st.markdown('<div style="text-align:center;color:#94a3b8;font-size:0.8rem;padding:10px 0">'
            '🎓 Intelligent Student Dropout Analytics System · Random Forest · Engagement Velocity · Isolation Forest · '
            'K-Means · ARIMA · SHAP · Intervention Tracker · Built with Streamlit</div>', unsafe_allow_html=True)
