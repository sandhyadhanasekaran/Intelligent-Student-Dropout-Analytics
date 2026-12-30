"""
student_view.py - the STUDENT dashboard (also used by teachers in "Student Preview").

Shows a student only their own progress, in encouraging language. No dropout probability, no risk labels,
no ranking, no information about other students. Everything ends in something the student can do.
"""

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

import charts as ch
import interventions as iv
import portal
import student_insights as si
from model import explain_instance, model_features, predict_with_overrides


def _show(fig):
    st.pyplot(fig)
    plt.close(fig)


def _clamp(v, lo, hi):
    return int(min(max(v, lo), hi))


def render_student_dashboard(A, student_id: str, preview: bool = False):
    roster = A.roster
    match = roster[roster["student_id"] == student_id]
    if match.empty:
        st.warning("We couldn't find your record in the current data. Please contact your teacher.")
        return
    row = match.iloc[0]
    base = {k: (v.item() if hasattr(v, "item") else v) for k, v in row.to_dict().items()}
    avg = si.class_averages(roster)
    ws = A.weekly[A.weekly["student_id"] == student_id]
    status = si.friendly_status(row["risk_level"], row["trend"], row["anomaly_type"])
    snap = si.snapshot(base, ws, avg)

    feats = model_features(A.model)
    X_row = pd.DataFrame([[base.get(f, 0) for f in feats]], columns=feats)
    contrib, _ = explain_instance(A.model, X_row, A.X_cols)
    tips = si.focus_tips(base, contrib)
    good = si.strengths(base, avg)
    earned, upcoming = si.badges(base, snap, float(row["velocity"]))
    first = str(row["name"]).split()[0]

    if preview:
        st.info(f"👁️ Preview: this is exactly what **{row['name']}** sees. Teacher-only information (risk %, labels, clusters, "
                "other students) is never shown to the student.")
    st.markdown(f"## 👋 Hi {first}!")
    st.caption("This page is private: only you and your teachers can see it.")
    t_progress, t_goals, t_support, t_help = st.tabs(["🏠 My Progress", "🎯 My Goals", "🤝 My Support", "📨 Ask for Help"])

    # ── My Progress ──
    with t_progress:
        st.markdown(f"""
        <div style="background:{status['bg']};border-left:6px solid {status['border']};border-radius:10px;padding:16px 20px;color:#1e293b">
          <div style="font-size:0.8rem;color:#64748b">YOUR STATUS</div>
          <div style="font-size:1.8rem;font-weight:700">{status['emoji']} {status['label']}</div>
          <div style="margin-top:4px">{status['message']}</div>
        </div>""", unsafe_allow_html=True)
        st.markdown("")
        cols = st.columns(len(snap))
        for col, (key, m) in zip(cols, snap.items()):
            with col:
                delta = None if m["delta"] is None else f"{m['delta']:+.1f} recently"
                st.metric(m["label"], f"{m['now']:.0f}{m['unit']}", delta=delta)
                if m["class_avg"] is not None:
                    st.caption(f"Class average: {m['class_avg']:.0f}{m['unit']}")
        st.markdown(si.outlook(float(row["velocity"]), snap.get("engagement", {}).get("delta")))
        if len(ws):
            st.markdown("##### Your last weeks, compared with the class average")
            _show(ch.fig_student_behaviour(ws, A.weekly, who="You", ref="Class average"))

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("##### 💪 Your strengths")
            if good:
                for g in good:
                    st.markdown(f"- {g}")
            else:
                st.markdown("- Every step you take counts. Check the focus areas and pick one to start with.")
        with c2:
            st.markdown("##### 🎯 Your top focus areas")
            if tips:
                for t in tips:
                    st.markdown(f"- **{t['area']}:** {t['tip']}")
            else:
                st.markdown("- Nothing urgent. Keep doing what you're doing!")

        st.markdown("##### 🏅 Badges")
        if earned:
            for emoji, title, how in earned:
                st.markdown(f"{emoji} **{title}**: {how}")
        else:
            st.markdown("No badges yet. Your first one is close!")
        if upcoming:
            st.caption("Next to unlock: " + " · ".join(f"{e} {t} ({h})" for e, t, h in upcoming[:2]))

    # ── My Goals ──
    with t_goals:
        st.markdown("##### Progress towards healthy targets")
        for key, label, target in [("attendance", "Attendance", si.TARGETS["attendance"]),
                                   ("assignments_submitted", "Assignments submitted", si.TARGETS["assignments_submitted"]),
                                   ("lms_logins_weekly", "Learning-portal logins per week", si.TARGETS["lms_logins_weekly"])]:
            now = float(base.get(key, 0))
            st.progress(min(max(now / target, 0.0), 1.0), text=f"{label}: {now:.0f} of {target:.0f}")
        st.markdown("---")
        st.markdown("##### 🧭 Try a goal: what if I improve...?")
        st.caption("Move the sliders to see how your status could change. This is a what-if, not a promise.")
        sid = student_id
        g1, g2, g3 = st.columns(3)
        att0, asg0, lms0 = (_clamp(base.get("attendance", 0), 0, 100), _clamp(base.get("assignments_submitted", 0), 0, 100),
                            _clamp(base.get("lms_logins_weekly", 0), 0, 30))
        new_att = g1.slider("My attendance (%)", 0, 100, _clamp(att0 + 10, 0, 100), key=f"sv_att_{sid}")
        new_asg = g2.slider("Assignments I submit (%)", 0, 100, _clamp(asg0 + 10, 0, 100), key=f"sv_asg_{sid}")
        new_lms = g3.slider("Portal logins per week", 0, 30, _clamp(lms0 + 2, 0, 30), key=f"sv_lms_{sid}")
        _, new_level = predict_with_overrides(A.model, base, {"attendance": new_att, "assignments_submitted": new_asg,
                                                              "lms_logins_weekly": new_lms})
        new_status = si.friendly_status(new_level, "Stable", "Normal")
        order = {"lets_talk": 0, "keep_going": 1, "on_track": 2}
        if order[new_status["key"]] > order[status["key"]]:
            st.success(f"With these goals your status could move from **{status['emoji']} {status['label']}** to "
                       f"**{new_status['emoji']} {new_status['label']}**. 🎉")
        elif new_status["key"] == status["key"]:
            st.info(f"You'd stay **{status['emoji']} {status['label']}**, and every improvement still builds your habits. "
                    "Try a bigger step to see what changes.")
        else:
            st.warning("These numbers are lower than today. Move the sliders up to see how you can improve.")

    # ── My Support ──
    with t_support:
        st.markdown("##### Support you have had")
        log = iv.list_interventions()
        mine = log[log["student_id"] == student_id] if len(log) else log
        if len(mine):
            rows = []
            for _, r in mine.iterrows():
                what, how = si.friendly_support(r["intervention_type"], r["status"], r["verdict"])
                rows.append({"Date": str(r["created_at"])[:10], "Support": what, "How it went": how})
            st.dataframe(pd.DataFrame(rows), hide_index=True)
        else:
            st.info("No support sessions yet. If you'd like one, use the **Ask for Help** tab.")
        st.markdown("##### Who can help?")
        st.markdown("- **Your mentor / class teacher** for attendance and studies\n"
                    "- **The college office** for fees and scholarships\n"
                    "- **The college counsellor** if you feel stressed or overwhelmed")

    # ── Ask for help ──
    with t_help:
        st.markdown("##### Need a hand? Tell your teachers.")
        st.caption("Asking for help is a strength. Your message goes only to your teachers.")
        if preview:
            st.info("The help form is switched off in preview mode.")
        else:
            with st.form(f"sv_help_form_{student_id}"):
                category = st.selectbox("What is it about?", portal.CATEGORIES, key=f"sv_cat_{student_id}")
                message = st.text_area("Your message", max_chars=1000, key=f"sv_msg_{student_id}",
                                       placeholder="Write a few words. You can keep it short.")
                sent = st.form_submit_button("Send to my teachers")
            if sent:
                try:
                    portal.create_request(student_id, row["name"], category, message)
                    st.success("Sent! Your teacher will reply here.")
                except ValueError as e:
                    st.warning(str(e))
        st.markdown("##### Your messages")
        mine_req = portal.list_requests(student_id=student_id)
        if mine_req.empty:
            st.caption("You haven't sent any messages yet.")
        for _, r in mine_req.iterrows():
            icon = {"New": "🕒", "Seen": "👀", "Resolved": "✅"}.get(r["status"], "")
            with st.expander(f"{icon} {r['created_at']} · {r['category']} · {r['status']}"):
                st.markdown(f"**You:** {r['message']}")
                if isinstance(r["teacher_reply"], str) and r["teacher_reply"]:
                    st.markdown(f"**Your teacher:** {r['teacher_reply']}")
                else:
                    st.caption("Waiting for a reply.")
        st.caption("If you ever feel overwhelmed, please talk to your college counsellor or someone you trust.")
