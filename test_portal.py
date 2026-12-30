"""
test_portal.py - checks the login system, the help-request flow and, most importantly, that STUDENTS only ever see
friendly, private information. No Streamlit needed.

Run with:   python test_portal.py
"""

import os
import tempfile

import pandas as pd

import auth
import portal
import student_insights as si
from engagement import add_engagement
from model import explain_instance, model_features
from pipeline import run_analysis
from preprocess import generate_synthetic_data, generate_weekly_data

FORBIDDEN = ["dropout", "critical", "probab", "income", "cluster", "anomal", "isolation", "shap", "risk", "gender", "poor", "fail"]


def check(name, cond, extra=""):
    print(("PASS  " if cond else "FAIL  ") + name + (f"   {extra}" if (extra and not cond) else ""))
    if not cond:
        raise SystemExit(1)


def main():
    tmp = tempfile.mkdtemp()
    auth.DB_PATH = os.path.join(tmp, "auth.db")
    portal.BASE, portal.DB_PATH, portal.PUB_DIR = tmp, os.path.join(tmp, "portal.db"), os.path.join(tmp, "pub")

    # ── accounts and login ──
    check("first run creates the default teacher", auth.ensure_default_teacher() and auth.default_password_in_use())
    check("teacher can sign in", auth.authenticate("teacher", "teacher123")[0]["role"] == "teacher")
    check("weak and default passwords are refused", not auth.change_password("teacher", "abc")[0] and not auth.change_password("teacher", "teacher123")[0])
    check("password change works and removes the default", auth.change_password("teacher", "MyStrongPass1")[0] and not auth.default_password_in_use())
    students = pd.DataFrame({"student_id": ["S0001", "S0002"], "name": ["Asha K.", "Ravi T."]})
    creds = auth.create_student_accounts(students)
    check("student accounts get 6-digit PINs", creds["pin"].str.fullmatch(r"\d{6}").all() and len(creds) == 2)
    check("creating accounts again does not overwrite PINs", len(auth.create_student_accounts(students)) == 0)
    user, _ = auth.authenticate("s0001", creds.iloc[0].pin)
    check("student signs in with a lower-case ID", user is not None and user["student_id"] == "S0001" and user["role"] == "student")
    check("wrong PIN gives a generic message", auth.authenticate("S0001", "000000")[1] == auth.authenticate("NOBODY", "x")[1])
    for _ in range(auth.MAX_FAILS):
        auth.authenticate("S0002", "bad")
    check("account locks after repeated wrong PINs", "Too many" in auth.authenticate("S0002", creds.iloc[1].pin)[1])
    new_pin = auth.reset_student_pin("S0001")
    check("PIN reset invalidates the old PIN", auth.authenticate("S0001", new_pin)[0] is not None and auth.authenticate("S0001", creds.iloc[0].pin)[0] is None)

    # ── help requests ──
    rid = portal.create_request("S0001", "Asha K.", "A subject I find hard", "Maths is difficult")
    check("a student can send a request", portal.request_counts()["New"] == 1)
    portal.update_request(rid, "Resolved", "Join the Thursday tutorial")
    r = portal.list_requests(student_id="S0001").iloc[0]
    check("the teacher's reply reaches the student", r.status == "Resolved" and "Thursday" in r.teacher_reply)
    check("a student sees only their own requests", portal.list_requests(student_id="S0002").empty)
    try:
        portal.create_request("S0001", "x", "Something else", "   ")
        check("empty messages are rejected", False)
    except ValueError:
        check("empty messages are rejected", True)
    info = portal.publish(students, pd.DataFrame({"student_id": ["S0001"], "week": [1]}), "test")
    check("publishing and loading round-trips", portal.published_info()["students"] == 2 and len(portal.load_published()[0]) == 2 and info["students"] == 2)

    # ── student-facing language, for EVERY student ──
    df = generate_synthetic_data(400)
    wk = generate_weekly_data(df)
    A = run_analysis(df, wk, "forest", 0.08, 4)
    avg = si.class_averages(A.roster)
    weekly = add_engagement(A.weekly)
    feats = model_features(A.model)
    statuses, leaks = set(), []
    for _, row in A.roster.head(150).iterrows():
        base = row.to_dict()
        st_ = si.friendly_status(row["risk_level"], row["trend"], row["anomaly_type"])
        statuses.add(st_["key"])
        X = pd.DataFrame([[base.get(f, 0) for f in feats]], columns=feats)
        contrib, _ = explain_instance(A.model, X, A.X_cols)
        snap = si.snapshot(base, weekly[weekly.student_id == row["student_id"]], avg)
        earned, nxt = si.badges(base, snap, float(row["velocity"]))
        pieces = [st_["label"], st_["message"], si.outlook(float(row["velocity"]), snap.get("engagement", {}).get("delta"))]
        pieces += [t["area"] + " " + t["tip"] for t in si.focus_tips(base, contrib)] + si.strengths(base, avg)
        pieces += [f"{e} {t} {h}" for e, t, h in earned + nxt]
        text = " ".join(pieces).lower()
        leaks += [w for w in FORBIDDEN if w in text]
    check("all three friendly statuses are used", statuses == {"on_track", "keep_going", "lets_talk"})
    check("student text never mentions risk, dropout, income, clusters or labels", not leaks, str(set(leaks)))
    check("High/Critical students get 'Let's talk', never a scary label",
          si.friendly_status("Critical")["label"] == "Let's talk" and si.friendly_status("High")["label"] == "Let's talk")
    check("a student with no weekly history still gets a snapshot", len(si.snapshot(A.roster.iloc[0].to_dict(), weekly.iloc[0:0], avg)) >= 4)
    check("support notes are never exposed", si.friendly_support("Counselling session", "Follow-up done", "Effective")[1].startswith("It helped"))
    print("\nAll portal checks passed.")


if __name__ == "__main__":
    main()
