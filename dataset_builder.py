"""
dataset_builder.py - builds the sample college dataset for the project.

    make_truth()  -> students + weekly tables with realistic relationships (the "ground truth")
    make_raw()    -> the same data after the kind of damage real college records suffer
                     (typos, mixed formats, missing values, duplicates, impossible numbers ...)

Run `python dataset_builder.py` to (re)create  sample_data/raw_students.csv  and  sample_data/raw_weekly.csv.
The data is SYNTHETIC (no real students), but it is built with realistic relationships:
low attendance, weak marks, few LMS logins, missing assignments, long absence from the portal and low family
income all raise the chance of dropout; about 20% of students drop out.
"""

import os

import numpy as np
import pandas as pd

from preprocess import FIRST_NAMES, generate_weekly_data

DEPARTMENTS = ["CSE", "IT", "ECE", "EEE", "MECH", "CIVIL"]
DEPT_WEIGHTS = [0.28, 0.16, 0.20, 0.12, 0.14, 0.10]
DEPT_VARIANTS = {
    "CSE": ["CSE", "cse", "Computer Science", "Computer Science & Engineering", "CS ", "C.S.E"],
    "IT": ["IT", "it", "Information Technology", "I.T."],
    "ECE": ["ECE", "ece", "Electronics & Communication", "E.C.E", "Electronics and Communication Engg"],
    "EEE": ["EEE", "eee", "Electrical & Electronics", "E.E.E"],
    "MECH": ["MECH", "Mech", "Mechanical", "Mechanical Engineering"],
    "CIVIL": ["CIVIL", "Civil", "civil engineering"],
}
MISSING_TOKENS = ["", "NA", "N/A", "-", "?", "null", "nan"]


def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


# ─────────────────────────────────────────────────────────────────────────────
# 1. TRUTH: clean, realistic data
# ─────────────────────────────────────────────────────────────────────────────
def make_truth(n=1500, seed=2026, weeks=12, dropout_rate=0.20):
    rng = np.random.default_rng(seed)
    year = rng.choice([1, 2, 3, 4], n, p=[0.30, 0.27, 0.25, 0.18])
    age = np.clip(17 + year + rng.choice([0, 1, 1, 2], n), 17, 26)
    gender = rng.choice(["M", "F"], n, p=[0.58, 0.42])
    dept = rng.choice(DEPARTMENTS, n, p=DEPT_WEIGHTS)

    ability = rng.normal(size=n)                                   # academic ability
    engage = 0.5 * ability + np.sqrt(0.75) * rng.normal(size=n)    # engagement trait

    income = np.clip(rng.lognormal(np.log(26000), 0.55, n), 5000, 150000)
    income = (income / 500).round() * 500                           # monthly family income in Rs
    scholarship = rng.random(n) < np.where(income < 18000, 0.50, 0.15)
    hostel = rng.random(n) < 0.45

    attendance = np.clip(72 + 10 * engage + 4 * ability + rng.normal(0, 7, n), 20, 100)
    marks = np.clip(62 + 13 * ability + 4 * engage + rng.normal(0, 6, n), 12, 98)
    assignments = np.clip(78 + 11 * engage + rng.normal(0, 9, n), 8, 100)
    lms = np.clip(np.round(8 + 3 * engage + rng.normal(0, 2.2, n)), 0, 30)
    days = np.clip(rng.exponential(4.0 * np.exp(-0.35 * engage)), 0, 60).astype(int)
    peer = np.clip(60 + 9 * engage + rng.normal(0, 13, n), 5, 100)

    z = (-0.05 * (attendance - 70) - 0.035 * (marks - 60) - 0.03 * (assignments - 75) - 0.12 * (lms - 8)
         + 0.04 * days + 0.8 * (income < 12000) - 0.5 * scholarship + rng.normal(0, 0.7, n))
    lo, hi = -10.0, 10.0                                            # find the intercept that gives the target rate
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if _sigmoid(z + mid).mean() < dropout_rate else (lo, mid)
    dropout = (rng.random(n) < _sigmoid(z + (lo + hi) / 2)).astype(int)

    initials = np.array(list("ABCDEFGHJKLMNPRSTV"))
    names = [f"{FIRST_NAMES[rng.integers(0, len(FIRST_NAMES))]} {initials[rng.integers(0, len(initials))]}." for _ in range(n)]

    students = pd.DataFrame({
        "student_id": [f"S{i + 1:04d}" for i in range(n)], "name": names, "age": age, "gender": gender,
        "department": dept, "year": year, "attendance": attendance.round(1), "marks": marks.round(1),
        "parent_income": income.astype(int), "lms_logins_weekly": lms.astype(int),
        "assignments_submitted": assignments.round(1), "days_since_last_login": days,
        "peer_interaction_score": peer.round(1), "scholarship": np.where(scholarship, "Yes", "No"),
        "residence": np.where(hostel, "Hostel", "Day Scholar"), "dropout": dropout,
    })
    weekly = generate_weekly_data(students, weeks=weeks, seed=seed)
    return students, weekly


# ─────────────────────────────────────────────────────────────────────────────
# 2. RAW: the same data after real-world damage
# ─────────────────────────────────────────────────────────────────────────────
def _messy_id(sid, rng):
    r, digits = rng.random(), sid[1:]
    if r < 0.78:
        return sid
    if r < 0.86:
        return sid.lower()
    if r < 0.92:
        return f" {sid} "
    if r < 0.96:
        return f"S-{digits}"
    return str(int(digits))                       # '12' instead of 'S0012'


def _num_col(rng, values, *, p_missing, fmt=None, p_fmt=0.0, p_frac=0.0, p_scale10=0.0, p_bad=0.0, bad_pool=(),
             decimals=1, p_sentinel=0.0, sentinel_pool=()):
    """Turn numbers into strings with realistic problems. Returns (strings, lossy_mask)."""
    out, lossy = [], np.zeros(len(values), dtype=bool)
    for i, v in enumerate(values):
        r = rng.random()
        if r < p_missing:
            out.append(MISSING_TOKENS[rng.integers(0, len(MISSING_TOKENS))]); lossy[i] = True; continue
        r -= p_missing
        if r < p_bad:
            out.append(str(bad_pool[rng.integers(0, len(bad_pool))])); lossy[i] = True; continue
        r -= p_bad
        if r < p_sentinel:
            out.append(str(sentinel_pool[rng.integers(0, len(sentinel_pool))])); lossy[i] = True; continue
        r -= p_sentinel
        if r < p_frac:
            out.append(f"{v / 100:.3f}"); continue
        r -= p_frac
        if r < p_scale10:
            out.append(f"{v / 10:.1f}"); continue
        r -= p_scale10
        if fmt is not None and r < p_fmt:
            out.append(fmt(v, rng)); continue
        out.append(f"{v:.{decimals}f}" if decimals else str(int(round(v))))
    return out, lossy


def make_raw(students, weekly, seed=7):
    """Returns (raw_students, raw_weekly, lossy) where `lossy` lists the corrupted-beyond-repair cells."""
    rng = np.random.default_rng(seed)
    n = len(students)
    lossy = {}

    def pct(v, r):
        return f"{v:.1f}%" if r.random() < 0.5 else f"{v:.1f} %"

    def rupees(v, r):
        return [f"₹{int(v):,}", f"Rs. {int(v)}", f"{int(v):,}", f"Rs {int(v):,}/-"][r.integers(0, 4)]

    cols = {}
    cols["Student ID"] = [_messy_id(s, rng) for s in students["student_id"]]
    cols["Student Name"] = [(nm.upper() if (r := rng.random()) < 0.06 else nm.lower() if r < 0.11 else f"  {nm.replace(' ', '  ')} " if r < 0.15 else nm)
                            for nm in students["name"]]
    cols["Age"], lossy["age"] = _num_col(rng, students["age"], p_missing=0.02, p_bad=0.006, bad_pool=[5, 190, 0, -1, 250], decimals=0)
    gmap = {"M": ["M", "m", "Male", "MALE", "male", " M"], "F": ["F", "f", "Female", "FEMALE", "female", "F "]}
    g = []
    for v in students["gender"]:
        r = rng.random()
        g.append(rng.choice(MISSING_TOKENS + ["Other", "Not specified"]) if r < 0.015 else gmap[v][rng.integers(0, 6)])
    cols["Gender"] = g
    cols["Department"] = [DEPT_VARIANTS[d][rng.integers(0, len(DEPT_VARIANTS[d]))] if rng.random() > 0.01 else "" for d in students["department"]]
    cols["Year"] = [("" if rng.random() < 0.01 else [str(y), f"{y}{['st','nd','rd','th'][y - 1]}", f"{y}{['st','nd','rd','th'][y - 1]} Year", f"Year {y}"][rng.integers(0, 4)])
                    for y in students["year"]]
    cols["Attendance (%)"], lossy["attendance"] = _num_col(rng, students["attendance"], p_missing=0.04, p_bad=0.006, bad_pool=[105, 120, 140, -5, 250],
                                                           fmt=pct, p_fmt=0.08, p_frac=0.04)
    cols["Avg Marks"], lossy["marks"] = _num_col(rng, students["marks"], p_missing=0.03, p_bad=0.005, bad_pool=[-3, 120, 135, 999], p_scale10=0.03)
    cols["Family Income (Rs/month)"], lossy["parent_income"] = _num_col(rng, students["parent_income"], p_missing=0.08, p_bad=0.007,
                                                                          bad_pool=[9999999, 0, -1, 99999999], fmt=rupees, p_fmt=0.12, decimals=0)
    cols["LMS Logins/Week"], lossy["lms_logins_weekly"] = _num_col(rng, students["lms_logins_weekly"], p_missing=0.06, p_bad=0.004, bad_pool=[250, -1, 999], decimals=0)
    cols["Assignments Submitted (%)"], lossy["assignments_submitted"] = _num_col(rng, students["assignments_submitted"], p_missing=0.05, p_bad=0.005,
                                                                                bad_pool=[110, 150, -10], fmt=pct, p_fmt=0.10)
    cols["Days Since Last Login"], lossy["days_since_last_login"] = _num_col(rng, students["days_since_last_login"], p_missing=0.05, p_sentinel=0.012,
                                                                              sentinel_pool=[999, 9999, -1], decimals=0)
    cols["Peer Interaction Score"], lossy["peer_interaction_score"] = _num_col(rng, students["peer_interaction_score"], p_missing=0.10)
    yn = {"Yes": ["Yes", "Y", "yes", "TRUE"], "No": ["No", "N", "no", "FALSE"]}
    cols["Scholarship"] = [yn[v][rng.integers(0, 4)] if rng.random() > 0.02 else "" for v in students["scholarship"]]
    cols["Residence"] = [(["Hostel", "hostel", "HOSTEL"] if v == "Hostel" else ["Day Scholar", "Day-Scholar", "DAY SCHOLAR", "day scholar"])[rng.integers(0, 3)]
                         if rng.random() > 0.02 else "" for v in students["residence"]]
    dmap = {1: ["1", "Yes", "Dropped", "TRUE"], 0: ["0", "No", "Continuing", "FALSE"]}
    cols["Dropped Out"] = [dmap[v][rng.integers(0, 4)] if rng.random() > 0.01 else "" for v in students["dropout"]]
    raw = pd.DataFrame(cols).astype(str)
    lossy = {k: set(students["student_id"][v]) for k, v in lossy.items()}

    # duplicates: exact copies, plus stale copies of the same student with some fields blanked
    exact = raw.sample(frac=0.02, random_state=seed)
    stale = raw.sample(frac=0.01, random_state=seed + 1).copy()
    for c in ["Attendance (%)", "Avg Marks", "LMS Logins/Week", "Peer Interaction Score"]:
        stale.loc[stale.sample(frac=0.6, random_state=seed + 2).index, c] = "NA"
    raw = pd.concat([raw, exact, stale]).sample(frac=1, random_state=seed + 3).reset_index(drop=True)

    # ── weekly ──
    w = weekly.copy()
    w = w[rng.random(len(w)) > 0.06]                                   # 6% of weekly rows never recorded
    lows = rng.choice(students["student_id"], 12, replace=False)        # a few students with only 2 weeks of data
    w = w[~(w["student_id"].isin(lows) & (w["week"] > 2))]
    wid = [_messy_id(s, rng) for s in w["student_id"]]
    wk = [(str(k) if (r := rng.random()) < 0.7 else f"Week {k}" if r < 0.85 else f"W{k}") for k in w["week"]]
    wa, _ = _num_col(rng, w["attendance"], p_missing=0.03, p_bad=0.003, bad_pool=[105, 150, -5], fmt=pct, p_fmt=0.06)
    wl, _ = _num_col(rng, w["lms_logins_weekly"], p_missing=0.03, p_bad=0.002, bad_pool=[-1, 250], decimals=0)
    ws, _ = _num_col(rng, w["assignments_submitted"], p_missing=0.03, p_bad=0.003, bad_pool=[110, -10], fmt=pct, p_fmt=0.06)
    raw_w = pd.DataFrame({"Student ID": wid, "Week No": wk, "Attendance (%)": wa, "LMS Logins": wl, "Assignments %": ws}).astype(str)
    orphans = pd.DataFrame({"Student ID": [f"S{9000 + i}" for i in range(20) for _ in range(4)], "Week No": ["1", "2", "3", "4"] * 20,
                            "Attendance (%)": "70", "LMS Logins": "5", "Assignments %": "75"})
    dups = raw_w.sample(frac=0.015, random_state=seed + 4)
    raw_w = pd.concat([raw_w, orphans, dups]).sample(frac=1, random_state=seed + 5).reset_index(drop=True)
    return raw, raw_w, lossy


def build_files(out_dir="sample_data", n=1500, seed=2026):
    os.makedirs(out_dir, exist_ok=True)
    students, weekly = make_truth(n=n, seed=seed)
    raw_s, raw_w, _ = make_raw(students, weekly, seed=seed + 5)
    raw_s.to_csv(os.path.join(out_dir, "raw_students.csv"), index=False)
    raw_w.to_csv(os.path.join(out_dir, "raw_weekly.csv"), index=False)
    return students, weekly, raw_s, raw_w


if __name__ == "__main__":
    s, w, rs, rw = build_files()
    print(f"truth: {len(s)} students, {len(w)} weekly rows, dropout rate {s['dropout'].mean():.1%}")
    print(f"raw  : {len(rs)} student rows, {len(rw)} weekly rows  ->  sample_data/raw_students.csv, raw_weekly.csv")
