"""
test_cleaning.py - proves the cleaner works by damaging known-good data and checking it recovers.

Run with:   python test_cleaning.py
"""

import numpy as np
import pandas as pd

from data_cleaning import clean_students, clean_weekly, normalise_ids
from dataset_builder import make_raw, make_truth


def check(name, cond):
    print(("PASS  " if cond else "FAIL  ") + name)
    if not cond:
        raise SystemExit(1)


def main():
    truth_s, truth_w = make_truth(n=800, seed=11)
    raw_s, raw_w, lossy = make_raw(truth_s, truth_w, seed=12)
    raw_s.to_csv("reports/_t_s.csv", index=False)          # go through CSV like a real user (pandas treats 'NA' as missing)
    raw_w.to_csv("reports/_t_w.csv", index=False)
    cs, rs = clean_students(pd.read_csv("reports/_t_s.csv"))
    cw, rw = clean_weekly(pd.read_csv("reports/_t_w.csv"), valid_ids=cs["student_id"])

    check("IDs are repaired to one format", cs["student_id"].str.fullmatch(r"S\d{4}").all())
    check("no duplicate students", cs["student_id"].is_unique)
    check("no missing values remain", cs.isna().sum().sum() == 0 and cw.isna().sum().sum() == 0)
    check("gender is only M or F", set(cs["gender"]) <= {"M", "F"})
    check("departments are standardised", set(cs["department"]) <= {"CSE", "IT", "ECE", "EEE", "MECH", "CIVIL"})
    check("dropout is 0/1", set(cs["dropout"]) <= {0, 1})
    ranges = {"age": (15, 45), "attendance": (0, 100), "marks": (0, 100), "parent_income": (1000, 500000),
              "lms_logins_weekly": (0, 60), "assignments_submitted": (0, 100), "days_since_last_login": (0, 365)}
    check("every numeric column is inside its valid range", all(cs[c].between(lo, hi).all() for c, (lo, hi) in ranges.items()))

    t = truth_s.set_index("student_id").loc[cs["student_id"]].reset_index()
    for c, tol in [("age", 0), ("attendance", 0.6), ("marks", 0.6), ("parent_income", 0), ("lms_logins_weekly", 0),
                   ("assignments_submitted", 0.6), ("days_since_last_login", 0)]:
        ok = ~cs["student_id"].isin(lossy[c]).values
        diff = np.abs(cs[c].astype(float).values - t[c].astype(float).values)[ok]
        check(f"{c}: formats/scales fully recovered ({ok.sum()} cells)", (diff <= tol + 1e-9).all())
    check("dropout labels match the truth exactly", (cs["dropout"].values == t["dropout"].values).all())

    check("weekly: no duplicate (student, week)", not cw.duplicated(["student_id", "week"]).any())
    check("weekly: no orphan students", cw["student_id"].isin(cs["student_id"]).all())
    check("weekly: every student has at least 4 weeks", cw.groupby("student_id")["week"].nunique().min() >= 4)
    m = cw.merge(truth_w, on=["student_id", "week"], suffixes=("", "_t"))
    check("weekly: values match the truth (median error 0)", (m["attendance"] - m["attendance_t"]).abs().median() == 0)

    # messy ID forms and an already-clean file must both work
    ids, _ = normalise_ids(pd.Series(["s12", " S0012 ", "S-0012", "12", "S0012", "21CS045"]), 4)
    check("ID normaliser: all forms of S0012 agree, other formats untouched", list(ids)[:5] == ["S0012"] * 5 and ids.iloc[5] == "21CS045")
    again, rep2 = clean_students(cs.copy())
    check("cleaning an already-clean file changes nothing", len(again) == len(cs) and rep2.summary()["values_imputed"] == 0
          and rep2.summary()["duplicates_removed"] == 0)
    print("\nAll cleaning checks passed.")


if __name__ == "__main__":
    import os
    os.makedirs("reports", exist_ok=True)
    main()
    for f in ("reports/_t_s.csv", "reports/_t_w.csv"):
        if os.path.exists(f):
            os.remove(f)
