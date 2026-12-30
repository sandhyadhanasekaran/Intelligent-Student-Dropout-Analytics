"""
clean_data.py - clean raw student data from the command line.

    python clean_data.py                                   # cleans the included sample files
    python clean_data.py --students my_students.csv --weekly my_weekly.csv --out cleaned/

Writes  clean_students.csv, clean_weekly.csv  and  cleaning_report.md  into the output folder.
Then upload the cleaned files in the app (Upload CSV), or just upload the raw ones, as the app cleans on load too.
"""

import argparse
import os
import sys

import pandas as pd

from data_cleaning import clean_students, clean_weekly, profile


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    sample = os.path.join(here, "sample_data")
    ap = argparse.ArgumentParser(description="Clean raw student / weekly CSV files.")
    ap.add_argument("--students", default=os.path.join(sample, "raw_students.csv"), help="raw student CSV")
    ap.add_argument("--weekly", default=os.path.join(sample, "raw_weekly.csv"), help="raw weekly CSV (optional)")
    ap.add_argument("--out", default=sample, help="output folder")
    ap.add_argument("--no-target", action="store_true", help="the file has no dropout column (prediction only)")
    args = ap.parse_args()

    if not os.path.exists(args.students):
        sys.exit(f"Student file not found: {args.students}")
    os.makedirs(args.out, exist_ok=True)

    print(f"Reading {args.students} ...")
    cs, rs = clean_students(pd.read_csv(args.students), require_target=not args.no_target)
    cs.to_csv(os.path.join(args.out, "clean_students.csv"), index=False)
    report = rs.to_markdown(profile(cs))
    s = rs.summary()
    print(f"  students: {s['rows_in']} -> {s['rows_out']} rows | repaired {s['values_repaired']} | impossible removed {s['invalid_removed']} "
          f"| gaps filled {s['values_imputed']} | duplicates removed {s['duplicates_removed']}")

    if args.weekly and os.path.exists(args.weekly):
        print(f"Reading {args.weekly} ...")
        cw, rw = clean_weekly(pd.read_csv(args.weekly), valid_ids=cs["student_id"])
        cw.to_csv(os.path.join(args.out, "clean_weekly.csv"), index=False)
        report += "\n\n" + rw.to_markdown()
        w = rw.summary()
        print(f"  weekly:   {w['rows_in']} -> {w['rows_out']} rows | duplicates removed {w['duplicates_removed']} | gaps filled {w['values_imputed']}")
    else:
        print("No weekly file found: skipped (the app can simulate a weekly history).")

    with open(os.path.join(args.out, "cleaning_report.md"), "w", encoding="utf-8") as f:
        f.write(report)
    print(f"\nDone. Files written to: {os.path.abspath(args.out)}")
    print("  clean_students.csv, clean_weekly.csv, cleaning_report.md")


if __name__ == "__main__":
    main()
