"""
data_cleaning.py - Module 2 (Data Preprocessing): turn messy college records into a model-ready dataset.

    clean_students(raw_df)              -> (clean_df, CleaningReport)
    clean_weekly(raw_df, valid_ids)     -> (clean_df, CleaningReport)

Every fix is rule-based and logged, so the report tells you exactly what was changed and how often:
  1. standardise column names (even if they are called "Attendance (%)" or "Family Income (Rs/month)")
  2. trim spaces and turn placeholders ('NA', '?', '-', 'null' ...) into real missing values
  3. repair student IDs ('s12', 'S-0012', ' S0012 ', '12'  ->  'S0012')
  4. read numbers out of text ('78%', 'Rs. 25,000', '₹16,500')
  5. fix scales (0.78 -> 78%, GPA 7.8 -> 78 marks) and placeholder codes (999 days)
  6. remove impossible values (attendance 140, age 190, income 99,999,999)
  7. normalise categories (gender, department, year, scholarship, residence, dropout label)
  8. remove duplicates (exact copies, and stale records of the same student)
  9. drop unusable rows, then fill the remaining gaps with medians / most common values
 10. final validation of every column
"""

import re
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np
import pandas as pd

MISSING_TOKENS = {"", "na", "n/a", "nan", "null", "none", "nil", "-", "--", "?", "missing", "unknown", "not available",
                  "not specified", "#n/a", "n.a."}

# canonical column -> regex that recognises the many names people give it (checked in this order)
_STUDENT_RULES = [
    ("days_since_last_login", r"days.*(since|last).*login|last.*login|inactive|days_away|absent_days"),
    ("lms_logins_weekly", r"lms|login"),
    ("assignments_submitted", r"assign|submission"),
    ("attendance", r"attend"),
    ("parent_income", r"income|salary"),
    ("peer_interaction_score", r"peer|social"),
    ("dropout", r"drop|churn|target|label|withdraw"),
    ("gender", r"gender|(^|_)sex($|_)"),
    ("department", r"depart|(^|_)dept|branch|stream"),
    ("scholarship", r"scholar"),
    ("residence", r"resid|hostel|accommodation"),
    ("name", r"name"),
    ("student_id", r"(^|_)id($|_)|roll|reg_?no|regist|enrol"),
    ("marks", r"mark|score|grade|percentage|cgpa|gpa"),
    ("age", r"(^|_)age($|_)"),
    ("year", r"year|semester|(^|_)sem($|_)"),
]
_WEEKLY_RULES = [
    ("lms_logins_weekly", r"lms|login"),
    ("assignments_submitted", r"assign|submission"),
    ("attendance", r"attend"),
    ("week", r"week|(^|_)wk($|_)"),
    ("student_id", r"(^|_)id($|_)|roll|reg_?no|regist|enrol"),
]

# column -> (min, max, integer?, fraction_scale?, gpa10_scale?)
NUMERIC_RULES = {
    "age": dict(lo=15, hi=45, integer=True),
    "year": dict(lo=1, hi=6, integer=True),
    "attendance": dict(lo=0, hi=100, fraction=True),
    "marks": dict(lo=0, hi=100, gpa10=True),
    "parent_income": dict(lo=1000, hi=500000, integer=True),
    "lms_logins_weekly": dict(lo=0, hi=60, integer=True),
    "assignments_submitted": dict(lo=0, hi=100, fraction=True),
    "days_since_last_login": dict(lo=0, hi=365, integer=True, sentinels=[999, 9999, -1, -999]),
    "peer_interaction_score": dict(lo=0, hi=100, fraction=True),
}
KEY_NUMERIC = ["age", "attendance", "marks", "parent_income"]       # rows missing most of these are unusable
OPTIONAL_DROP_ABOVE = 0.60                                         # optional columns missing more than this are dropped
FINAL_ORDER = ["student_id", "name", "age", "gender", "department", "year", "attendance", "marks", "parent_income",
               "lms_logins_weekly", "assignments_submitted", "days_since_last_login", "peer_interaction_score",
               "scholarship", "residence", "dropout"]


# ─────────────────────────────────────────────────────────────────────────────
# Report
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class CleaningReport:
    kind: str = "students"
    rows_in: int = 0
    rows_out: int = 0
    entries: list = field(default_factory=list)
    missing_before: dict = field(default_factory=dict)    # per column, just before imputation
    missing_after: dict = field(default_factory=dict)
    notes: list = field(default_factory=list)

    def add(self, step, column, issue, count, action):
        if count and count > 0:
            self.entries.append({"step": step, "column": column, "issue": issue, "count": int(count), "action": action})

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.entries, columns=["step", "column", "issue", "count", "action"])

    def total(self, *steps) -> int:
        return int(sum(e["count"] for e in self.entries if e["step"] in steps))

    def summary(self) -> dict:
        return {
            "rows_in": self.rows_in, "rows_out": self.rows_out,
            "rows_removed": max(self.rows_in - self.rows_out, 0),
            "rows_added": max(self.rows_out - self.rows_in, 0),
            "values_repaired": self.total("Formats", "Scales", "Categories", "IDs"),
            "invalid_removed": self.total("Validity"),
            "values_imputed": self.total("Missing values"),
            "duplicates_removed": self.total("Duplicates"),
        }

    def to_markdown(self, profile=None) -> str:
        s = self.summary()
        lines = [f"# Data Cleaning Report ({self.kind})", f"Generated: {datetime.now().strftime('%d %b %Y %H:%M')}", "",
                 "## Summary", "",
                 f"- Rows in: **{s['rows_in']}**  ->  rows out: **{s['rows_out']}**  (removed {s['rows_removed']}, added {s['rows_added']})",
                 f"- Values repaired (formats, scales, categories, IDs): **{s['values_repaired']}**",
                 f"- Impossible values turned into gaps: **{s['invalid_removed']}**",
                 f"- Missing values filled: **{s['values_imputed']}**",
                 f"- Duplicate rows removed: **{s['duplicates_removed']}**", ""]
        if self.notes:
            lines += ["## Notes", ""] + [f"- {n}" for n in self.notes] + [""]
        lines += ["## Every fix, in order", "", "| Step | Column | Issue found | Count | Action |", "|---|---|---|---|---|"]
        for e in self.entries:
            lines.append(f"| {e['step']} | {e['column']} | {e['issue']} | {e['count']} | {e['action']} |")
        if self.missing_before:
            lines += ["", "## Missing values: before and after filling", "", "| Column | Missing before | Missing after |", "|---|---|---|"]
            for c, b in self.missing_before.items():
                lines.append(f"| {c} | {b} | {self.missing_after.get(c, 0)} |")
        if profile is not None:
            p = profile.round(2)
            lines += ["", "## Final dataset profile", "", "| Column | " + " | ".join(p.columns) + " |", "|---|" + "---|" * len(p.columns)]
            lines += [f"| {idx} | " + " | ".join(str(v) for v in row) + " |" for idx, row in zip(p.index, p.values)]
        return "\n".join(lines) + "\n"


# ─────────────────────────────────────────────────────────────────────────────
# Low-level helpers
# ─────────────────────────────────────────────────────────────────────────────
def _snake(name) -> str:
    s = str(name).strip().lower().replace("%", " percent ")
    return re.sub(r"[^a-z0-9]+", "_", s).strip("_")


def standardise_columns(df: pd.DataFrame, rules, rep: CleaningReport):
    """Rename columns to the project's canonical names. Returns (df, mapping)."""
    mapping, used = {}, set()
    for col in df.columns:
        key = _snake(col)
        target = key
        for canon, pattern in rules:
            if re.search(pattern, key):
                target = canon
                break
        if target in used:                       # two columns claim the same meaning: keep the first
            rep.notes.append(f"Column '{col}' also looked like '{target}' and was ignored (kept the first one).")
            continue
        used.add(target)
        mapping[col] = target
    out = df[list(mapping)].rename(columns=mapping)
    renamed = sum(1 for k, v in mapping.items() if str(k) != v)
    rep.add("Columns", "(all)", "Non-standard column names", renamed, "Renamed to the project's standard names")
    return out, mapping


def _blank_to_nan(s: pd.Series):
    """Trim strings, collapse spaces, turn placeholders into NaN. Returns (series, placeholder_count)."""
    s = s.astype(object)

    def fix(v):
        if isinstance(v, str):
            v = re.sub(r"\s+", " ", v.strip())
            return np.nan if v.lower() in MISSING_TOKENS else v
        return v

    out = s.map(fix)
    return out, int((out.isna() & s.notna()).sum())


def _to_number(s: pd.Series):
    """Read numbers out of text such as '78%', 'Rs. 25,000', '₹16,500'. Returns (numeric_series, unparseable_count)."""
    s = s.astype(object)
    out = pd.to_numeric(s, errors="coerce")
    todo = out.isna() & s.notna()
    unparseable = 0
    if todo.any():
        extracted = s[todo].astype(str).str.replace(",", "", regex=False).str.extract(r"(-?\d*\.?\d+)")[0]
        parsed = pd.to_numeric(extracted, errors="coerce")
        out.loc[todo] = parsed
        unparseable = int(parsed.isna().sum())
    return out.astype(float), unparseable, int(todo.sum()) - unparseable


def _id_width(ids: pd.Series) -> int:
    digits = ids.dropna().astype(str).str.strip().str.upper().str.extract(r"^S[-_ ]?(\d+)$")[0].dropna()
    return int(digits.str.len().mode().iloc[0]) if len(digits) else 4


def normalise_ids(ids: pd.Series, width: int | None = None):
    """'s12', 'S-0012', ' S0012 ', '12' -> 'S0012'. IDs in other formats are only trimmed and upper-cased."""
    width = width or _id_width(ids)

    def fix(v):
        if pd.isna(v):
            return np.nan
        t = re.sub(r"\s+", "", str(v)).upper()
        if t.endswith(".0") and t[:-2].isdigit():
            t = t[:-2]
        m = re.fullmatch(r"S?[-_]?(\d+)", t)
        if m:
            return f"S{int(m.group(1)):0{width}d}"
        return t or np.nan

    out = ids.map(fix)
    changed = int(((out != ids.astype(object)) & out.notna() & ids.notna()).sum())
    return out, changed


def _norm_key(v) -> str:
    return re.sub(r"[^a-z0-9]", "", str(v).lower())


def _dept(v):
    if pd.isna(v):
        return np.nan
    k = _norm_key(v)
    if not k:
        return np.nan
    if "informationtech" in k or k == "it":
        return "IT"
    if k in ("cse", "cs") or k.startswith("comput"):
        return "CSE"
    if k in ("ece", "ec") or "communication" in k:
        return "ECE"
    if k in ("eee", "ee") or "electrical" in k:
        return "EEE"
    if k.startswith("mech"):
        return "MECH"
    if k.startswith("civil"):
        return "CIVIL"
    return str(v).strip().title()


def _gender(v):
    k = _norm_key(v)
    if k in ("m", "male", "man", "boy", "1", "10"):
        return "M"
    if k in ("f", "female", "woman", "girl", "0", "00"):
        return "F"
    return np.nan


def _yes_no(v):
    k = _norm_key(v)
    if k in ("yes", "y", "true", "t", "1", "10", "yes1"):
        return "Yes"
    if k in ("no", "n", "false", "f", "0", "00"):
        return "No"
    return np.nan


def _residence(v):
    k = _norm_key(v)
    if "day" in k:
        return "Day Scholar"
    if "hostel" in k or "resid" in k or "campus" in k:
        return "Hostel"
    return np.nan


def _dropout_flag(v):
    k = _norm_key(v)
    if k in ("1", "10", "yes", "y", "true", "t", "dropped", "dropout", "droppedout", "left", "withdrawn", "churned"):
        return 1
    if k in ("0", "00", "no", "n", "false", "f", "continuing", "retained", "enrolled", "active", "graduate", "graduated", "stayed"):
        return 0
    return np.nan


def _year(v):
    m = re.search(r"\d+", str(v))
    if m:
        return int(m.group())
    roman = {"i": 1, "ii": 2, "iii": 3, "iv": 4, "v": 5, "vi": 6}
    return roman.get(_norm_key(v), np.nan)


def _apply_numeric_rules(df: pd.DataFrame, rep: CleaningReport, rules=NUMERIC_RULES, tolerance=0.05):
    """Parse text -> numbers, fix scales and placeholder codes, remove impossible values."""
    for col, rule in rules.items():
        if col not in df.columns:
            continue
        series, unparseable, from_text = _to_number(df[col])
        rep.add("Formats", col, "Numbers stored as text (e.g. '78%', 'Rs. 25,000')", from_text, "Extracted the number")
        rep.add("Validity", col, "Text that contains no number", unparseable, "Set to missing (filled later)")
        valid = series.dropna()
        median = valid.median() if len(valid) else np.nan

        if rule.get("fraction") and len(valid) and median > 5:
            frac = (series > 0) & (series <= 1)
            rep.add("Scales", col, "Values on a 0-1 scale (e.g. 0.78) mixed with a 0-100 scale", frac.sum(), "Multiplied by 100")
            series[frac] = series[frac] * 100
        if rule.get("gpa10") and len(valid) and median > 25:
            gpa = (series > 0) & (series <= 10)
            rep.add("Scales", col, "Values on a 10-point (GPA) scale mixed with a 100-point scale", gpa.sum(), "Multiplied by 10")
            series[gpa] = series[gpa] * 10
        for code in rule.get("sentinels", []):
            hit = series == code
            if hit.any():
                rep.add("Validity", col, f"Placeholder code {code} used instead of a real value", int(hit.sum()), "Set to missing (filled later)")
                series[hit] = np.nan

        lo, hi = rule["lo"], rule["hi"]
        slack = (hi - lo) * tolerance
        near_hi = (series > hi) & (series <= hi + slack) & (hi <= 100)
        rep.add("Validity", col, f"Slightly above the maximum {hi} (rounding/typing)", near_hi.sum(), f"Clipped to {hi}")
        series[near_hi] = hi
        bad = (series < lo) | (series > hi)
        rep.add("Validity", col, f"Impossible values outside {lo}-{hi}", bad.sum(), "Set to missing (filled later)")
        series[bad] = np.nan
        df[col] = series

    if "parent_income" in df.columns:                                  # extreme-but-possible incomes: cap, do not delete
        inc = df["parent_income"].dropna()
        if len(inc) > 20:
            lg = np.log(inc)
            q1, q3 = lg.quantile([0.25, 0.75])
            cap = float(np.exp(q3 + 3 * (q3 - q1)))
            high = df["parent_income"] > cap
            rep.add("Validity", "parent_income", f"Extreme outliers above Rs {cap:,.0f}", high.sum(), "Capped at that value (log-IQR rule)")
            df.loc[high, "parent_income"] = cap
    return df


def _impute(df: pd.DataFrame, rep: CleaningReport, numeric_cols, categorical_cols):
    rep.missing_before = {c: int(df[c].isna().sum()) for c in df.columns if df[c].isna().any()}
    for col in numeric_cols:
        if col in df.columns and df[col].isna().any():
            med = df[col].median()
            if pd.isna(med):
                med = (NUMERIC_RULES[col]["lo"] + NUMERIC_RULES[col]["hi"]) / 2
            rep.add("Missing values", col, "Missing value", df[col].isna().sum(), f"Filled with the median ({med:.1f})")
            df[col] = df[col].fillna(med)
    for col in categorical_cols:
        if col in df.columns and df[col].isna().any():
            mode = df[col].mode()
            fill = mode.iloc[0] if len(mode) else "Unknown"
            rep.add("Missing values", col, "Missing or unrecognised value", df[col].isna().sum(), f"Filled with the most common value ('{fill}')")
            df[col] = df[col].fillna(fill)
    rep.missing_after = {c: int(df[c].isna().sum()) for c in rep.missing_before}
    return df


# ─────────────────────────────────────────────────────────────────────────────
# STUDENT TABLE
# ─────────────────────────────────────────────────────────────────────────────
def clean_students(raw: pd.DataFrame, require_target: bool = True):
    rep = CleaningReport(kind="students", rows_in=len(raw))
    df, _ = standardise_columns(raw.copy(), _STUDENT_RULES, rep)

    # 1. trim + placeholders
    placeholders = 0
    for col in df.columns:
        if df[col].dtype == object or str(df[col].dtype).startswith(("str", "string")):
            df[col], n = _blank_to_nan(df[col])
            placeholders += n
    rep.add("Formats", "(all)", "Placeholders such as 'NA', '?', '-', 'null'", placeholders, "Converted to real missing values")

    # 2. IDs
    if "student_id" not in df.columns:
        df.insert(0, "student_id", [f"S{i + 1:04d}" for i in range(len(df))])
        rep.notes.append("No ID column found: IDs S0001, S0002 ... were created.")
    df["student_id"], changed = normalise_ids(df["student_id"])
    rep.add("IDs", "student_id", "Inconsistent ID formats (s12, S-0012, spaces, digits only)", changed, "Standardised to S0012 style")
    no_id = df["student_id"].isna()
    rep.add("Validity", "student_id", "Rows without a student ID", no_id.sum(), "Row removed (cannot be linked to weekly data)")
    df = df[~no_id]

    # 3. text columns
    if "name" in df.columns:
        before = df["name"].copy()
        df["name"] = df["name"].map(lambda v: re.sub(r"\s+", " ", str(v)).strip().title() if pd.notna(v) else v)
        rep.add("Formats", "name", "Names in UPPER/lower case or with extra spaces", (before.fillna("") != df["name"].fillna("")).sum(), "Trimmed and title-cased")
    for col, fn, label in [("gender", _gender, "Gender written many ways (M, male, MALE, f ...)"),
                           ("department", _dept, "Department spelt many ways (cse, Computer Science ...)"),
                           ("scholarship", _yes_no, "Yes/No written many ways (Y, TRUE, no ...)"),
                           ("residence", _residence, "Residence written many ways (hostel, HOSTEL, Day-Scholar ...)")]:
        if col in df.columns:
            before = df[col].copy()
            df[col] = df[col].map(fn)
            changed = ((before.astype(object) != df[col].astype(object)) & before.notna() & df[col].notna()).sum()
            rep.add("Categories", col, label, changed, "Mapped to one standard label")
            unknown = (before.notna() & df[col].isna()).sum()
            rep.add("Categories", col, "Unrecognised category", unknown, "Set to missing (filled later)")
    if "year" in df.columns:
        before = df["year"].copy()
        df["year"] = df["year"].map(_year)
        rep.add("Categories", "year", "Year written as '2nd Year', 'Year 2' ...",
                before.map(lambda v: isinstance(v, str) and not re.fullmatch(r"\d+(\.0)?", v.strip())).sum(), "Converted to a number")

    # 4. target label
    if "dropout" in df.columns:
        before = df["dropout"].copy()
        df["dropout"] = df["dropout"].map(_dropout_flag)
        non_numeric = before.map(lambda v: isinstance(v, str) and not re.fullmatch(r"[01](\.0)?", v.strip())).sum()
        rep.add("Categories", "dropout", "Label written as Yes/No/Dropped/Continuing/TRUE ...", non_numeric, "Converted to 1 (dropped out) / 0 (continuing)")
    elif require_target:
        raise ValueError("No dropout/target column was found. The model needs one (1 = dropped out, 0 = continuing).")

    # 5. numbers: text -> number, scales, impossible values
    df = _apply_numeric_rules(df.copy(), rep)

    # 6. duplicates
    key_cols = [c for c in df.columns]
    exact = df.duplicated(keep="first")
    rep.add("Duplicates", "(row)", "Exact duplicate rows", exact.sum(), "Removed")
    df = df[~exact]
    dup_ids = df["student_id"].duplicated(keep=False)
    if dup_ids.any():
        order = df.assign(_gaps=df.isna().sum(axis=1)).sort_values("_gaps", kind="stable").drop(columns="_gaps")
        merged = order.groupby("student_id", sort=False, as_index=False).first()      # best record first, gaps filled from the others
        rep.add("Duplicates", "student_id", "Several different records for the same student", len(df) - len(merged), "Merged into one record (most complete values kept)")
        df = merged

    # 7. unusable rows
    if require_target and "dropout" in df.columns:
        miss = df["dropout"].isna()
        rep.add("Validity", "dropout", "Rows with no usable dropout label", miss.sum(), "Row removed (cannot train on it)")
        df = df[~miss]
    keys = [c for c in KEY_NUMERIC if c in df.columns]
    if keys:
        unusable = df[keys].notna().mean(axis=1) < 0.5
        rep.add("Validity", "(row)", "Rows missing most key values (age, attendance, marks, income)", unusable.sum(), "Row removed")
        df = df[~unusable]

    # 8. optional columns that are mostly empty
    optional = ["lms_logins_weekly", "assignments_submitted", "days_since_last_login", "peer_interaction_score"]
    for col in optional:
        if col in df.columns and df[col].isna().mean() > OPTIONAL_DROP_ABOVE:
            rep.add("Columns", col, f"More than {OPTIONAL_DROP_ABOVE:.0%} of the values are missing", len(df), "Column dropped (filling it would invent the data)")
            df = df.drop(columns=col)

    # 9. fill gaps
    numeric_cols = [c for c in NUMERIC_RULES if c in df.columns]
    cat_cols = [c for c in ["gender", "department", "scholarship", "residence"] if c in df.columns]
    df = _impute(df, rep, numeric_cols, cat_cols)

    # 10. final types and order
    for col, rule in NUMERIC_RULES.items():
        if col in df.columns:
            df[col] = df[col].round(0).astype(int) if rule.get("integer") else df[col].round(1)
    if "dropout" in df.columns:
        df["dropout"] = df["dropout"].astype(int) if not df["dropout"].isna().any() else df["dropout"].astype("Int64")
    ordered = [c for c in FINAL_ORDER if c in df.columns] + [c for c in df.columns if c not in FINAL_ORDER]
    df = df[ordered].sort_values("student_id").reset_index(drop=True)
    rep.rows_out = len(df)
    if "dropout" in df.columns:
        rep.notes.append(f"Dropout rate in the cleaned data: {df['dropout'].mean():.1%} ({int(df['dropout'].sum())} of {len(df)} students).")
    return df, rep


# ─────────────────────────────────────────────────────────────────────────────
# WEEKLY TABLE
# ─────────────────────────────────────────────────────────────────────────────
def clean_weekly(raw: pd.DataFrame, valid_ids=None, min_weeks: int = 4, id_width: int | None = None):
    rep = CleaningReport(kind="weekly behaviour", rows_in=len(raw))
    df, _ = standardise_columns(raw.copy(), _WEEKLY_RULES, rep)
    missing_cols = [c for c in ["student_id", "week", "attendance"] if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Weekly data is missing column(s): {', '.join(missing_cols)}")

    placeholders = 0
    for col in df.columns:
        df[col], n = _blank_to_nan(df[col])
        placeholders += n
    rep.add("Formats", "(all)", "Placeholders such as 'NA', '?', '-'", placeholders, "Converted to real missing values")

    width = id_width or (_id_width(pd.Series(list(valid_ids))) if valid_ids is not None and len(valid_ids) else None)
    df["student_id"], changed = normalise_ids(df["student_id"], width)
    rep.add("IDs", "student_id", "Inconsistent ID formats", changed, "Standardised to S0012 style")
    df = df[df["student_id"].notna()]

    before = df["week"].copy()
    df["week"] = df["week"].map(lambda v: int(re.search(r"\d+", str(v)).group()) if re.search(r"\d+", str(v)) else np.nan)
    rep.add("Formats", "week", "Week written as 'Week 3' or 'W3'", before.map(lambda v: isinstance(v, str) and not v.strip().isdigit()).sum(), "Converted to the week number")
    bad_week = df["week"].isna() | (df["week"] < 1) | (df["week"] > 60)
    rep.add("Validity", "week", "Rows with an invalid week number", bad_week.sum(), "Row removed")
    df = df[~bad_week].copy()
    df["week"] = df["week"].astype(int)

    rules = {k: v for k, v in NUMERIC_RULES.items() if k in ("attendance", "lms_logins_weekly", "assignments_submitted")}
    rules = {**rules, "lms_logins_weekly": dict(lo=0, hi=60, integer=True, sentinels=[999, 9999, -1])}
    df = _apply_numeric_rules(df, rep, rules)

    if valid_ids is not None:
        known = set(valid_ids)
        orphan = ~df["student_id"].isin(known)
        rep.add("Validity", "student_id", "Weekly rows for students that are not in the student table", orphan.sum(), "Removed")
        df = df[~orphan]

    cols = [c for c in ["attendance", "lms_logins_weekly", "assignments_submitted"] if c in df.columns]
    exact = df.duplicated(keep="first")
    rep.add("Duplicates", "(row)", "Exact duplicate rows", exact.sum(), "Removed")
    df = df[~exact]
    dup = df.duplicated(["student_id", "week"], keep=False)
    if dup.any():
        merged = df.groupby(["student_id", "week"], as_index=False, sort=False).first()
        rep.add("Duplicates", "(student, week)", "Two different records for the same student and week", len(df) - len(merged), "Merged (first non-empty value kept)")
        df = merged

    counts = df.groupby("student_id")["week"].nunique()
    short = counts[counts < min_weeks].index
    rep.add("Validity", "student_id", f"Students with fewer than {min_weeks} weeks of data", len(short), "Their weekly rows removed (too short to show a trend)")
    df = df[~df["student_id"].isin(short)]

    # fill week gaps inside each student's own range, then interpolate
    pieces, gap_rows, interpolated = [], 0, 0
    for sid, g in df.sort_values(["student_id", "week"]).groupby("student_id", sort=False):
        full = g.set_index("week").reindex(range(g["week"].min(), g["week"].max() + 1))
        gap_rows += len(full) - len(g)
        na_before = int(full[cols].isna().sum().sum())
        full[cols] = full[cols].interpolate(limit_area="inside").ffill().bfill()
        interpolated += na_before - int(full[cols].isna().sum().sum())
        full["student_id"] = sid
        pieces.append(full.rename_axis("week").reset_index())
    df = pd.concat(pieces, ignore_index=True) if pieces else df
    rep.add("Missing values", "week", "Weeks with no record at all inside a student's history", gap_rows, "Rows added and values interpolated")
    rep.add("Missing values", "(values)", "Missing weekly values", max(interpolated - gap_rows * len(cols), 0), "Interpolated between the neighbouring weeks")
    rep.missing_before = {c: 0 for c in cols}
    for c in cols:
        if df[c].isna().any():
            med = df[c].median()
            rep.add("Missing values", c, "Still missing after interpolation", df[c].isna().sum(), f"Filled with the median ({med:.1f})")
            df[c] = df[c].fillna(med)

    df["week"] = df["week"].astype(int)
    for c in cols:
        df[c] = df[c].round(0).astype(int) if NUMERIC_RULES[c].get("integer") else df[c].round(1)
    df = df[["student_id", "week"] + cols].sort_values(["student_id", "week"]).reset_index(drop=True)
    rep.rows_out = len(df)
    final_counts = df.groupby("student_id")["week"].nunique()
    if len(final_counts):
        rep.notes.append(f"{len(final_counts)} students have usable weekly history ({final_counts.min()}-{final_counts.max()} weeks each).")
    return df, rep


def profile(df: pd.DataFrame) -> pd.DataFrame:
    """Numeric summary used in the report."""
    return df.select_dtypes(include="number").describe().T[["count", "mean", "std", "min", "50%", "max"]]
