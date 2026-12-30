"""
portal.py - what connects the two dashboards:

  * publish()/load_published(): the teacher publishes a dataset; students see THEIR OWN row of it
  * help requests: a student asks for help, the teacher replies, the student sees the reply
"""

import json
import os
import sqlite3
from datetime import datetime

import pandas as pd

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
PUB_DIR = os.path.join(BASE, "published")
DB_PATH = os.path.join(BASE, "portal.db")

CATEGORIES = ["Attendance or timetable", "A subject I find hard", "Money or fees", "Health or wellbeing", "Something else"]
STATUSES = ["New", "Seen", "Resolved"]

SCHEMA = """
CREATE TABLE IF NOT EXISTS help_requests (
    id INTEGER PRIMARY KEY AUTOINCREMENT, student_id TEXT, student_name TEXT, category TEXT, message TEXT,
    created_at TEXT, status TEXT DEFAULT 'New', teacher_reply TEXT, replied_at TEXT
)
"""


def _conn():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    c = sqlite3.connect(DB_PATH)
    c.execute(SCHEMA)
    return c


# ── publishing ───────────────────────────────────────────────────────────────
def publish(students: pd.DataFrame, weekly: pd.DataFrame, source: str = "") -> dict:
    os.makedirs(PUB_DIR, exist_ok=True)
    students.to_csv(os.path.join(PUB_DIR, "students.csv"), index=False)
    weekly.to_csv(os.path.join(PUB_DIR, "weekly.csv"), index=False)
    info = {"published_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "students": int(len(students)),
            "weekly_rows": int(len(weekly)), "source": source}
    with open(os.path.join(PUB_DIR, "info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f)
    return info


def published_info():
    path = os.path.join(PUB_DIR, "info.json")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_published():
    """(students, weekly) as published, or None."""
    if published_info() is None:
        return None
    return (pd.read_csv(os.path.join(PUB_DIR, "students.csv")), pd.read_csv(os.path.join(PUB_DIR, "weekly.csv")))


# ── help requests ────────────────────────────────────────────────────────────
def create_request(student_id, student_name, category, message) -> int:
    message = str(message).strip()
    if not message:
        raise ValueError("Please write a short message.")
    with _conn() as c:
        cur = c.execute("INSERT INTO help_requests (student_id, student_name, category, message, created_at, status) VALUES (?,?,?,?,?, 'New')",
                        (str(student_id), str(student_name), category, message[:1000], datetime.now().strftime("%Y-%m-%d %H:%M")))
        return int(cur.lastrowid)


def list_requests(student_id=None, status=None) -> pd.DataFrame:
    q, args, clauses = "SELECT * FROM help_requests", [], []
    if student_id is not None:
        clauses.append("student_id = ?"); args.append(str(student_id))
    if status is not None:
        clauses.append("status = ?"); args.append(status)
    if clauses:
        q += " WHERE " + " AND ".join(clauses)
    with _conn() as c:
        return pd.read_sql_query(q + " ORDER BY id DESC", c, params=args)


def update_request(request_id, status, reply=None):
    if status not in STATUSES:
        raise ValueError("Unknown status")
    with _conn() as c:
        if reply is not None and str(reply).strip():
            c.execute("UPDATE help_requests SET status=?, teacher_reply=?, replied_at=? WHERE id=?",
                      (status, str(reply).strip()[:1000], datetime.now().strftime("%Y-%m-%d %H:%M"), int(request_id)))
        else:
            c.execute("UPDATE help_requests SET status=? WHERE id=?", (status, int(request_id)))


def request_counts() -> dict:
    df = list_requests()
    return {s: int((df["status"] == s).sum()) for s in STATUSES} if len(df) else {s: 0 for s in STATUSES}
