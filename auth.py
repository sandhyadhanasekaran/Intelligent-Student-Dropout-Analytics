"""
auth.py - simple, safe-by-default accounts for the two portals (teacher and student).

  * Passwords / PINs are never stored: only a salted PBKDF2-SHA256 hash.
  * 5 wrong attempts lock that account for 5 minutes.
  * Teacher: username + password.   Student: Student ID + PIN (created by the teacher).

This is solid for a college project / pilot. For a large production deployment put the app behind your
college's single sign-on instead.
"""

import hashlib
import hmac
import os
import secrets
import sqlite3
import time
from datetime import datetime

import pandas as pd

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "auth.db")
ITERATIONS = {"teacher": 150_000, "student": 15_000}   # PINs are protected by the lockout; passwords by hashing cost
MAX_FAILS = 5
LOCK_SECONDS = 300
DEFAULT_TEACHER = ("teacher", "teacher123")

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    username TEXT PRIMARY KEY, role TEXT NOT NULL, display_name TEXT, student_id TEXT,
    salt BLOB NOT NULL, pw_hash BLOB NOT NULL, iters INTEGER DEFAULT 150000, is_default INTEGER DEFAULT 0,
    failed INTEGER DEFAULT 0, locked_until REAL DEFAULT 0, created_at TEXT
)
"""


def _conn():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    c = sqlite3.connect(DB_PATH)
    c.execute(SCHEMA)
    return c


def _hash(secret: str, salt: bytes, iters: int) -> bytes:
    return hashlib.pbkdf2_hmac("sha256", secret.encode("utf-8"), salt, iters)


def _key(username: str, role: str) -> str:
    u = str(username).strip()
    return u.upper() if role == "student" else u.lower()


def _insert(c, username, role, display_name, student_id, secret, is_default=0):
    salt, iters = secrets.token_bytes(16), ITERATIONS[role]
    c.execute("INSERT OR REPLACE INTO users (username, role, display_name, student_id, salt, pw_hash, iters, is_default, failed, locked_until, created_at) "
              "VALUES (?,?,?,?,?,?,?,?,0,0,?)",
              (_key(username, role), role, display_name, student_id, salt, _hash(secret, salt, iters), iters, int(is_default),
               datetime.now().strftime("%Y-%m-%d %H:%M")))


def ensure_default_teacher() -> bool:
    """Create the first teacher account (teacher / teacher123) if no teacher exists. Returns True if created."""
    with _conn() as c:
        if c.execute("SELECT COUNT(*) FROM users WHERE role='teacher'").fetchone()[0] == 0:
            _insert(c, DEFAULT_TEACHER[0], "teacher", "Teacher", None, DEFAULT_TEACHER[1], is_default=1)
            return True
    return False


def default_password_in_use() -> bool:
    with _conn() as c:
        return c.execute("SELECT COUNT(*) FROM users WHERE role='teacher' AND is_default=1").fetchone()[0] > 0


def authenticate(username: str, secret: str):
    """Returns (user_dict_or_None, message). The message never reveals whether the ID exists."""
    username, secret = str(username or "").strip(), str(secret or "")
    generic = "Wrong ID or password. Please check and try again."
    if not username or not secret:
        return None, "Please enter your ID and password."
    with _conn() as c:
        row = c.execute("SELECT username, role, display_name, student_id, salt, pw_hash, iters, is_default, failed, locked_until FROM users "
                        "WHERE username IN (?, ?)", (username.upper(), username.lower())).fetchone()
        if row is None:
            _hash(secret, b"0" * 16, ITERATIONS["student"])   # similar time cost as a real check
            return None, generic
        uname, role, display, sid, salt, pw_hash, iters, is_default, failed, locked_until = row
        if locked_until and time.time() < locked_until:
            mins = int((locked_until - time.time()) // 60) + 1
            return None, f"Too many wrong attempts. Please try again in about {mins} minute(s)."
        if hmac.compare_digest(_hash(secret, salt, iters), pw_hash):
            c.execute("UPDATE users SET failed=0, locked_until=0 WHERE username=?", (uname,))
            return {"username": uname, "role": role, "display_name": display or uname, "student_id": sid,
                    "is_default": bool(is_default)}, "ok"
        failed += 1
        if failed >= MAX_FAILS:
            c.execute("UPDATE users SET failed=0, locked_until=? WHERE username=?", (time.time() + LOCK_SECONDS, uname))
        else:
            c.execute("UPDATE users SET failed=? WHERE username=?", (failed, uname))
        return None, generic


def change_password(username: str, new_password: str):
    """Teacher password change. Returns (ok, message)."""
    new_password = str(new_password)
    if len(new_password) < 8:
        return False, "Use at least 8 characters."
    if new_password == DEFAULT_TEACHER[1]:
        return False, "Please choose a password different from the default."
    with _conn() as c:
        row = c.execute("SELECT role, display_name, student_id FROM users WHERE username=?", (_key(username, "teacher"),)).fetchone()
        if row is None or row[0] != "teacher":
            return False, "Account not found."
        _insert(c, username, "teacher", row[1], row[2], new_password, is_default=0)
    return True, "Password changed."


def _new_pin() -> str:
    return f"{secrets.randbelow(900000) + 100000}"


def create_student_accounts(students: pd.DataFrame, overwrite: bool = False) -> pd.DataFrame:
    """Create one account per student (username = student ID). Returns the NEW credentials (shown once)."""
    out = []
    with _conn() as c:
        existing = {r[0] for r in c.execute("SELECT username FROM users WHERE role='student'")}
        for sid, name in zip(students["student_id"].astype(str), students["name"].astype(str)):
            key = _key(sid, "student")
            if key in existing and not overwrite:
                continue
            pin = _new_pin()
            _insert(c, sid, "student", name, key, pin)
            out.append({"student_id": key, "name": name, "pin": pin})
    return pd.DataFrame(out, columns=["student_id", "name", "pin"])


def reset_student_pin(student_id: str):
    """Returns the new PIN, or None if the student has no account."""
    key = _key(student_id, "student")
    with _conn() as c:
        row = c.execute("SELECT display_name FROM users WHERE username=? AND role='student'", (key,)).fetchone()
        if row is None:
            return None
        pin = _new_pin()
        _insert(c, key, "student", row[0], key, pin)
        return pin


def student_account_count() -> int:
    with _conn() as c:
        return c.execute("SELECT COUNT(*) FROM users WHERE role='student'").fetchone()[0]


def has_student_account(student_id: str) -> bool:
    with _conn() as c:
        return c.execute("SELECT 1 FROM users WHERE username=? AND role='student'", (_key(student_id, "student"),)).fetchone() is not None
