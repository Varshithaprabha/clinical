"""Clinician directory for the sign-in page (mock profiles, no password).

Kept in SQLite (data/clinic.db) so doctors can be added and removed from the sign-in page.
The first run is seeded with the mock profiles below. Removing a doctor only hides them from
the list: their name stays attached to the patients they already assessed (dashboard, activity).
Replace with a real staff directory and authentication before any clinical use.
"""
from __future__ import annotations

import re
import sqlite3
from contextlib import closing
from datetime import datetime

from src.config import ROOT

DB_PATH = ROOT / "data" / "clinic.db"

SEED = [
    {"id": "DOC-1001", "name": "Dr. Ananya Rao", "specialty": "Internal Medicine"},
    {"id": "DOC-1002", "name": "Dr. Rahul Menon", "specialty": "Diabetology"},
    {"id": "DOC-1003", "name": "Dr. Priya Sharma", "specialty": "Family Medicine"},
    {"id": "DOC-1004", "name": "Dr. Arjun Nair", "specialty": "Cardiology"},
    {"id": "DOC-1005", "name": "Dr. Kavya Iyer", "specialty": "Endocrinology"},
]


def _conn():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(DB_PATH)
    c.row_factory = sqlite3.Row
    c.execute("""CREATE TABLE IF NOT EXISTS doctors (
                   id TEXT PRIMARY KEY, name TEXT NOT NULL, specialty TEXT NOT NULL DEFAULT '',
                   active INTEGER NOT NULL DEFAULT 1, created_at TEXT NOT NULL)""")
    if c.execute("SELECT COUNT(*) FROM doctors").fetchone()[0] == 0:
        now = datetime.now().isoformat(timespec="seconds")
        c.executemany("INSERT INTO doctors (id, name, specialty, created_at) VALUES (?,?,?,?)",
                      [(d["id"], d["name"], d["specialty"], now) for d in SEED])
        c.commit()
    return c


def _row(r) -> dict:
    return {"id": r["id"], "name": r["name"], "specialty": r["specialty"]}


def list_active() -> list[dict]:
    with closing(_conn()) as c:
        return [_row(r) for r in c.execute("SELECT * FROM doctors WHERE active=1 ORDER BY name")]


def get(doctor_id: str | None) -> dict | None:
    """An active doctor, or None (a removed doctor can no longer sign in or assess)."""
    with closing(_conn()) as c:
        r = c.execute("SELECT * FROM doctors WHERE id=? AND active=1", (str(doctor_id or ""),)).fetchone()
    return _row(r) if r else None


def names() -> dict:
    """id -> name for every doctor ever listed, removed ones included (for past assessments)."""
    with closing(_conn()) as c:
        return {r["id"]: r["name"] for r in c.execute("SELECT id, name FROM doctors")}


def add(name: str, specialty: str = "") -> dict:
    name, specialty = re.sub(r"\s+", " ", name or "").strip(), re.sub(r"\s+", " ", specialty or "").strip()
    if not name:
        raise ValueError("Doctor name is required")
    if len(name) > 80 or len(specialty) > 80:
        raise ValueError("Name and specialty must be under 80 characters")
    if not name.lower().startswith("dr"):
        name = "Dr. " + name
    with closing(_conn()) as c, c:
        if c.execute("SELECT 1 FROM doctors WHERE active=1 AND lower(name)=lower(?)", (name,)).fetchone():
            raise ValueError(f"{name} is already in the list")
        nums = [int(m.group(1)) for (i,) in c.execute("SELECT id FROM doctors") if (m := re.fullmatch(r"DOC-(\d+)", i))]
        new_id = f"DOC-{max(nums, default=1000) + 1}"
        c.execute("INSERT INTO doctors (id, name, specialty, created_at) VALUES (?,?,?,?)",
                  (new_id, name, specialty, datetime.now().isoformat(timespec="seconds")))
    return {"id": new_id, "name": name, "specialty": specialty}


def remove(doctor_id: str) -> bool:
    with closing(_conn()) as c, c:
        return c.execute("UPDATE doctors SET active=0 WHERE id=? AND active=1", (doctor_id,)).rowcount == 1
