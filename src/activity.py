"""Per-doctor activity log: patients seen and prescriptions issued, summarised by day, week and month.

Stored in SQLite (data/activity.db). A patient counts once per doctor per day for each event,
so re-running an assessment or re-printing a prescription does not inflate the numbers.
"""
import sqlite3
from contextlib import closing
from datetime import date, datetime, timedelta

from src.config import ROOT

DB_PATH = ROOT / "data" / "activity.db"
EVENTS = ("patient_seen", "prescription_issued")


def _conn():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(DB_PATH)
    c.execute("""CREATE TABLE IF NOT EXISTS activity (
                   doctor_id TEXT NOT NULL, patient_id TEXT NOT NULL, event TEXT NOT NULL,
                   day TEXT NOT NULL, created_at TEXT NOT NULL,
                   UNIQUE (doctor_id, patient_id, event, day))""")
    return c


def record(doctor_id: str, patient_id: str, event: str, when: datetime | None = None) -> bool:
    """Log an event; returns False if it was already logged for this patient today."""
    if event not in EVENTS:
        raise ValueError(f"unknown event {event!r}")
    when = when or datetime.now()
    with closing(_conn()) as c, c:
        cur = c.execute("INSERT OR IGNORE INTO activity VALUES (?,?,?,?,?)",
                        (doctor_id, patient_id or "unknown", event, when.date().isoformat(), when.isoformat(timespec="seconds")))
        return cur.rowcount == 1


def _counts(rows, key):
    out = {}
    for day, event in rows:
        k = key(date.fromisoformat(day))
        b = out.setdefault(k, {"patients": 0, "prescriptions": 0})
        b["patients" if event == "patient_seen" else "prescriptions"] += 1
    return out


def summary(doctor_id: str, today: date | None = None) -> dict:
    today = today or date.today()
    start = (today.replace(day=1) - timedelta(days=150)).replace(day=1)  # covers the last 6 calendar months
    with closing(_conn()) as c:
        rows = c.execute("SELECT day, event FROM activity WHERE doctor_id=? AND day>=?",
                         (doctor_id, start.isoformat())).fetchall()

    daily = _counts(rows, lambda d: d)
    weekly = _counts(rows, lambda d: d - timedelta(days=d.weekday()))  # week starts Monday
    monthly = _counts(rows, lambda d: (d.year, d.month))
    zero = {"patients": 0, "prescriptions": 0}

    days = [today - timedelta(days=i) for i in range(14)]
    monday = today - timedelta(days=today.weekday())
    weeks = [monday - timedelta(weeks=i) for i in range(8)]
    months, y, m = [], today.year, today.month
    for _ in range(6):
        months.append((y, m))
        y, m = (y, m - 1) if m > 1 else (y - 1, 12)

    return {
        "doctor_id": doctor_id,
        "today": {**daily.get(today, zero)},
        "this_week": {**weekly.get(monday, zero)},
        "this_month": {**monthly.get((today.year, today.month), zero)},
        "day": [{"label": d.strftime("%a %d %b"), "start": d.isoformat(), **daily.get(d, zero)} for d in days],
        "week": [{"label": f"{w.strftime('%d %b')} – {(w + timedelta(days=6)).strftime('%d %b')}",
                  "start": w.isoformat(), **weekly.get(w, zero)} for w in weeks],
        "month": [{"label": date(y, m, 1).strftime("%B %Y"), "start": date(y, m, 1).isoformat(),
                   **monthly.get((y, m), zero)} for y, m in months],
    }
