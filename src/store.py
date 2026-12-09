"""Saved assessments: one row per (patient, clinical inputs), in SQLite (data/clinic.db).

Why: the assessment uses an LLM to read the free-text notes, and its reading can differ slightly
between calls. Re-submitting the same patient with the same inputs must show the same result,
so the first result is saved and returned again until a clinical input actually changes.

The same table feeds the hospital dashboard (region, age, sex, risk levels per patient).
"""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from contextlib import closing
from datetime import datetime

from src.config import ROOT

DB_PATH = ROOT / "data" / "clinic.db"

# Fields that do NOT change the assessment: editing them updates the saved row but never re-runs the models.
# Advice and follow-up are the doctor's plan, often written after reading the results, so typing them
# must not produce a new assessment (the prescription's own advice / follow-up are edited on the Rx tab).
NON_CLINICAL = {"patient_id", "patient_name", "state", "district", "area", "advice", "follow_up"}
REGION_FIELDS = ("state", "district", "area")


def _conn():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(DB_PATH)
    c.row_factory = sqlite3.Row
    c.execute("""CREATE TABLE IF NOT EXISTS assessments (
                   id INTEGER PRIMARY KEY AUTOINCREMENT,
                   patient_id TEXT NOT NULL, input_hash TEXT NOT NULL,
                   doctor_id TEXT, state TEXT, district TEXT, area TEXT,
                   age REAL, sex TEXT, bmi REAL,
                   dm_level TEXT, dm_score REAL, htn_level TEXT, htn_score REAL, bp_category TEXT,
                   demo INTEGER NOT NULL DEFAULT 0,
                   form_json TEXT NOT NULL, overrides_json TEXT, result_json TEXT NOT NULL,
                   created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
                   UNIQUE (patient_id, input_hash))""")
    c.execute("CREATE INDEX IF NOT EXISTS ix_assess_patient ON assessments (patient_id, updated_at)")
    c.execute("CREATE INDEX IF NOT EXISTS ix_assess_hash ON assessments (input_hash, created_at)")
    if "rx_json" not in {r[1] for r in c.execute("PRAGMA table_info(assessments)")}:
        c.execute("ALTER TABLE assessments ADD COLUMN rx_json TEXT")  # the prescription as the doctor edited it
    # LLM answers per patient, keyed by patient + exact request: for the same patient the same question always
    # gets the same answer (a new patient never sees another patient's answers)
    c.execute("""CREATE TABLE IF NOT EXISTS llm_cache (
                   key TEXT PRIMARY KEY, response TEXT NOT NULL, created_at TEXT NOT NULL)""")
    return c


def _norm(v) -> str:
    s = re.sub(r"\s+", " ", str(v if v is not None else "")).strip()
    if re.fullmatch(r"-?\d+(\.\d+)?", s):  # "82", "82.0" and "82.00" are the same measurement
        s = format(float(s), "g")
    return s


def region_name(v) -> str:
    """'  bengaluru   urban ' -> 'Bengaluru Urban' so the same place groups together on the dashboard."""
    s = _norm(v)
    return " ".join(w if w.isupper() and len(w) <= 3 else w.capitalize() for w in s.split(" ")) if s else ""


def fingerprint(form: dict, overrides: dict | None, use_llm: bool) -> str:
    clinical = {k: _norm(v) for k, v in sorted(form.items()) if k not in NON_CLINICAL and _norm(v)}
    blob = json.dumps({"form": clinical, "overrides": overrides or None, "llm": bool(use_llm)}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:24]


def _now() -> str:
    return datetime.now().isoformat(timespec="microseconds")


def _region(form: dict) -> dict:
    return {k: region_name(form.get(k)) or None for k in REGION_FIELDS}


def find(patient_id: str, input_hash: str, form: dict, doctor_id: str | None) -> dict | None:
    """Saved result for these exact inputs, or None. A hit refreshes region / doctor / timestamp.

    Only ever for the same patient: a new patient always gets a fresh assessment."""
    if not patient_id:
        return None
    with closing(_conn()) as c, c:
        row = c.execute("SELECT id, result_json, created_at, rx_json FROM assessments WHERE patient_id=? AND input_hash=?",
                        (patient_id, input_hash)).fetchone()
        if row:
            r = _region(form)
            c.execute("UPDATE assessments SET state=?, district=?, area=?, doctor_id=COALESCE(?, doctor_id), "
                      "form_json=?, updated_at=? WHERE id=?",
                      (r["state"], r["district"], r["area"], doctor_id, json.dumps(form), _now(), row["id"]))
            return {"result": json.loads(row["result_json"]), "assessed_at": row["created_at"],
                    "rx": json.loads(row["rx_json"]) if row["rx_json"] else None}
    return None


def save_rx(patient_id: str, input_hash: str, rx: dict) -> bool:
    """Keep the doctor's edited prescription with the assessment it belongs to."""
    with closing(_conn()) as c, c:
        return c.execute("UPDATE assessments SET rx_json=?, updated_at=? WHERE patient_id=? AND input_hash=?",
                         (json.dumps(rx), _now(), patient_id, input_hash)).rowcount == 1


def llm_get(key: str) -> str | None:
    with closing(_conn()) as c:
        row = c.execute("SELECT response FROM llm_cache WHERE key=?", (key,)).fetchone()
    return row["response"] if row else None


def llm_put(key: str, response: str) -> None:
    with closing(_conn()) as c, c:
        c.execute("INSERT OR IGNORE INTO llm_cache VALUES (?,?,?)", (key, response, _now()))


def save(patient_id: str, input_hash: str, form: dict, overrides: dict | None, result: dict,
         doctor_id: str | None, demo: bool = False, when: datetime | None = None) -> str:
    ts = (when.isoformat(timespec="microseconds") if when else _now())
    r = _region(form)
    d, h = result.get("diabetes", {}), result.get("hypertension", {})
    age = (result.get("validation", {}).get("values") or {}).get("age")
    sex = result.get("validation", {}).get("sex")
    with closing(_conn()) as c, c:
        c.execute("""INSERT INTO assessments (patient_id, input_hash, doctor_id, state, district, area, age, sex, bmi,
                       dm_level, dm_score, htn_level, htn_score, bp_category, demo, form_json, overrides_json, result_json,
                       created_at, updated_at)
                     VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                     ON CONFLICT (patient_id, input_hash) DO UPDATE SET result_json=excluded.result_json,
                       updated_at=excluded.updated_at""",
                  (patient_id or "unknown", input_hash, doctor_id, r["state"], r["district"], r["area"], age, sex,
                   (result.get("bmi") or {}).get("value"), d.get("level"), d.get("hybrid_score"), h.get("level"),
                   h.get("model_score"), h.get("bp_category"), int(demo), json.dumps(form),
                   json.dumps(overrides) if overrides else None, json.dumps(result), ts, ts))
    return ts


def version() -> str:
    """Changes whenever any assessment is added or touched - the dashboard polls this."""
    with closing(_conn()) as c:
        n, last = c.execute("SELECT COUNT(*), MAX(updated_at) FROM assessments").fetchone()
    return f"{n}:{last or ''}"


def latest_per_patient() -> list[dict]:
    """The current assessment of every patient (the most recently saved or re-confirmed one)."""
    with closing(_conn()) as c:
        rows = c.execute("""
            SELECT a.patient_id, a.doctor_id, a.state, a.district, a.area, a.age, a.sex, a.bmi,
                   a.dm_level, a.dm_score, a.htn_level, a.htn_score, a.bp_category, a.demo,
                   a.created_at, a.updated_at
            FROM assessments a
            JOIN (SELECT patient_id, MAX(updated_at) AS u FROM assessments GROUP BY patient_id) m
              ON m.patient_id = a.patient_id AND m.u = a.updated_at
            ORDER BY a.updated_at DESC""").fetchall()
    return [dict(r) for r in rows]


def regions() -> dict:
    """Previously used states and districts, for the form's suggestion lists."""
    with closing(_conn()) as c:
        rows = c.execute("SELECT DISTINCT state, district FROM assessments WHERE district IS NOT NULL").fetchall()
    out: dict[str, list] = {}
    for r in rows:
        out.setdefault(r["state"] or "", []).append(r["district"])
    return {k: sorted(set(v)) for k, v in out.items()}


def clear_demo() -> int:
    with closing(_conn()) as c, c:
        return c.execute("DELETE FROM assessments WHERE demo=1").rowcount
