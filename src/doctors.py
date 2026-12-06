"""Mock clinician directory used by the doctor-selection page (no real login).

Replace with a real staff directory / authentication before any clinical use.
"""

DOCTORS = [
    {"id": "DOC-1001", "name": "Dr. Ananya Rao", "specialty": "Internal Medicine"},
    {"id": "DOC-1002", "name": "Dr. Rahul Menon", "specialty": "Diabetology"},
    {"id": "DOC-1003", "name": "Dr. Priya Sharma", "specialty": "Family Medicine"},
    {"id": "DOC-1004", "name": "Dr. Arjun Nair", "specialty": "Cardiology"},
    {"id": "DOC-1005", "name": "Dr. Kavya Iyer", "specialty": "Endocrinology"},
]

_BY_ID = {d["id"]: d for d in DOCTORS}


def get(doctor_id: str | None) -> dict | None:
    return _BY_ID.get(str(doctor_id or ""))
