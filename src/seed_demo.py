"""Fill the dashboard with clearly-marked DEMO patients, so it can be previewed before real use.

    python -m src.seed_demo            # add 80 demo patients (IDs DEMO-0001 ...) spread over the last 90 days
    python -m src.seed_demo --n 150
    python -m src.seed_demo --clear    # remove every demo record (real patients are never touched)

The patients are synthetic, but every result comes from the real models (rule-based NLP, no LLM call),
so the risk levels on the dashboard are genuine model outputs for those inputs.
They are flagged demo=1; the dashboard labels them and can hide them.
"""
from __future__ import annotations

import argparse
import random
from datetime import datetime, timedelta

from src import doctors, store
from src.inference import assess

REGIONS = [  # (state, district, areas, weight)
    ("Karnataka", "Bengaluru Urban", ["Jayanagar", "Whitefield", "Yelahanka", "Banashankari"], 9),
    ("Karnataka", "Mysuru", ["Vijayanagar", "Kuvempunagar"], 4),
    ("Karnataka", "Tumakuru", ["Tiptur", "Gubbi"], 3),
    ("Andhra Pradesh", "Guntur", ["Tenali", "Narasaraopet"], 4),
    ("Andhra Pradesh", "Visakhapatnam", ["Gajuwaka", "MVP Colony"], 4),
    ("Telangana", "Hyderabad", ["Ameerpet", "Secunderabad", "Kukatpally"], 6),
    ("Telangana", "Warangal", ["Hanamkonda"], 2),
    ("Tamil Nadu", "Chennai", ["Adyar", "T Nagar", "Tambaram"], 5),
    ("Tamil Nadu", "Coimbatore", ["RS Puram", "Peelamedu"], 3),
    ("Kerala", "Ernakulam", ["Kakkanad", "Aluva"], 3),
]
SYMPTOMS = ["increased thirst", "frequent urination", "tiredness", "blurred vision", "tingling in feet",
            "headache", "weight loss", "slow healing wound"]


def patient(rng: random.Random, i: int) -> dict:
    st, dist, areas, _ = rng.choices(REGIONS, weights=[r[3] for r in REGIONS])[0]
    age = rng.randint(24, 80)
    sex = rng.choice(["male", "female"])
    risk = rng.random() + (age - 24) / 120  # older patients drift to higher readings
    h = rng.gauss(168 if sex == "male" else 155, 7)
    bmi = rng.gauss(22.5 + 5 * risk, 3)
    sbp = int(rng.gauss(112 + 28 * risk, 12))
    dbp = int(min(sbp - 25, rng.gauss(72 + 14 * risk, 8)))
    grbs = int(max(75, rng.gauss(105 + 75 * risk, 30)))
    syms = rng.sample(SYMPTOMS, k=min(len(SYMPTOMS), int(risk * 2.2 * rng.random() * 2)))
    fam = rng.random() < 0.25 + 0.3 * risk
    form = {
        "patient_id": f"DEMO-{i:04d}", "patient_name": "", "state": st, "district": dist, "area": rng.choice(areas),
        "sex": sex, "age": str(age), "weight": f"{bmi * (h / 100) ** 2:.0f}", "height": f"{h:.0f}",
        "bp": f"{sbp}/{dbp}", "grbs": str(grbs),
        "complaints": ", ".join(syms) if syms else "no complaints, routine check-up",
        "existing_illness": rng.choice(["nil", "no known illness", "known hypertension on treatment", "known diabetes on metformin", "nil"])
        if rng.random() < 0.85 else "known hypertension",
        "medications": "", "family_history": "mother has diabetes" if fam else "nil significant",
    }
    if "metformin" in form["existing_illness"]:
        form["medications"] = "metformin 500 mg BD"
    elif "hypertension on treatment" in form["existing_illness"]:
        form["medications"] = "amlodipine 5 mg OD"
    return form


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=80)
    ap.add_argument("--clear", action="store_true", help="remove all demo records and exit")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    if a.clear:
        print(f"Removed {store.clear_demo()} demo record(s).")
        return
    rng = random.Random(a.seed)
    now = datetime.now()
    docs = [d["id"] for d in doctors.list_active()]
    for i in range(1, a.n + 1):
        form = patient(rng, i)
        when = now - timedelta(days=rng.triangular(0, 90, 0), hours=rng.uniform(0, 8))  # more recent visits are more common
        result = assess(form, use_llm=False)
        store.save(form["patient_id"], store.fingerprint(form, None, False), form, None, result,
                   rng.choice(docs), demo=True, when=when)
        print(f"{form['patient_id']}  {form['district']:<16} DM {result['diabetes']['level']:<12} HTN {result['hypertension']['level']}",
              flush=True)
    print(f"Added {a.n} demo patients. Remove them any time with: python -m src.seed_demo --clear")


if __name__ == "__main__":
    main()
