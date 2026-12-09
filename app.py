"""Clinician Workspace - Flask server.

Run:  python app.py   ->  http://127.0.0.1:5000
"""
import traceback

from flask import Flask, Response, jsonify, render_template, request

from src import activity, doctors, llm, store
from src.config import LLM_MODEL
from src.inference import assess, models
from src.report_pdf import build_pdf

app = Flask(__name__)
app.config["TEMPLATES_AUTO_RELOAD"] = True  # edits to templates/ show without a restart


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/health")
def health():
    return jsonify({"models_loaded": bool(models()), "llm_available": llm.available(), "llm_model": LLM_MODEL})


@app.get("/api/doctors")
def api_doctors():
    return jsonify(doctors.list_active())


@app.post("/api/doctors")
def api_doctor_add():
    body = request.get_json(force=True) or {}
    try:
        return jsonify(doctors.add(body.get("name", ""), body.get("specialty", ""))), 201
    except ValueError as e:
        return jsonify({"error": str(e)}), 400


@app.delete("/api/doctors/<doctor_id>")
def api_doctor_remove(doctor_id):
    if not doctors.remove(doctor_id):
        return jsonify({"error": "Doctor not found"}), 404
    return jsonify({"removed": doctor_id})


@app.post("/api/assess")
def api_assess():
    """Assess a patient. The same patient with the same clinical inputs always gets the same, saved result:
    the models only run again when a clinical input (or a clinician override) changes."""
    body = request.get_json(force=True) or {}
    form = body.get("form", {})
    overrides, use_llm = body.get("overrides"), body.get("use_llm", True)
    pid = str(form.get("patient_id") or "").strip()
    doc = doctors.get(body.get("doctor_id"))
    h = store.fingerprint(form, overrides, use_llm)
    hit = store.find(pid, h, form, doc and doc["id"])
    if hit:
        result = hit["result"]
        result["saved"] = {"input_hash": h, "reused": True, "assessed_at": hit["assessed_at"]}
        if hit["rx"]:
            result["prescription_edited"] = hit["rx"]  # the doctor's own edits, restored as they left them
    else:
        try:
            with llm.patient_scope(pid):  # LLM answers are reused for this patient only
                result = assess(form, overrides=overrides, use_llm=use_llm)
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            return jsonify({"error": f"{type(e).__name__}: {e}"}), 500
        ts = store.save(pid, h, form, overrides, result, doc and doc["id"])
        result["saved"] = {"input_hash": h, "reused": False, "assessed_at": ts}
    if doc:  # a completed assessment = one patient seen by this doctor today
        activity.record(doc["id"], pid, "patient_seen")
    return jsonify(result)


@app.post("/api/rx")
def api_rx_save():
    """Save the prescription as the doctor edited it, against the assessment it belongs to."""
    body = request.get_json(force=True) or {}
    pid, h, rx = str(body.get("patient_id") or "").strip(), body.get("input_hash"), body.get("rx")
    if not (pid and h and isinstance(rx, dict)):
        return jsonify({"error": "patient_id, input_hash and rx are required"}), 400
    if not store.save_rx(pid, h, rx):
        return jsonify({"error": "No saved assessment for this patient and these details"}), 404
    return jsonify({"saved": True})


@app.get("/dashboard")
def dashboard():
    return render_template("dashboard.html")


@app.get("/api/dashboard/version")
def api_dashboard_version():
    return jsonify({"version": store.version()})


@app.get("/api/dashboard")
def api_dashboard():
    """Current assessment of every patient (no names), filtered and aggregated in the browser."""
    names = doctors.names()
    rows = store.latest_per_patient()
    for r in rows:
        r["doctor"] = names.get(r.pop("doctor_id") or "", "Not recorded")
    return jsonify({"version": store.version(), "rows": rows})


@app.get("/api/regions")
def api_regions():
    return jsonify(store.regions())


@app.post("/api/activity")
def api_activity_record():
    """Log a prescription issued (approved by the selected doctor)."""
    body = request.get_json(force=True) or {}
    doc = doctors.get(body.get("doctor_id"))
    if not doc:
        return jsonify({"error": "Unknown doctor"}), 400
    if body.get("event") != "prescription_issued":
        return jsonify({"error": "Unsupported event"}), 400
    new = activity.record(doc["id"], str(body.get("patient_id") or "").strip(), "prescription_issued")
    return jsonify({"recorded": new, "summary": activity.summary(doc["id"])})


@app.get("/api/activity/<doctor_id>")
def api_activity(doctor_id):
    if not doctors.get(doctor_id):
        return jsonify({"error": "Unknown doctor"}), 404
    return jsonify(activity.summary(doctor_id))


@app.post("/api/report.pdf")
def api_report_pdf():
    """Render the assessment (as currently shown in the GUI) to a downloadable PDF."""
    body = request.get_json(force=True) or {}
    try:
        pdf = build_pdf(body.get("patient", {}), body.get("result", {}), body.get("rx"), body.get("prescriber"))
        doc = doctors.get((body.get("prescriber") or {}).get("doctor_id"))
        if doc and (body.get("prescriber") or {}).get("approved"):
            activity.record(doc["id"], str((body.get("patient") or {}).get("patient_id") or "").strip(), "prescription_issued")
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        return jsonify({"error": f"{type(e).__name__}: {e}"}), 500
    pid = "".join(c for c in str((body.get("patient") or {}).get("patient_id") or "assessment") if c.isalnum() or c in "-_")
    return Response(pdf, mimetype="application/pdf",
                    headers={"Content-Disposition": f'attachment; filename="{pid or "assessment"}_report.pdf"'})


if __name__ == "__main__":
    models()  # load once at start-up
    app.run(host="127.0.0.1", port=5000, debug=False)
