# SHAP vs LIME on the hybrid XGBoost diabetes model

60 patients from the model's background sample. Each patient: both explanations computed and tested against the model by neutralising factors (set to the typical value) and measuring how the score moves. Method in `src/explain.py`; regenerate with `python -m src.explain`.

| Metric | SHAP | LIME |
|---|---|---|
| Direction agreement (top-5 factors) | 73.7% | 45.3% |
| Deletion impact (log-odds the call weakens, top-1..3 supporting factors removed) | 2.4777 | 0.9291 |
| Combined fidelity | 0.842 | 0.403 |
| Same top-5 factors when re-run with another seed | 100% (exact, deterministic) | 77% |
| Chosen for the patient | 60 of 60 | 0 of 60 |

Overall the app shows **SHAP** for most patients; it still re-checks every patient and switches to the other method when that one explains the model better for that patient.

_Run time 12 s._