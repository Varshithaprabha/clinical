"""Explainable AI for the hybrid XGBoost diabetes score: SHAP and LIME, compared on this patient.

Both methods are computed, then checked against the model itself with a perturbation test,
and the one whose explanation the model actually agrees with is shown ("selected").

SHAP : exact TreeSHAP values from XGBoost itself (booster.predict(pred_contribs=True)), in log-odds.
       No `shap` package needed (its numba dependency is blocked on some Windows machines).
LIME : local linear surrogate fitted on 2000 perturbed samples (lime.lime_tabular), in probability.

How "better" is decided (per patient, same test for both methods):
  * Direction agreement - for each of the method's top-5 factors, neutralise that factor alone
    (set it to the typical background value) and see whether the model's score moves the way the
    explanation said it would (a factor said to RAISE risk should lower the score when removed).
  * Deletion impact - take the factors the method says SUPPORT the model's call (towards or away from
    diabetes), neutralise the strongest 1, 2 and 3 of them together and measure how much the call
    actually weakens. An explanation that found the factors the model really relies on weakens it more.
  Score changes are measured in log-odds (the model's raw scale), which does not flatten near 0 or 1.
  fidelity = 0.6 x direction agreement + 0.4 x deletion impact (scaled to the better of the two).
  Ties go to SHAP (exact and deterministic). See reports/xai_comparison.md for the comparison
  across many patients (python -m src.explain).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TEXT_GROUP = "biobert_text"
TOP_N = 8


def _groups(cols):
    """Each structured column is its own factor; the 16 BioBERT components form one 'clinical text' factor."""
    g = {}
    for i, c in enumerate(cols):
        g.setdefault(TEXT_GROUP if c.startswith("biobert_pc") else c, []).append(i)
    return g


def _fmt(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "missing"
    v = float(v)
    return int(v) if v.is_integer() else round(v, 1)


def shap_values(model, row: pd.DataFrame) -> tuple[dict, float]:
    import xgboost as xgb
    contrib = model.get_booster().predict(xgb.DMatrix(row, missing=np.nan), pred_contribs=True)[0]
    cols = list(row.columns)
    per_group = {k: float(sum(contrib[i] for i in idx)) for k, idx in _groups(cols).items()}
    return per_group, float(contrib[-1])  # contributions (log-odds) and the base value


def lime_values(model, row: pd.DataFrame, background: pd.DataFrame, friendly: dict, seed: int = 0):
    from lime.lime_tabular import LimeTabularExplainer
    cols = list(background.columns)
    med = background.median(numeric_only=True)
    explainer = LimeTabularExplainer(background.fillna(med).values, feature_names=[friendly.get(c, c) for c in cols],
                                     class_names=["No diabetes", "Diabetes"], mode="classification",
                                     discretize_continuous=True, random_state=seed)
    inst = row.fillna(med).values[0]  # LIME needs a complete point to perturb around; the prediction itself used NaN natively
    fn = lambda a: model.predict_proba(pd.DataFrame(a, columns=cols))  # noqa: E731
    exp = explainer.explain_instance(inst, fn, labels=(1,), num_features=len(cols), num_samples=2000)
    by_idx = dict(exp.as_map()[1])
    rules = dict((r, w) for r, w in exp.as_list(label=1))
    per_group, rule_text = {}, {}
    for k, idx in _groups(cols).items():
        per_group[k] = float(sum(by_idx.get(i, 0.0) for i in idx))
        if k != TEXT_GROUP:  # the human-readable rule LIME used for this column, e.g. "GRBS (blood glucose) > 144.85"
            name = friendly.get(k, k)
            rule_text[k] = next((r for r in rules if name in r), name)
    meta = {"local_prediction": round(float(np.ravel(exp.local_pred)[0]), 4), "fit_r2": round(float(exp.score), 3)}
    return per_group, rule_text, meta


def _neutralise(row: pd.DataFrame, groups: dict, keys, baseline: pd.Series) -> pd.DataFrame:
    r = row.copy()
    for k in keys:
        for i in groups[k]:
            c = row.columns[i]
            r.iloc[0, i] = baseline[c]
    return r


def _margin(model, row: pd.DataFrame) -> float:
    """The model's raw score in log-odds: unlike probability it does not flatten out near 0 or 1."""
    return float(model.predict(row, output_margin=True)[0])


def fidelity(model, row: pd.DataFrame, attributions: dict, baseline: pd.Series, toward_diabetes: bool) -> dict:
    """Perturbation test of one explanation against the model (see module docstring). All changes in log-odds."""
    groups = _groups(list(row.columns))
    m0 = _margin(model, row)
    ranked = [k for k, w in sorted(attributions.items(), key=lambda kv: -abs(kv[1])) if abs(w) > 1e-9]
    agree = total = 0
    for k in ranked[:5]:
        delta = m0 - _margin(model, _neutralise(row, groups, [k], baseline))
        total += 1  # a factor the model does not react to (|delta| ~ 0) counts as a miss: the explanation over-stated it
        agree += int(abs(delta) >= 1e-3 and np.sign(delta) == np.sign(attributions[k]))
    # factors the explanation says SUPPORT the model's call, strongest first; removing them should weaken the call
    sign = 1 if toward_diabetes else -1
    support = [k for k in ranked if sign * attributions[k] > 0]
    impact = [sign * (m0 - _margin(model, _neutralise(row, groups, support[:k], baseline)))
              for k in (1, 2, 3) if len(support) >= k]
    return {"direction_agreement": round(agree / total, 3) if total else 0.0,
            "deletion_impact": round(float(np.mean(impact)) if impact else 0.0, 4)}


def explain(hyb: dict, row: pd.DataFrame, friendly: dict) -> dict:
    model, bg = hyb["model"], hyb["background"]
    baseline = bg.median(numeric_only=True)
    out: dict = {}
    methods = {}

    try:
        sv, base = shap_values(model, row)
        items = [{"key": k, "rule": f"{friendly.get(k, k)} = {_fmt(row.iloc[0][k])}" if k != TEXT_GROUP else "Clinical note text (BioBERT)",
                  "weight": round(w, 4)} for k, w in sv.items()]
        out["shap"] = sorted(items, key=lambda x: -abs(x["weight"]))[:TOP_N]
        out["shap_base_value"] = round(base, 4)
        out["shap_units"] = "log-odds"
        methods["SHAP"] = sv
    except Exception as e:  # noqa: BLE001
        out["shap_error"] = f"{type(e).__name__}: {e}"

    try:
        lv, rule_text, meta = lime_values(model, row, bg, friendly)
        items = [{"key": k, "rule": rule_text.get(k) or "Clinical note text (BioBERT)", "weight": round(w, 4)}
                 for k, w in lv.items() if abs(w) > 1e-9]
        out["lime"] = sorted(items, key=lambda x: -abs(x["weight"]))[:TOP_N]
        out["lime_local_prediction"] = meta["local_prediction"]
        out["lime_fit_r2"] = meta["fit_r2"]
        out["lime_units"] = "probability"
        methods["LIME"] = lv
    except Exception as e:  # noqa: BLE001
        out["lime_error"] = f"{type(e).__name__}: {e}"

    if not methods:
        out["note"] = "Explanation could not be generated"
        return out

    toward = float(model.predict_proba(row)[0, 1]) >= hyb.get("threshold", 0.5)
    scores = {m: fidelity(model, row, a, baseline, toward) for m, a in methods.items()}
    top_impact = max(max(s["deletion_impact"] for s in scores.values()), 1e-9)
    for s in scores.values():
        s["fidelity"] = round(0.6 * s["direction_agreement"] + 0.4 * max(s["deletion_impact"], 0) / top_impact, 3)
    best = max(scores, key=lambda m: (scores[m]["fidelity"], m == "SHAP"))
    other = next((m for m in scores if m != best), None)
    out["comparison"] = scores
    out["method"] = best
    out["selected"] = out["shap" if best == "SHAP" else "lime"]
    out["selected_units"] = out[f"{best.lower()}_units"]
    if other:
        a, b = scores[best], scores[other]
        out["reason"] = (f"{best} was chosen: when each of its top factors was removed, the model's score moved the way {best} said "
                         f"in {a['direction_agreement']:.0%} of cases ({other}: {b['direction_agreement']:.0%}), and removing its top "
                         f"supporting factors weakened the model's call by {a['deletion_impact']:.2f} log-odds on average ({other}: {b['deletion_impact']:.2f}).")
    else:
        out["reason"] = f"Only {best} could be computed for this patient."
    return out


# ------------------------------------------------------------------ comparison across many patients
if __name__ == "__main__":
    import time
    import warnings

    from src.config import REPORTS_DIR
    from src.inference import FRIENDLY, models

    warnings.filterwarnings("ignore")
    hyb = models()["hybrid"]
    bg = hyb["background"]
    sample = bg.sample(n=min(60, len(bg)), random_state=7)
    wins = {"SHAP": 0, "LIME": 0}
    rows, t0 = [], time.time()
    stab = []
    for _, r in sample.iterrows():
        row = pd.DataFrame([r.values], columns=bg.columns).astype(float)
        res = explain(hyb, row, FRIENDLY)
        wins[res["method"]] += 1
        rows.append(res["comparison"])
        # LIME stability: same patient, different random seed - how many of the top-5 factors stay the same
        a, _, _ = lime_values(hyb["model"], row, bg, FRIENDLY, seed=0)
        b, _, _ = lime_values(hyb["model"], row, bg, FRIENDLY, seed=1)
        top = lambda d: {k for k, _ in sorted(d.items(), key=lambda kv: -abs(kv[1]))[:5]}  # noqa: E731
        stab.append(len(top(a) & top(b)) / 5)

    def avg(m, k):
        return float(np.mean([x[m][k] for x in rows if m in x]))

    n = len(rows)
    lines = ["# SHAP vs LIME on the hybrid XGBoost diabetes model", "",
             f"{n} patients from the model's background sample. Each patient: both explanations computed and tested against "
             "the model by neutralising factors (set to the typical value) and measuring how the score moves. "
             "Method in `src/explain.py`; regenerate with `python -m src.explain`.", "",
             "| Metric | SHAP | LIME |", "|---|---|---|",
             f"| Direction agreement (top-5 factors) | {avg('SHAP', 'direction_agreement'):.1%} | {avg('LIME', 'direction_agreement'):.1%} |",
             f"| Deletion impact (log-odds the call weakens, top-1..3 supporting factors removed) | {avg('SHAP', 'deletion_impact'):.4f} | {avg('LIME', 'deletion_impact'):.4f} |",
             f"| Combined fidelity | {avg('SHAP', 'fidelity'):.3f} | {avg('LIME', 'fidelity'):.3f} |",
             f"| Same top-5 factors when re-run with another seed | 100% (exact, deterministic) | {np.mean(stab):.0%} |",
             f"| Chosen for the patient | {wins['SHAP']} of {n} | {wins['LIME']} of {n} |", "",
             f"Overall the app shows **{max(wins, key=wins.get)}** for most patients; it still re-checks every patient and "
             "switches to the other method when that one explains the model better for that patient.",
             "", f"_Run time {time.time() - t0:.0f} s._"]
    (REPORTS_DIR / "xai_comparison.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
