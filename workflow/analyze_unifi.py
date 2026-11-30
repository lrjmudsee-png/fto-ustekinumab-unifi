"""Fit the UNIFI FTO interaction using the locally audited GEO inputs.

Run with Python 3.13, NumPy 2.3.2 and SciPy 1.16.1. No network access is used.
"""

import hashlib
import itertools
import json
import platform
from collections import Counter
from pathlib import Path

import numpy as np
import scipy
from scipy.optimize import root
from scipy.special import expit, logit
from scipy.stats import norm

from audit_geo import MISSING, STUDIES, SUPPLEMENT, outcome_code, parse_header, parse_supplement

HERE = Path(__file__).resolve().parent
ACCESSION = "GSE206285"
PROBE = "209702_PM_at"
ARMS = ("placebo", "130mg", "6mgkg")
LABELS = {
    "Placebo IV": "placebo", "Ustekinumab 130 mg IV": "130mg",
    **{f"Ustekinumab 6 mg/kg ({d} mg)": "6mgkg" for d in (260, 390, 520)},
}
Z95 = norm.ppf(0.975)


def load():
    headers = HERE / "cache" / f"{ACCESSION}.header.txt"
    supplement = HERE / "cache" / SUPPLEMENT
    matched = HERE / "matched_samples.json"
    extracts = list((HERE / "cache").glob(f"{ACCESSION}.*.fto.json"))
    if len(extracts) != 1:
        raise ValueError("Expected exactly one locally audited expression extract")
    expression = extracts[0]
    meta = parse_header(headers.read_bytes())
    covariates, _ = parse_supplement(supplement.read_bytes(), meta)
    fto = json.loads(expression.read_text(encoding="utf-8"))[PROBE]
    audited = {
        sample["gsm"]: (
            sample["participant_id"], sample["treatment_label"], sample["outcome"],
            sample["fto_expression"][PROBE],
        )
        for sample in json.loads(matched.read_text(encoding="utf-8"))[ACCESSION]["samples"]
    }
    patient_key, disease_key, disease, visit, endpoint, codes = STUDIES[ACCESSION]
    rows, subjects, direct = [], set(), {}
    for gsm, sample in meta.items():
        if sample.get(disease_key) != disease or sample.get("visit") != visit:
            continue
        patient = sample[patient_key]
        if patient.lower() in MISSING or patient in subjects:
            raise ValueError(f"Missing or duplicate participant: {gsm}")
        subjects.add(patient)
        raw_arm = sample["treatment"]
        outcome = {"missing": None, "yes": 1, "no": 0}[outcome_code(sample[endpoint], codes)]
        value = float(fto[gsm])
        if not np.isfinite(value):
            raise ValueError(f"Nonfinite FTO expression: {gsm}")
        cov = covariates.get(gsm, {})
        mayo = cov.get("Field[Mayo_score]", "").strip()
        mayo = None if mayo.lower() in MISSING else float(mayo)
        anti = cov.get("Field[Anti_TNF_history]", "").strip()
        anti = None if anti.lower() in MISSING else {"Y": 1, "N": 0}[anti]
        if outcome is not None:
            direct[gsm] = (patient, raw_arm, outcome, value)
        rows.append((LABELS[raw_arm], outcome, value, mayo, anti))
    if direct != audited:
        raise ValueError("Cached GEO labels and expression disagree with the earlier audit")
    expected = {"placebo": (186, 184, 27), "130mg": (180, 176, 31), "6mgkg": (184, 182, 25)}
    for arm, counts in expected.items():
        actual = Counter(row[1] for row in rows if row[0] == arm)
        if (sum(actual.values()), actual[0] + actual[1], actual[1]) != counts:
            raise ValueError(f"Population counts changed for {arm}")
    inputs = {
        path.relative_to(HERE).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (headers, supplement, expression, matched)
    }
    return rows, inputs


def fit(x, y):
    """Binomial logit maximum likelihood from its score and analytic information."""
    if np.linalg.matrix_rank(x) != x.shape[1] or not 0 < np.mean(y) < 1:
        raise ValueError("No estimable binomial model with this design")

    def score(beta):
        return x.T @ (expit(x @ beta) - y)

    def info(beta):
        mu = expit(x @ beta)
        return (x.T * (mu * (1 - mu))) @ x

    start = np.zeros(x.shape[1])
    start[0] = logit(np.mean(y))
    fit_result = root(score, start, jac=info, options={"xtol": 1e-10})
    beta = fit_result.x
    max_score = np.max(np.abs(score(beta)))
    if not np.all(np.isfinite(beta)) or max_score > 1e-7:
        raise ValueError(f"Binomial score did not converge: {fit_result.message}, {max_score:g}")
    information = info(beta)
    np.linalg.cholesky(information)
    covariance = np.linalg.inv(information)
    return beta, covariance, float(max_score)


def interaction(beta, cov):
    b, se = beta[3], np.sqrt(cov[3, 3])
    lo, point, hi = np.exp(b + np.array([-Z95, 0, Z95]) * se)
    return {
        "log_or": float(b), "se": float(se), "or": float(point),
        "low": float(lo), "high": float(hi), "p": float(2 * norm.sf(abs(b / se))),
    }


def std_error(gradient, cov):
    return float(np.sqrt(gradient @ cov @ gradient))


def predict(value, mean, sd, beta, cov):
    z = (value - mean) / sd
    estimate = {"fto": float(value)}
    gradients = []
    for active, arm in ((0, "placebo"), (1, "ust")):
        x = np.array([1, active, z, active * z])
        eta = float(x @ beta)
        mu = float(expit(eta))
        low, high = expit(eta + np.array([-Z95, Z95]) * std_error(x, cov))
        estimate.update({arm: mu, f"{arm}_low": float(low), f"{arm}_high": float(high)})
        gradients.append(mu * (1 - mu) * x)
    diff = estimate["ust"] - estimate["placebo"]
    g = gradients[1] - gradients[0]
    lo, hi = diff + np.array([-Z95, Z95]) * std_error(g, cov)
    estimate.update({"rd": diff, "rd_low": float(lo), "rd_high": float(hi)})
    return estimate, g


def analyze(rows, inputs):
    arms = np.array([r[0] for r in rows])
    y = np.array([np.nan if r[1] is None else r[1] for r in rows], dtype=float)
    value = np.array([r[2] for r in rows])
    covariates = np.array([r[3:] for r in rows], dtype=float)
    known = np.isfinite(y)
    mean, sd = np.mean(value[known]), np.std(value[known], ddof=1)
    z = (value - mean) / sd
    active = arms != "placebo"
    x = np.column_stack([np.ones(len(z)), active, z, active * z])

    def model(mask, outcome=y, design=x):
        beta, cov, score = fit(design[mask], outcome[mask])
        return {
            "n": int(mask.sum()), "events": int(outcome[mask].sum()),
            "interaction": interaction(beta, cov), "max_abs_score": score,
        }, beta, cov

    primary, beta, cov = model(known)
    pred, gradients = zip(*(predict(v, mean, sd, beta, cov) for v in np.quantile(value[known], [0.25, 0.5, 0.75])))
    diff = pred[2]["rd"] - pred[0]["rd"]
    lo, hi = diff + np.array([-Z95, Z95]) * std_error(gradients[2] - gradients[0], cov)
    q05, q95 = np.quantile(value[known], [0.05, 0.95])
    grid_lo = max(q05, min(value[known & active]), min(value[known & ~active]))
    grid_hi = min(q95, max(value[known & active]), max(value[known & ~active]))
    curve = [predict(v, mean, sd, beta, cov)[0] for v in np.linspace(grid_lo, grid_hi, 101)]

    dose = {
        arm: model(known & ((arms == arm) | ~active))[0]
        for arm in ("130mg", "6mgkg")
    }
    adjust_mask = known & np.isfinite(covariates).all(axis=1)
    adjusted, _, _ = model(adjust_mask, design=np.column_stack((x, covariates)))
    adjusted_reference, _, _ = model(adjust_mask)
    present = np.ones(len(z), dtype=bool)
    missing_active = active[~known]

    def imputed(labels):
        filled = y.copy()
        filled[~known] = labels
        return model(present, outcome=filled)[0]

    missing = {
        "all_no": imputed(0), "all_yes": imputed(1),
        "only_ust_yes": imputed(missing_active),
        "only_placebo_yes": imputed(~missing_active),
    }
    all_point_estimates = [
        imputed(labels)["interaction"]["or"]
        for labels in itertools.product((0, 1), repeat=int((~known).sum()))
    ]
    counts = {}
    for arm, group in [
        *((arm, arms == arm) for arm in ARMS),
        ("ust", active), ("total", present),
    ]:
        counts[arm] = {
            "baseline": int(group.sum()), "observed": int((group & known).sum()),
            "events": int((group & (y == 1)).sum()), "missing": int((group & ~known).sum()),
        }

    return {
        "accession": ACCESSION, "probe": PROBE, "endpoint": STUDIES[ACCESSION][4],
        "software": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__},
        "inputs_sha256": inputs, "counts": counts,
        "fto": {"mean": float(mean), "sample_sd": float(sd)},
        "primary": primary,
        "quartiles": dict(zip(("p25", "p50", "p75"), pred)),
        "risk_difference_change_p75_minus_p25": {"rd": diff, "low": float(lo), "high": float(hi)},
        "curve": curve, "dose": dose, "covariate_adjusted": adjusted,
        "covariate_subset_unadjusted": adjusted_reference,
        "missing_scenarios": missing,
        "missing_exhaustive": {
            "assignments": len(all_point_estimates),
            "min_or": min(all_point_estimates), "max_or": max(all_point_estimates),
        },
    }


if __name__ == "__main__":
    result = analyze(*load())
    output = HERE / "analysis_results.json"
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("Wrote", output.name)
    print(result["primary"], result["missing_exhaustive"])
