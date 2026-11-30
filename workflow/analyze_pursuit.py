"""Fit the PURSUIT-SC exploratory FTO interaction on the audited GEO cache."""

import hashlib
import json
import platform
from collections import Counter
from pathlib import Path

import numpy as np
import scipy
from scipy.stats import chi2

from analyze_unifi import PROBE, Z95, fit, interaction, predict, std_error
from audit_geo import MISSING, STUDIES, outcome_code, parse_header, save, summarize

HERE = Path(__file__).resolve().parent
ACCESSION = "GSE92415"
ARMS = {"Placebo": 0, "golimumab": 1}


def load():
    header = HERE / "cache" / f"{ACCESSION}.header.txt"
    matched = HERE / "matched_samples.json"
    extracts = sorted((HERE / "cache").glob(f"{ACCESSION}.*.fto.json"))
    if len(extracts) != 1:
        raise ValueError("Expected exactly one audited GSE92415 FTO extract")
    expression = extracts[0]
    summary, eligible = summarize(ACCESSION, parse_header(header.read_bytes()))
    fto = json.loads(expression.read_text(encoding="utf-8"))[PROBE]
    audited = {
        row["gsm"]: (row["participant_id"], row["treatment_label"], row["outcome"],
                     row["fto_expression"][PROBE], row["covariates_as_deposited"]["mayo score"])
        for row in json.loads(matched.read_text(encoding="utf-8"))[ACCESSION]["samples"]
    }
    _, _, _, _, endpoint, codes = STUDIES[ACCESSION]
    direct, rows = {}, []
    for gsm, sample in eligible.items():
        arm = sample["treatment"]
        y = int(outcome_code(sample[endpoint], codes) == "yes")
        expr = float(fto[gsm])
        if not np.isfinite(expr):
            raise ValueError(f"Nonfinite expression at {gsm}")
        score = sample.get("mayo score", "").strip()
        mayo = float(score) if score.lower() not in MISSING else np.nan
        direct[gsm] = (sample["subject"], arm, y, expr, score)
        rows.append((ARMS[arm], y, expr, mayo))
    if direct != audited:
        raise ValueError("GEO headers and FTO extract disagree with the prior audit")
    if summary["uc_baseline"] != 87 or Counter((r[0], r[1]) for r in rows) != {
        (0, 0): 17, (0, 1): 11, (1, 0): 27, (1, 1): 32,
    }:
        raise ValueError("PURSUIT population or endpoint counts changed")
    inputs = {
        path.relative_to(HERE).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (header, expression, matched, HERE / "PURSUIT跨药物分析方案.md")
    }
    return np.asarray(rows), summary, inputs


def log_likelihood(x, y, beta):
    eta = x @ beta
    return float(np.sum(y * eta - np.logaddexp(0, eta)))


def analyze(data, summary, inputs):
    active, y, fto, mayo = data.T
    mean, sd = np.mean(fto), np.std(fto, ddof=1)
    z = (fto - mean) / sd
    x = np.column_stack([np.ones(len(z)), active, z, active * z])
    beta, covariance, score = fit(x, y)
    x_reduced = x[:, :3]
    beta_reduced, _, _ = fit(x_reduced, y)
    lr = 2 * (log_likelihood(x, y, beta) - log_likelihood(x_reduced, y, beta_reduced))
    if lr < -1e-7:
        raise ValueError("Interaction likelihood is below the nested model likelihood")

    known_mayo = np.isfinite(mayo)
    beta_adjusted, cov_adjusted, adjusted_score = fit(
        np.column_stack([x, mayo])[known_mayo], y[known_mayo]
    )
    common_support = [
        float(max(min(fto[active == a]) for a in (0, 1))),
        float(min(max(fto[active == a]) for a in (0, 1))),
    ]

    probabilities, gradients = {}, []
    for q, value in zip(("p25", "p50", "p75"), np.quantile(fto, [0.25, 0.5, 0.75]), strict=True):
        item, gradient = predict(value, mean, sd, beta, covariance)
        # Translate the shared prediction routine's active-arm keys for this study.
        item = {key.replace("ust", "golimumab"): val for key, val in item.items()}
        item["within_common_support"] = bool(common_support[0] <= value <= common_support[1])
        probabilities[q] = item
        gradients.append(gradient)

    rd_change = probabilities["p75"]["rd"] - probabilities["p25"]["rd"]
    low, high = rd_change + np.array([-Z95, Z95]) * std_error(gradients[2] - gradients[0], covariance)
    return {
        "accession": ACCESSION, "probe": PROBE, "endpoint": summary["endpoint"],
        "software": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__},
        "inputs_sha256": inputs,
        "population": {
            "total_sample_records": summary["total_samples"], "uc_baseline": summary["uc_baseline"],
            "arm_outcomes": summary["baseline_arms"],
        },
        "fto": {"mean": float(mean), "sample_sd": float(sd), "common_support": common_support},
        "primary": {
            "n": len(y), "events": int(y.sum()), "interaction": interaction(beta, covariance),
            "max_abs_score": score, "likelihood_ratio": max(0.0, lr),
            "likelihood_ratio_p": float(chi2.sf(max(0.0, lr), 1)),
        },
        "mayo_adjusted": {
            "n": int(known_mayo.sum()), "events": int(y[known_mayo].sum()),
            "interaction": interaction(beta_adjusted, cov_adjusted), "max_abs_score": adjusted_score,
        },
        "quartiles": probabilities,
        "risk_difference_change_p75_minus_p25": {"rd": rd_change, "low": float(low), "high": float(high)},
    }


if __name__ == "__main__":
    result = analyze(*load())
    output = HERE / "pursuit_analysis_results.json"
    save(output, (json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8"))
    print(result["primary"])
    print(result["mayo_adjusted"])
