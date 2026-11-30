"""Reproduce the 2026-11 UNIFI revision analyses from the locally audited GEO inputs."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq, root
from scipy.special import expit
from scipy.stats import chi2, norm, spearmanr

from analyze_unifi import (
    ACCESSION, ARMS, HERE, LABELS, MISSING, STUDIES, SUPPLEMENT, Z95, analyze,
    fit, interaction, load, outcome_code, parse_header, parse_supplement,
)


def log_likelihood(design, y, beta):
    eta = design @ beta
    return float(np.sum(y * eta - np.logaddexp(0, eta)))


def score_and_information(design, y, beta, penalized):
    mu = expit(design @ beta)
    weight = mu * (1 - mu)
    info = (design.T * weight) @ design
    residual = y - mu
    if penalized:
        leverage = weight * np.sum(design * np.linalg.solve(info, design.T).T, axis=1)
        residual = residual + leverage * (0.5 - mu)
    return design.T @ residual, info


def optimize_likelihood(design, y, start, penalized=False, fixed=None):
    free = np.arange(design.shape[1])
    if fixed is not None:
        free = free[free != fixed[0]]

    def coefficients(values):
        beta = start.copy()
        beta[free] = values
        if fixed is not None:
            beta[fixed[0]] = fixed[1]
        return beta

    def score(values):
        return score_and_information(design, y, coefficients(values), penalized)[0][free]

    result = root(score, start[free], options={"xtol": 1e-10})
    residual = np.max(np.abs(score(result.x)))
    if not np.isfinite(residual) or residual > 1e-7:
        raise ValueError(f"Could not optimize likelihood (maximum score {residual:g})")
    beta = coefficients(result.x)
    value = log_likelihood(design, y, beta)
    if penalized:
        _, info = score_and_information(design, y, beta, True)
        value += np.log(np.diag(np.linalg.cholesky(info))).sum()
    return beta, float(value)


def profile_interaction(design, y, mle, penalized=False):
    beta, maximum = optimize_likelihood(design, y, mle, penalized)
    cutoff = chi2.ppf(0.95, 1)

    def distance(value):
        _, constrained = optimize_likelihood(design, y, beta, penalized, (3, value))
        return 2 * (maximum - constrained)

    limits = []
    for direction in (-1, 1):
        edge = beta[3] + direction
        while distance(edge) < cutoff:
            edge = beta[3] + 2 * (edge - beta[3])
        limits.append(brentq(lambda value: distance(value) - cutoff, *sorted((beta[3], edge))))
    low, point, high = np.exp([limits[0], beta[3], limits[1]])
    statistic = distance(0.0)
    return {"or": point, "low": low, "high": high, "lr": statistic, "p": chi2.sf(statistic, 1)}


def contrast(beta, cov, weights):
    estimate = weights @ beta
    se = np.sqrt(weights @ cov @ weights)
    low, point, high = np.exp(estimate + np.array([-Z95, 0, Z95]) * se)
    return {"or": point, "low": low, "high": high, "p": 2 * norm.sf(abs(estimate / se))}


def model(design, y):
    beta, cov, _ = fit(design, y)
    return {"n": len(y), "events": int(y.sum()), "interaction": interaction(beta, cov)}


def spline_basis(z, knots):
    left, middle, right = knots
    positive = lambda value: np.maximum(value, 0) ** 3
    return (
        positive(z - left)
        - (right - left) / (right - middle) * positive(z - middle)
        + (middle - left) / (right - middle) * positive(z - right)
    ) / (right - left) ** 2


def numeric_covariate(raw):
    return np.nan if raw.strip().lower() in MISSING else float(raw)


def summarize(values, mask):
    values = values[mask & np.isfinite(values)]
    result = {"n": len(values), "missing": int(mask.sum()) - len(values)}
    if len(values):
        q25, median, q75 = np.quantile(values, [0.25, 0.5, 0.75])
        result.update(mean=float(values.mean()), q25=q25, median=median, q75=q75)
    if len(values) > 1:
        result["sd"] = float(values.std(ddof=1))
    return result


def revision(rows, inputs, verification_path):
    primary = analyze(rows, inputs)
    metadata = parse_header((HERE / "cache" / f"{ACCESSION}.header.txt").read_bytes())
    clinical, _ = parse_supplement((HERE / "cache" / SUPPLEMENT).read_bytes(), metadata)
    _, diagnosis, disease, visit, endpoint, codes = STUDIES[ACCESSION]
    samples = [(gsm, meta) for gsm, meta in metadata.items()
               if meta.get(diagnosis) == disease and meta.get("visit") == visit]
    arms = np.array([row[0] for row in rows])
    value = np.array([row[2] for row in rows])
    y = np.array([row[1] for row in rows], dtype=float)
    extract = next((HERE / "cache").glob(f"{ACCESSION}.*.fto.json"))
    fto = json.loads(extract.read_text(encoding="utf-8"))[primary["probe"]]
    restored = [(LABELS[meta["treatment"]], {"yes": 1, "no": 0, "missing": None}[
        outcome_code(meta[endpoint], codes)], float(fto[gsm])) for gsm, meta in samples]
    if restored != [row[:3] for row in rows]:
        raise ValueError("Clinical covariates cannot be aligned to the audited baseline rows")

    known = np.isfinite(y)
    active = arms != "placebo"
    z = (value - primary["fto"]["mean"]) / primary["fto"]["sample_sd"]
    design = np.column_stack((np.ones(len(z)), active, z, active * z))
    x, observed = design[known], y[known]
    beta, cov, max_score = fit(x, observed)
    profile = profile_interaction(x, observed, beta)
    if not np.isclose(profile["or"], primary["primary"]["interaction"]["or"], rtol=1e-8):
        raise ValueError("Revision did not reproduce the primary interaction")
    firth = profile_interaction(x, observed, beta, penalized=True)
    additive, additive_cov, _ = fit(x[:, :3], observed)
    contrasts = {
        "fto_placebo": contrast(beta, cov, np.array([0, 0, 1, 0])),
        "fto_ust": contrast(beta, cov, np.array([0, 0, 1, 1])),
        "ust_at_mean_fto": contrast(beta, cov, np.array([0, 1, 0, 0])),
        "fto_common_slope": contrast(additive, additive_cov, np.array([0, 0, 1])),
    }

    knots = np.quantile(z[known], [0.10, 0.50, 0.90])
    nonlinear = spline_basis(z, knots)[known]
    spline_models = {
        "no_interaction": np.column_stack((x[:, :3], nonlinear)),
        "linear_interaction": np.column_stack((x, nonlinear)),
        "full": np.column_stack((x, nonlinear, active[known] * nonlinear)),
    }
    spline_ll = {key: log_likelihood(matrix, observed, fit(matrix, observed)[0])
                 for key, matrix in spline_models.items()}
    spline_tests = {}
    for key, reduced, df in (("joint_interaction", "no_interaction", 2),
                             ("nonlinear_interaction", "linear_interaction", 1)):
        lr = 2 * (spline_ll["full"] - spline_ll[reduced])
        spline_tests[key] = {"lr": lr, "df": df, "p": chi2.sf(lr, df)}
    spline_tests["knots_log2"] = np.quantile(value[known], [0.10, 0.50, 0.90]).tolist()

    clinical_values = {"fto": value, "mayo": np.array([row[3] for row in rows]),
                       "anti_tnf": np.array([row[4] for row in rows])}
    supplement_fields = {"duration": "Disease_duration", "crp": "CRP", "calprotectin": "Calprotectin",
                         "neutrophils_lp": "Neutrophils_LP", "neutrophils_ep": "Neutrophils_Epithelium"}
    for key, field in supplement_fields.items():
        clinical_values[key] = np.array([numeric_covariate(clinical[gsm][f"Field[{field}]"])
                                         for gsm, _ in samples])
    if any(not set(clinical_values[key][np.isfinite(clinical_values[key])]) <= {0, 1, 2, 3}
           for key in ("neutrophils_lp", "neutrophils_ep")):
        raise ValueError("Unexpected neutrophil grade in the GEO supplement")
    baseline = {}
    for name, mask in {**{arm: arms == arm for arm in ARMS}, "ust": active, "all": np.ones(len(z), dtype=bool),
                       "healing_observed": known, "healing_missing": ~known}.items():
        baseline[name] = {"n": int(mask.sum()), **{key: summarize(values, mask)
                                                    for key, values in clinical_values.items()}}
    correlations = {}
    for key, values in clinical_values.items():
        if key not in ("fto", "anti_tnf"):
            available = np.isfinite(values)
            rho, p = spearmanr(value[available], values[available])
            correlations[key] = {"n": int(available.sum()), "rho": rho, "p": p}

    hist = np.column_stack([clinical_values[key] for key in ("neutrophils_lp", "neutrophils_ep")])
    hist_observed = known & np.isfinite(hist).all(axis=1)
    hist_z = hist - np.mean(hist[hist_observed], axis=0)
    hist_main = np.column_stack((design, hist_z))
    hist_interactions = np.column_stack((hist_main, hist_z * active[:, None]))
    histology = {
        "reference": model(design[hist_observed], y[hist_observed]),
        "grade_main_effects": model(hist_main[hist_observed], y[hist_observed]),
        "grade_main_and_treatment_interactions": model(hist_interactions[hist_observed], y[hist_observed]),
    }

    dose_130, dose_6 = arms == "130mg", arms == "6mgkg"
    dose_x = np.column_stack((np.ones(len(z)), dose_130, dose_6, z, dose_130 * z, dose_6 * z))[known]
    dose_beta, dose_cov, _ = fit(dose_x, observed)
    dose_contrast = contrast(dose_beta, dose_cov, np.array([0, 0, 0, 0, -1, 1]))
    remission_field = "clinical remission at week 8"
    remission = np.array([{"Y": 1, "N": 0}[meta[remission_field]] for _, meta in samples])
    remission_result = model(design, remission)
    remission_result["arms"] = {name: {"n": int(mask.sum()), "events": int(remission[mask].sum())}
                                for name, mask in (("placebo", ~active), ("ust", active))}

    prediction = expit(x @ beta)
    leverage = prediction * (1 - prediction) * np.sum(x * (x @ cov), axis=1)
    omitted = []
    for index in range(len(observed)):
        retain = np.arange(len(observed)) != index
        omitted.append(fit(x[retain], observed[retain])[0][3])

    cuts = np.quantile(value[known], [0.25, 0.50, 0.75])
    bins = np.searchsorted(cuts, value, side="right")
    quartiles = []
    for number in range(4):
        groups = {}
        for label, mask in (("placebo", ~active), ("ust", active)):
            use = known & mask & (bins == number)
            groups[label] = {"n": int(use.sum()), "events": int(y[use].sum())}
        quartiles.append(groups)

    if verification_path is not None:
        np.savetxt(verification_path, np.column_stack((y, active, z, hist, remission, dose_130, dose_6)),
                   delimiter=",", header="y,t,z,lp,ep,rem,d130,d6", comments="", fmt="%.16g")

    return {"inputs_sha256": inputs, "software": primary["software"], "primary_wald": primary["primary"],
            "primary_profile": profile, "firth": firth, "contrasts": contrasts, "spline": spline_tests,
            "baseline": baseline, "fto_correlations": correlations, "histology": histology,
            "dose_interaction_contrast_6mgkg_vs_130mg": dose_contrast, "clinical_remission": remission_result,
            "diagnostics": {"max_abs_score": max_score, "max_leverage": float(leverage.max()),
                            "leave_one_out_min_or": float(np.exp(min(omitted))),
                            "leave_one_out_max_or": float(np.exp(max(omitted)))},
            "observed_by_fto_quartile": quartiles}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "unifi_revision_results.json")
    parser.add_argument("--verification-data", type=Path)
    args = parser.parse_args()
    result = revision(*load(), args.verification_data)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote {args.output}")
