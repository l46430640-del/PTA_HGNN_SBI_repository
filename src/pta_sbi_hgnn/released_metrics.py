"""Numerical definitions used for the released posterior diagnostics."""


from dataclasses import asdict
import importlib
import numpy as np


TARGETS = ["beta", "phi_eff", "m_eff"]
RAW_NAMES = ["beta", "phi_star", "ell_M"]
EFFECTIVE_NAMES = TARGETS
BOOTSTRAP_DRAWS = 10000
BOOTSTRAP_SEED = 20261103


RMS_FIELDS = ("total_residual_rms_per_pulsar", "residual_node_features")


def module(name):
    return importlib.import_module("pta_sbi_hgnn." + name)


def effective_truth(core, context):
    beta = core["beta"]
    phi = (core["phi_star"] - context["phi_mean"]) / context["phi_std"]
    logm = (np.log10(core["M_BH_max"] / 1e10) - context["logm_mean"]) / context["logm_std"]
    return np.column_stack([beta, (phi - (beta-context["beta_mean"])/context["beta_std"]) / np.sqrt(2),
                            0.181*phi + 0.983*logm])


def effective_samples(raw, context):
    result = np.array(raw, dtype=float, copy=True)
    result[..., 1] = ((raw[..., 1]-context["phi_mean"])/context["phi_std"]
                      - (raw[..., 0]-context["beta_mean"])/context["beta_std"]) / np.sqrt(2)
    return result


def posterior_metrics(truth, samples):
    mean, std = samples.mean(axis=1), samples.std(axis=1)
    cdf = np.mean(samples <= truth[:, None, :], axis=1)
    rows = {}
    for j, name in enumerate(TARGETS):
        low, high = np.quantile(samples[:, :, j], [0.05, 0.95], axis=1)
        hits = (low <= truth[:, j]) & (truth[:, j] <= high)
        coverage = hits.mean()
        rows[name] = {"r": float(np.corrcoef(truth[:, j], mean[:, j])[0, 1]),
                      "mae": float(np.mean(np.abs(mean[:, j]-truth[:, j]))),
                      "nmae": float(np.mean(np.abs(mean[:, j]-truth[:, j]))/np.std(truth[:, j])),
                      "coverage90": float(coverage), "hits90": int(hits.sum()),
                      "coverage90_se": float(np.sqrt(coverage*(1-coverage)/len(truth))),
                      "median_width": float(np.median(std[:, j]))}
    return {"n": len(truth), "draws": samples.shape[1], "metrics": rows,
            "truth": truth, "posterior_mean": mean, "posterior_std": std, "cdf_at_truth": cdf,
            "z_score": (truth-mean)/std}


def metrics(truth, samples, reference_scale):
    covariance = np.array([np.cov(row, rowvar=False) for row in samples])
    diagonal = np.sqrt(np.diagonal(covariance, axis1=1, axis2=2))
    correlation = covariance / (diagonal[:, :, None] * diagonal[:, None, :])
    normalized_covariance = covariance / np.outer(reference_scale, reference_scale)[None]
    tri = np.triu_indices(truth.shape[1], k=1)
    lo, hi = np.quantile(samples, [.05, .95], axis=1)
    coverage = np.mean((lo <= truth) & (truth <= hi), axis=0)
    z = (truth - samples.mean(axis=1)) / samples.std(axis=1)
    return {"median_max_abs_correlation": float(np.median(np.max(np.abs(correlation[:, tri[0], tri[1]]), axis=1))),
            "median_log10_condition_native": float(np.median(np.log10(np.linalg.cond(covariance)))),
            "median_log10_condition_reference_standardized": float(np.median(np.log10(np.linalg.cond(normalized_covariance)))),
            "any_abs_z_above_2": float(np.mean(np.any(np.abs(z) > 2, axis=1))),
            "coverage90": coverage, "mean_abs_coverage90_error": float(np.mean(np.abs(coverage-.9))),
            "posterior_mean": samples.mean(axis=1), "posterior_std": samples.std(axis=1),
            "z_score": z, "reference_scale": reference_scale}


def project_raw(values, context):
    values = np.asarray(values, dtype=float)
    beta = (values[..., 0] - context["beta_mean"]) / context["beta_std"]
    phi = (values[..., 1] - context["phi_mean"]) / context["phi_std"]
    mass = (values[..., 2] - context["logm_mean"]) / context["logm_std"]
    return np.stack([values[..., 0], (phi-beta)/np.sqrt(2), .181*phi+.983*mass], axis=-1)


def recovery_metrics(truth, samples, names):
    errors = np.abs(samples.mean(axis=1) - truth)
    scale = truth.std(axis=0)
    if np.any(scale <= 0):
        raise ValueError("Recovery requires nonconstant target values")
    low, high = np.quantile(samples, [.05, .95], axis=1)
    hits = ((low <= truth) & (truth <= high)).sum(axis=0)
    return {name: {"truth_scale": float(scale[j]), "mae": float(errors[:, j].mean()),
                   "nmae": float(errors[:, j].mean()/scale[j]), "hits90": int(hits[j]),
                   "coverage90": float(hits[j]/len(truth))} for j, name in enumerate(names)}


def paired_nmae_differences(truth, errors, pairs, *, draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED):
    truth, errors = np.asarray(truth), np.asarray(errors)
    if truth.shape != errors.shape or truth.ndim != 2 or np.any(truth.std(axis=0) <= 0):
        raise ValueError("Matched error and nonconstant truth columns are required")
    estimate = errors.mean(axis=0)/truth.std(axis=0)
    rng = np.random.default_rng(seed)
    distributions = {name: [] for name in pairs}
    # Resample whole realizations jointly, including each target's NMAE denominator.
    for start in range(0, draws, 256):
        indices = rng.integers(len(truth), size=(min(256, draws-start), len(truth)))
        scales = truth[indices].std(axis=1)
        if np.any(scales <= 0):
            raise ValueError("A bootstrap resample has a constant target")
        values = errors[indices].mean(axis=1)/scales
        for name, (left, right) in pairs.items():
            distributions[name].append(values[:, left] - values[:, right])
    return {name: {"difference": float(estimate[left]-estimate[right]),
                   "ci95": np.quantile(np.concatenate(distributions[name]), [.025, .975]).tolist()}
            for name, (left, right) in pairs.items()}


def compare_subset(raw_truth, raw_samples, effective_truth, direct_samples, context, *, bootstrap=True):
    projected = project_raw(raw_samples, context)
    np.testing.assert_allclose(project_raw(raw_truth, context), effective_truth, rtol=1e-10, atol=1e-12)
    result = {"n": len(raw_truth), "draws_per_case": raw_samples.shape[1],
              "raw": recovery_metrics(raw_truth, raw_samples, RAW_NAMES),
              "raw_projected": recovery_metrics(effective_truth, projected, EFFECTIVE_NAMES),
              "effective_direct": recovery_metrics(effective_truth, direct_samples, EFFECTIVE_NAMES)}
    if bootstrap:
        joint_truth = np.column_stack([raw_truth[:, 1:], effective_truth[:, 2]])
        joint_mean = np.column_stack([raw_samples.mean(axis=1)[:, 1:], projected.mean(axis=1)[:, 2]])
        result["within_raw_posterior"] = paired_nmae_differences(
            joint_truth, np.abs(joint_mean-joint_truth), {"phi_star_minus_m_eff": (0, 2), "ell_M_minus_m_eff": (1, 2)})
        paired_truth = np.column_stack([effective_truth, effective_truth])
        paired_error = np.column_stack([np.abs(projected.mean(axis=1)-effective_truth),
                                        np.abs(direct_samples.mean(axis=1)-effective_truth)])
        result["projected_minus_direct"] = paired_nmae_differences(
            paired_truth, paired_error, {name: (j, j+3) for j, name in enumerate(EFFECTIVE_NAMES)})
    return result


def separation_from_recovery(recovery):
    local = module("recoverability_distinguishability_map")
    external = dict(recovery, target_names=TARGETS)
    rows = [asdict(local._build_pair_result({"external": external}, pair)) for pair in local.PAIR_SPECS]
    for row in rows:
        fraction = row["class_fractions"]["distinguishable"]
        row["fraction_se"] = float(np.sqrt(fraction * (1 - fraction) / len(external["truth"])))
        row["separated_count"] = int(np.sum(row["class_labels"] == "distinguishable"))
    return {"n": len(external["truth"]), "neighbors": 6,
            "thresholds": {"D_min": 1.5, "B_max": 1.0}, "pairs": rows}


def width_rescaling(recovery, separation, baseline_days):
    baseline = baseline_days / 365.25
    times = np.array([baseline, 15.0, 20.0, 25.0])
    gain = np.sqrt(times / baseline)
    widths = np.median(recovery["posterior_std"], axis=0)[:, None] / gain[None, :]
    fractions = []
    for row in separation["pairs"]:
        score = np.asarray(row["distinguishability_score"])
        bias = np.asarray(row["normalized_bias_radius"])
        selected = (score[:, None] * gain[None, :] >= 1.5) & (bias[:, None] <= 1)
        fractions.append(selected.mean(axis=0))
    return {"baseline_days": baseline_days, "baseline_years": baseline, "times_years": times,
            "gain": gain, "target_names": TARGETS, "median_widths": widths,
            "pairs": [r["pair"] for r in separation["pairs"]], "fractions": np.asarray(fractions),
            "assumptions": "Only posterior widths change as sqrt(T0/T). Posterior means, truths, truth scales and six-neighbor distances stay fixed; B is unchanged and D scales as sqrt(T/T0).",
            "scope": "Illustrative width law, not a simulated observing forecast."}


def fixed_rms_normalization(arrays, original_epochs, training_epochs):
    if original_epochs <= 0 or training_epochs <= 0:
        raise ValueError("Epoch counts must be positive")
    result = dict(arrays)
    factor = np.sqrt(original_epochs/training_epochs)
    result[RMS_FIELDS[0]] = np.asarray(arrays[RMS_FIELDS[0]], dtype=float)*factor
    result[RMS_FIELDS[1]] = np.asarray(arrays[RMS_FIELDS[1]], dtype=float).copy()
    result[RMS_FIELDS[1]][..., :2] *= factor
    return result


def archived_background_normalization(arrays):
    """Invert the documented legacy sky-area correction for a frozen-model input."""
    result = dict(arrays)
    pixel_area = 4*np.pi/arrays["split_foreground_mean_map"].shape[-1]
    result["background_cross_power"] = arrays["background_cross_power"]*pixel_area
    for suffix in ["prefit", "postfit"]:
        for term in ["earth", "pulsar"]:
            key = f"gw_background_{term}_{suffix}"
            result[key] = arrays[key]*np.sqrt(pixel_area)
        gw = sum(result[f"gw_{component}_{suffix}"] for component in
                 ["background_earth", "background_pulsar", "foreground_earth", "foreground_pulsar"])
        result[f"gw_total_{suffix}"] = gw
        result[f"total_{suffix}"] = gw + sum(arrays[f"{component}_{suffix}"] for component in
            ["white_noise", "red_noise", "dm_noise", "clock_noise", "ephemeris_noise", "backend_noise"])
    return result
