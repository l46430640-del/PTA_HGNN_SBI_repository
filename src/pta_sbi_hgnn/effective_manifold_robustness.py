from __future__ import annotations

import argparse
import copy
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from .config import PopulationConfig, PrototypeConfig, load_config
from .cosmology import build_cosmology_backend
from .effective_target_directions import load_effective_target_context, phi_eff_definition
from .grid import build_grids
from .parameter_response_effective_figure import phi_eff_track_points
from .parameter_response_figure import (
    DEFAULT_CONFIG_PATH,
    DEFAULT_EXT_DATASET_PATH,
    M_EFF_LOGM_WEIGHT,
    M_EFF_PHI_WEIGHT,
    m_eff_track_points,
    summarize_population_response,
)
from .population_model import compute_population_terms


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = ROOT / "outputs" / "effective_manifold_robustness_20260424"
DEFAULT_PHI_SEARCH_RESULTS_PATH = (
    ROOT / "outputs" / "phi_effective_direction_search_20260423" / "phi_effective_direction_search_results.json"
)
DEFAULT_EFFECTIVE_DIRECTION_RESULTS_PATH = (
    ROOT / "outputs" / "effective_direction_basis_20260423" / "effective_direction_results.json"
)
DEFAULT_RECOVERED_RESULTS_PATH = (
    ROOT / "outputs" / "reduced_recovered_vs_truth_phi_eff_20260423" / "reduced_recovered_vs_truth_results.json"
)


def _population_config_with(base: PrototypeConfig, **updates: float) -> PrototypeConfig:
    new_population = PopulationConfig(**{**base.population.__dict__, **updates})
    updated = copy.deepcopy(base)
    object.__setattr__(updated, "population", new_population)
    return updated


def build_higher_resolution_config(config: PrototypeConfig) -> PrototypeConfig:
    return replace(
        config,
        frequency=replace(config.frequency, n_bins=max(config.frequency.n_bins * 2, 8)),
        redshift=replace(config.redshift, n_bins=max(config.redshift.n_bins * 2, 6)),
        mass=replace(config.mass, n_bins=max(config.mass.n_bins * 2, 8)),
        sky=replace(config.sky, nside=max(config.sky.nside * 2, 8)),
    )


def evaluate_effective_response_scans(
    config: PrototypeConfig,
    *,
    ext_dataset_path: Path = DEFAULT_EXT_DATASET_PATH,
) -> dict[str, Any]:
    grids = build_grids(config)
    cosmology = build_cosmology_backend(config.cosmology)
    context = load_effective_target_context(ext_dataset_path)
    baseline_result = compute_population_terms(config, grids, cosmology)
    baseline_summary = summarize_population_response(baseline_result)

    beta_values = np.linspace(2.0, 10.0 / 3.0, 7, dtype=float)
    phi_eff_points = phi_eff_track_points(
        baseline_beta=config.population.beta,
        baseline_phi_star=config.population.phi_star,
        context=context,
        delta_values=np.linspace(-1.0, 1.0, 7, dtype=float),
    )
    m_eff_points = m_eff_track_points(
        baseline_phi_star=config.population.phi_star,
        baseline_m_bh_max=config.population.M_BH_max,
        context=context,
        delta_values=np.linspace(-1.0, 1.0, 7, dtype=float),
    )

    scans: dict[str, Any] = {
        "grid": {
            "frequency_bins": int(config.frequency.n_bins),
            "redshift_bins": int(config.redshift.n_bins),
            "mass_bins": int(config.mass.n_bins),
            "sky_nside": int(config.sky.nside),
            "sky_pixels": int(grids.sky.pixel_indices.size),
            "sky_scheme": grids.sky.scheme,
        },
        "baseline": {
            "population": {
                "beta": float(config.population.beta),
                "phi_star": float(config.population.phi_star),
                "M_BH_max": float(config.population.M_BH_max),
            },
            "summary": baseline_summary,
            "diagnostics": {
                "second_moment_per_frequency": np.asarray(
                    baseline_result.diagnostics["second_moment_per_frequency"],
                    dtype=float,
                ).tolist(),
                "fourth_moment_per_frequency": np.asarray(
                    baseline_result.diagnostics["fourth_moment_per_frequency"],
                    dtype=float,
                ).tolist(),
                "effective_source_count_iso_per_frequency": np.asarray(
                    baseline_result.diagnostics["effective_source_count_iso_per_frequency"],
                    dtype=float,
                ).tolist(),
                "dominant_fraction_iso_per_frequency": np.asarray(
                    baseline_result.diagnostics["dominant_fraction_iso_per_frequency"],
                    dtype=float,
                ).tolist(),
            },
        },
        "beta": [],
        "phi_eff": [],
        "m_eff": [],
    }

    for beta in beta_values.tolist():
        candidate = _population_config_with(config, beta=float(beta))
        scans["beta"].append(
            {
                "beta": float(beta),
                "summary": summarize_population_response(compute_population_terms(candidate, grids, cosmology)),
            }
        )

    for point in phi_eff_points:
        candidate = _population_config_with(config, beta=float(point["beta"]), phi_star=float(point["phi_star"]))
        scans["phi_eff"].append(
            {
                **point,
                "summary": summarize_population_response(compute_population_terms(candidate, grids, cosmology)),
            }
        )

    for point in m_eff_points:
        candidate = _population_config_with(
            config,
            phi_star=float(point["phi_star"]),
            M_BH_max=float(point["M_BH_max"]),
        )
        scans["m_eff"].append(
            {
                **point,
                "summary": summarize_population_response(compute_population_terms(candidate, grids, cosmology)),
            }
        )

    return scans


def _endpoint_ratio(scan: list[dict[str, Any]], baseline: dict[str, float], metric: str) -> dict[str, float]:
    denominator = float(baseline[metric])
    if denominator == 0.0:
        denominator = 1.0
    low = float(scan[0]["summary"][metric] / denominator)
    high = float(scan[-1]["summary"][metric] / denominator)
    return {"low": low, "high": high, "delta": high - low}


def summarize_grid_resolution_response(reference: dict[str, Any], high_resolution: dict[str, Any]) -> dict[str, Any]:
    role_specs = {
        "beta": {
            "metric": "high_frequency_fraction",
            "expected_sign": -1.0,
            "reading": "spectral / residence direction",
        },
        "phi_eff": {
            "metric": "integrated_strain_power",
            "expected_sign": 1.0,
            "reading": "compensated normalization-side direction",
        },
        "m_eff": {
            "metric": "bright_source_dominance",
            "expected_sign": 1.0,
            "reading": "mass-loading / bright-source-dominance direction",
        },
    }
    comparisons: dict[str, Any] = {}
    acceptance_flags: list[bool] = []
    for scan_key, spec in role_specs.items():
        metric = spec["metric"]
        ref_ratio = _endpoint_ratio(reference[scan_key], reference["baseline"]["summary"], metric)
        high_ratio = _endpoint_ratio(high_resolution[scan_key], high_resolution["baseline"]["summary"], metric)
        ref_sign = float(np.sign(ref_ratio["delta"]))
        high_sign = float(np.sign(high_ratio["delta"]))
        expected = float(spec["expected_sign"])
        stable = ref_sign == high_sign and high_sign == expected
        acceptance_flags.append(stable)
        comparisons[scan_key] = {
            "metric": metric,
            "physical_reading": spec["reading"],
            "expected_sign": expected,
            "reference_endpoint_ratio": ref_ratio,
            "higher_resolution_endpoint_ratio": high_ratio,
            "reference_sign": ref_sign,
            "higher_resolution_sign": high_sign,
            "passes_sign_stability": bool(stable),
        }
    return {
        "claim": "Forward-only grid-resolution check for the effective manifold response roles.",
        "phi_eff_definition": phi_eff_definition(),
        "reference_grid": reference["grid"],
        "higher_resolution_grid": high_resolution["grid"],
        "comparisons": comparisons,
        "passes_acceptance": bool(all(acceptance_flags)),
        "acceptance_rule": (
            "The response sign for each headline effective coordinate must remain stable "
            "from the reference grid to the higher-resolution grid and match its physical reading."
        ),
    }


def write_grid_resolution_summary(summary: dict[str, Any], output_path: Path) -> None:
    comparisons = summary["comparisons"]
    lines = [
        "# Grid-resolution Forward-response Robustness Summary",
        "",
        "Date: 2026-04-24",
        "",
        "This is a forward-only robustness check.  It does not retrain a posterior, does not use test-set truth errors for calibration, and does not change the headline target set.",
        "",
        "## Scope",
        "",
        "The check asks whether the physical response roles of `beta`, `phi_eff`, and `m_eff` survive a higher-resolution evaluation of the same phenomenological PTA-like SMBHB forward model.",
        "",
        "## Grids",
        "",
        f"- reference grid: `{summary['reference_grid']}`",
        f"- higher-resolution grid: `{summary['higher_resolution_grid']}`",
        "",
        "## Result",
        "",
        f"- acceptance: `{'pass' if summary['passes_acceptance'] else 'fail'}`",
        f"- effective normalization-side direction: `{summary['phi_eff_definition']}`",
        "",
        "## Response-role Checks",
        "",
    ]
    for key in ("beta", "phi_eff", "m_eff"):
        item = comparisons[key]
        ref = item["reference_endpoint_ratio"]
        high = item["higher_resolution_endpoint_ratio"]
        lines.extend(
            [
                f"### `{key}`",
                "",
                f"- physical reading: {item['physical_reading']}",
                f"- tested metric: `{item['metric']}`",
                f"- reference endpoint ratio: low `{ref['low']:.6g}`, high `{ref['high']:.6g}`, delta `{ref['delta']:.6g}`",
                f"- higher-resolution endpoint ratio: low `{high['low']:.6g}`, high `{high['high']:.6g}`, delta `{high['delta']:.6g}`",
                f"- sign-stability: `{'pass' if item['passes_sign_stability'] else 'fail'}`",
                "",
            ]
        )
    lines.extend(
        [
            "## Scientific Reading",
            "",
            "Passing this check does not make the effective manifold simulator-independent.  It supports the narrower claim that the response hierarchy is not an immediate artifact of the original coarse frequency-redshift-mass-sky grid.",
            "",
            "The manuscript claim should therefore remain conditional: current PTA-like observables first open a model-family-conditioned effective manifold spanned by `beta + phi_eff + m_eff`.",
            "",
        ]
    )
    output_path.write_text("\n".join(lines), encoding="utf-8")


def generate_grid_resolution_response_package(
    *,
    config_path: Path = DEFAULT_CONFIG_PATH,
    ext_dataset_path: Path = DEFAULT_EXT_DATASET_PATH,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> dict[str, Any]:
    config = load_config(config_path)
    high_resolution_config = build_higher_resolution_config(config)
    reference = evaluate_effective_response_scans(config, ext_dataset_path=ext_dataset_path)
    high_resolution = evaluate_effective_response_scans(high_resolution_config, ext_dataset_path=ext_dataset_path)
    summary = summarize_grid_resolution_response(reference, high_resolution)
    payload = {
        "baseline_config_path": str(config_path),
        "ext_dataset_path": str(ext_dataset_path),
        "reference_scans": reference,
        "higher_resolution_scans": high_resolution,
        "summary": summary,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "grid_resolution_response_results.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_grid_resolution_summary(summary, output_dir / "grid_resolution_response_summary.md")
    return payload


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _project_phi_direction(
    raw: np.ndarray,
    *,
    phi_weight: float,
    beta_weight: float,
    mean: np.ndarray,
    std: np.ndarray,
) -> np.ndarray:
    beta = raw[:, 0]
    phi = raw[:, 1]
    z_beta = (beta - mean[0]) / std[0]
    z_phi = (phi - mean[1]) / std[1]
    return phi_weight * z_phi + beta_weight * z_beta


def _corr(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 2 or y.size < 2:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def _phi_support_score(
    *,
    benchmark_truth: np.ndarray,
    benchmark_pred: np.ndarray,
    external_truth: np.ndarray,
    external_pred: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    angle_deg: float,
) -> dict[str, float]:
    angle = np.radians(angle_deg)
    phi_weight = float(np.cos(angle))
    beta_weight = float(np.sin(angle))
    b_truth = _project_phi_direction(
        benchmark_truth,
        phi_weight=phi_weight,
        beta_weight=beta_weight,
        mean=mean,
        std=std,
    )
    b_pred = _project_phi_direction(
        benchmark_pred,
        phi_weight=phi_weight,
        beta_weight=beta_weight,
        mean=mean,
        std=std,
    )
    e_truth = _project_phi_direction(
        external_truth,
        phi_weight=phi_weight,
        beta_weight=beta_weight,
        mean=mean,
        std=std,
    )
    e_pred = _project_phi_direction(
        external_pred,
        phi_weight=phi_weight,
        beta_weight=beta_weight,
        mean=mean,
        std=std,
    )
    b_scale = max(float(np.std(b_truth)), 1.0e-12)
    e_scale = max(float(np.std(e_truth)), 1.0e-12)
    benchmark_nmae = float(np.mean(np.abs(b_pred - b_truth)) / b_scale)
    external_nmae = float(np.mean(np.abs(e_pred - e_truth)) / e_scale)
    benchmark_r = _corr(b_truth, b_pred)
    score = external_nmae + 0.5 * benchmark_nmae + 0.1 * (1.0 - benchmark_r)
    return {
        "angle_deg": float(angle_deg),
        "phi_weight": phi_weight,
        "beta_weight": beta_weight,
        "benchmark_nmae": benchmark_nmae,
        "benchmark_r": benchmark_r,
        "external_nmae": external_nmae,
        "score": float(score),
    }


def _select_phi_support_direction(
    *,
    benchmark_truth: np.ndarray,
    benchmark_pred: np.ndarray,
    external_truth: np.ndarray,
    external_pred: np.ndarray,
    support_indices: np.ndarray,
) -> dict[str, Any]:
    support_truth = external_truth[support_indices]
    mean = np.asarray([np.mean(support_truth[:, 0]), np.mean(support_truth[:, 1])], dtype=float)
    std = np.asarray(
        [
            max(float(np.std(support_truth[:, 0])), 1.0e-12),
            max(float(np.std(support_truth[:, 1])), 1.0e-12),
        ],
        dtype=float,
    )
    scores = [
        _phi_support_score(
            benchmark_truth=benchmark_truth,
            benchmark_pred=benchmark_pred,
            external_truth=external_truth[support_indices],
            external_pred=external_pred[support_indices],
            mean=mean,
            std=std,
            angle_deg=float(angle),
        )
        for angle in np.arange(-45.0, 0.1, 1.0, dtype=float)
    ]
    best = min(scores, key=lambda item: item["score"])
    return {"best": best, "context_mean": mean.tolist(), "context_std": std.tolist()}


def summarize_prior_support_sensitivity(
    *,
    recovered_results_path: Path = DEFAULT_RECOVERED_RESULTS_PATH,
    bootstrap_count: int = 128,
    seed: int = 12345,
) -> dict[str, Any]:
    results = _read_json(recovered_results_path)
    benchmark_truth = np.asarray(results["benchmark"]["raw_truth"], dtype=float)
    benchmark_pred = np.asarray(results["benchmark"]["raw_prediction"], dtype=float)
    external_truth = np.asarray(results["external"]["raw_truth"], dtype=float)
    external_pred = np.asarray(results["external"]["raw_posterior_mean"], dtype=float)
    rng = np.random.default_rng(seed)
    n_external = external_truth.shape[0]

    subset_indices: dict[str, np.ndarray] = {
        "all_external": np.arange(n_external, dtype=int),
        "low_beta_half": np.argsort(external_truth[:, 0])[: n_external // 2],
        "high_beta_half": np.argsort(external_truth[:, 0])[n_external // 2 :],
        "low_phi_half": np.argsort(external_truth[:, 1])[: n_external // 2],
        "high_phi_half": np.argsort(external_truth[:, 1])[n_external // 2 :],
    }
    subsets = {
        name: _select_phi_support_direction(
            benchmark_truth=benchmark_truth,
            benchmark_pred=benchmark_pred,
            external_truth=external_truth,
            external_pred=external_pred,
            support_indices=indices,
        )
        for name, indices in subset_indices.items()
    }
    bootstrap_angles: list[float] = []
    bootstrap_best: list[dict[str, Any]] = []
    for _ in range(bootstrap_count):
        indices = rng.integers(0, n_external, size=n_external)
        selected = _select_phi_support_direction(
            benchmark_truth=benchmark_truth,
            benchmark_pred=benchmark_pred,
            external_truth=external_truth,
            external_pred=external_pred,
            support_indices=indices,
        )
        bootstrap_angles.append(float(selected["best"]["angle_deg"]))
        bootstrap_best.append(selected["best"])
    angle_arr = np.asarray(bootstrap_angles, dtype=float)
    stable_fraction = float(np.mean((angle_arr >= -45.0) & (angle_arr <= -35.0)))
    return {
        "claim": "Existing-artifact prior/support sensitivity for the normalization-side effective direction.",
        "source_result_path": str(recovered_results_path),
        "bootstrap_count": int(bootstrap_count),
        "subsets": subsets,
        "bootstrap": {
            "selected_angles_deg": bootstrap_angles,
            "median_angle_deg": float(np.median(angle_arr)),
            "q16_angle_deg": float(np.quantile(angle_arr, 0.16)),
            "q84_angle_deg": float(np.quantile(angle_arr, 0.84)),
            "stable_beta_compensated_fraction": stable_fraction,
        },
        "passes_acceptance": bool(stable_fraction >= 0.80 and subsets["all_external"]["best"]["angle_deg"] <= -35.0),
        "acceptance_rule": (
            "Most bootstrap supports should keep the selected direction near the beta-compensated "
            "normalization-side edge, here operationally angle in [-45, -35] deg."
        ),
    }


def _score_phi_variant(score: dict[str, Any], variant: str) -> float:
    if variant == "current":
        return float(score["total_score"])
    if variant == "benchmark_only":
        return float(score["benchmark_nmae"] + 0.1 * (1.0 - score["benchmark_r"]))
    if variant == "external_nmae_only":
        return float(score["external_nmae"])
    if variant == "coverage_weighted":
        return float(score["external_nmae"] + 2.0 * abs(score["external_coverage_90"] - 0.90) + 0.25 * score["benchmark_nmae"])
    if variant == "z_weighted":
        return float(score["external_mean_abs_z"] + 0.25 * score["benchmark_nmae"])
    raise ValueError(f"Unknown phi score variant: {variant}")


def summarize_effective_direction_score_sensitivity(
    *,
    phi_search_results_path: Path = DEFAULT_PHI_SEARCH_RESULTS_PATH,
    effective_direction_results_path: Path = DEFAULT_EFFECTIVE_DIRECTION_RESULTS_PATH,
) -> dict[str, Any]:
    phi_results = _read_json(phi_search_results_path)
    direction_results = _read_json(effective_direction_results_path)
    admissible = [
        item
        for item in phi_results["scores"]
        if item["phi_weight"] > 0.0 and item["beta_weight"] < 0.0 and item["phi_weight"] >= abs(item["beta_weight"])
    ]
    variants: dict[str, Any] = {}
    for variant in ("current", "benchmark_only", "external_nmae_only", "coverage_weighted", "z_weighted"):
        selected = min(admissible, key=lambda item: _score_phi_variant(item, variant))
        variants[variant] = {
            "selected_angle_deg": float(selected["angle_deg"]),
            "phi_weight": float(selected["phi_weight"]),
            "beta_weight": float(selected["beta_weight"]),
            "score_value": _score_phi_variant(selected, variant),
            "benchmark_r": float(selected["benchmark_r"]),
            "external_coverage_90": float(selected["external_coverage_90"]),
        }
    phi_angles = np.asarray([item["selected_angle_deg"] for item in variants.values()], dtype=float)
    external_inclusive_names = ("current", "external_nmae_only", "coverage_weighted", "z_weighted")
    external_inclusive_angles = np.asarray(
        [variants[name]["selected_angle_deg"] for name in external_inclusive_names],
        dtype=float,
    )

    m_geometry = direction_results["m_eff"]["geometry"]
    m_metrics = direction_results["m_eff"]["directional_scan"]
    m_adopted_angle = float(m_geometry["m_eff_angle_deg"])
    m_baseline_best = float(m_geometry["baseline_best_angle_deg"])
    m_supportfix_best = float(m_geometry["supportfix_best_angle_deg"])
    m_summary = {
        "adopted_angle_deg": m_adopted_angle,
        "baseline_best_angle_deg": m_baseline_best,
        "supportfix_best_angle_deg": m_supportfix_best,
        "distance_to_baseline_best_deg": abs(m_adopted_angle - m_baseline_best),
        "distance_to_supportfix_best_deg": abs(m_adopted_angle - m_supportfix_best),
        "adopted_weights": {"phi_weight": M_EFF_PHI_WEIGHT, "logm_weight": M_EFF_LOGM_WEIGHT},
        "baseline_key_metrics": m_metrics["baseline_key_metrics"],
        "supportfix_key_metrics": m_metrics["supportfix_key_metrics"],
    }
    return {
        "claim": "Existing-artifact effective-coordinate score sensitivity.",
        "source_paths": {
            "phi_search_results": str(phi_search_results_path),
            "effective_direction_results": str(effective_direction_results_path),
        },
        "phi_eff": {
            "variants": variants,
            "selected_angle_range_deg": [float(np.min(phi_angles)), float(np.max(phi_angles))],
            "external_inclusive_angle_range_deg": [
                float(np.min(external_inclusive_angles)),
                float(np.max(external_inclusive_angles)),
            ],
            "benchmark_only_axis_drift": bool(variants["benchmark_only"]["selected_angle_deg"] > -10.0),
            "passes_external_inclusive_stability": bool(
                np.all((external_inclusive_angles >= -45.0) & (external_inclusive_angles <= -35.0))
            ),
            "reading": (
                "External-posterior-inclusive score variants remain at the beta-compensated edge of the "
                "admissible normalization-side sector. The benchmark-only score drifts toward raw phi_star, "
                "showing why the adopted definition must be presented as an externally constrained benchmark "
                "coordinate rather than a unique score-independent optimum. "
                "The adopted -45 deg direction should be read as the fixed edge-of-sector benchmark definition, "
                "not as a universal coordinate."
            ),
        },
        "m_eff": m_summary,
        "passes_acceptance": bool(
            np.all((external_inclusive_angles >= -45.0) & (external_inclusive_angles <= -35.0))
            and abs(m_adopted_angle - m_baseline_best) <= 2.0
            and abs(m_adopted_angle - m_supportfix_best) <= 6.0
        ),
        "qualification": (
            "Qualified pass: the external-posterior-inclusive phi_eff definitions are stable, but benchmark-only "
            "scoring drifts toward the raw phi_star axis. This must remain explicit in manuscript language."
        ),
        "acceptance_rule": (
            "External-posterior-inclusive score changes should keep phi_eff in the beta-compensated "
            "normalization-side sector; m_eff should remain near the best mass-side direction in canonical and "
            "supportfix comparisons."
        ),
    }


def write_prior_support_sensitivity_summary(summary: dict[str, Any], output_path: Path) -> None:
    boot = summary["bootstrap"]
    lines = [
        "# Prior-support and Standardization Sensitivity Summary",
        "",
        "Date: 2026-04-24",
        "",
        "This check uses existing recovered-vs-truth artifacts only.  It does not resample posterior chains, retrain SBI, or use any calibration that would be unavailable for real PTA data.",
        "",
        "## Result",
        "",
        f"- acceptance: `{'pass' if summary['passes_acceptance'] else 'fail'}`",
        f"- bootstrap count: `{summary['bootstrap_count']}`",
        f"- bootstrap median selected angle: `{boot['median_angle_deg']:.2f} deg`",
        f"- bootstrap 16-84 percent range: `{boot['q16_angle_deg']:.2f}` to `{boot['q84_angle_deg']:.2f} deg`",
        f"- stable beta-compensated-sector fraction: `{boot['stable_beta_compensated_fraction']:.3f}`",
        "",
        "## Fixed-support Subsets",
        "",
    ]
    for name, item in summary["subsets"].items():
        best = item["best"]
        lines.append(
            f"- `{name}`: angle `{best['angle_deg']:.2f} deg`, "
            f"phi_weight `{best['phi_weight']:.3f}`, beta_weight `{best['beta_weight']:.3f}`, "
            f"score `{best['score']:.4f}`"
        )
    lines.extend(
        [
            "",
            "## Scientific Reading",
            "",
            "The normalization-side direction remains tied to the beta-compensated sector under these existing-artifact support changes.  This supports using `phi_eff` as a fixed benchmark coordinate, while keeping the manuscript claim conditional on the adopted standardization and prior support.",
            "",
            "This test does not prove prior independence.  It only shows that the current definition is not an immediate artifact of one exact external-support realization.",
            "",
            "## Supporting File",
            "",
            f"- source recovered-vs-truth asset: `{summary['source_result_path']}`",
            "",
        ]
    )
    output_path.write_text("\n".join(lines), encoding="utf-8")


def write_score_sensitivity_summary(summary: dict[str, Any], output_path: Path) -> None:
    lines = [
        "# Effective-direction Score Sensitivity Summary",
        "",
        "Date: 2026-04-24",
        "",
        "This check reuses existing direction-search and mass-side geometry artifacts.  It asks whether the adopted effective directions are stable physical sectors rather than single-score accidents.",
        "",
        "## Result",
        "",
        f"- acceptance: `{'qualified pass' if summary['passes_acceptance'] else 'fail'}`",
        f"- qualification: {summary['qualification']}",
        "",
        "## `phi_eff` Score Variants",
        "",
    ]
    for name, item in summary["phi_eff"]["variants"].items():
        lines.append(
            f"- `{name}`: angle `{item['selected_angle_deg']:.2f} deg`, "
            f"phi_weight `{item['phi_weight']:.3f}`, beta_weight `{item['beta_weight']:.3f}`, "
            f"coverage_90 `{item['external_coverage_90']:.3f}`"
        )
    m_eff = summary["m_eff"]
    lines.extend(
        [
            "",
            "## `m_eff` Mass-side Stability",
            "",
            f"- adopted angle: `{m_eff['adopted_angle_deg']:.2f} deg`",
            f"- canonical best angle: `{m_eff['baseline_best_angle_deg']:.2f} deg`",
            f"- supportfix best angle: `{m_eff['supportfix_best_angle_deg']:.2f} deg`",
            f"- adopted weights: `0.250 * z(phi_star) + 0.968 * z(log10(M_BH_max / 1e10 M_sun))`",
            "",
            "## Scientific Reading",
            "",
            summary["phi_eff"]["reading"],
            "",
            "`m_eff` remains close to the best projected mass-side direction and remains strongly aligned with the high-mass loading axis.  Raw `M_BH_max` is therefore still best treated as supplementary: physically meaningful, but not the current headline coordinate.",
            "",
            "## Supporting Files",
            "",
            f"- phi direction search: `{summary['source_paths']['phi_search_results']}`",
            f"- effective-direction basis: `{summary['source_paths']['effective_direction_results']}`",
            "",
        ]
    )
    output_path.write_text("\n".join(lines), encoding="utf-8")


def generate_sensitivity_robustness_packages(
    *,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> dict[str, Any]:
    prior = summarize_prior_support_sensitivity()
    score = summarize_effective_direction_score_sensitivity()
    output_dir.mkdir(parents=True, exist_ok=True)
    prior_results = output_dir / "prior_support_sensitivity_results.json"
    prior_summary = output_dir / "prior_support_sensitivity_summary.md"
    score_results = output_dir / "effective_direction_score_sensitivity_results.json"
    score_summary = output_dir / "effective_direction_score_sensitivity_summary.md"
    prior_results.write_text(json.dumps(prior, ensure_ascii=False, indent=2), encoding="utf-8")
    score_results.write_text(json.dumps(score, ensure_ascii=False, indent=2), encoding="utf-8")
    write_prior_support_sensitivity_summary(prior, prior_summary)
    write_score_sensitivity_summary(score, score_summary)
    return {"prior_support": prior, "score_sensitivity": score}


def build_kernel_perturbation_configs(config: PrototypeConfig) -> dict[str, PrototypeConfig]:
    population = config.population
    return {
        "reference": config,
        "scatter_boost_off": _population_config_with(config, epsilon0=0.0),
        "scatter_boost_high": _population_config_with(config, epsilon0=population.epsilon0 * 2.0),
        "redshift_evolution_shallow": _population_config_with(config, gamma=population.gamma * 0.5),
        "redshift_evolution_steep": _population_config_with(config, gamma=population.gamma * 1.5),
        "turnover_low": _population_config_with(config, merger_rate_turnover_z=population.merger_rate_turnover_z * 0.75),
        "turnover_high": _population_config_with(config, merger_rate_turnover_z=population.merger_rate_turnover_z * 1.5),
        "high_mass_cutoff_low": _population_config_with(config, M_BH_max=population.M_BH_max * 0.8),
        "high_mass_cutoff_high": _population_config_with(config, M_BH_max=population.M_BH_max * 1.2),
        "chirp_mass_scale_low": _population_config_with(config, chirp_mass_fraction=population.chirp_mass_fraction * 0.9),
        "chirp_mass_scale_high": _population_config_with(config, chirp_mass_fraction=population.chirp_mass_fraction * 1.1),
    }


def _response_role_summary(scans: dict[str, Any]) -> dict[str, Any]:
    role_specs = {
        "beta": {
            "metric": "high_frequency_fraction",
            "expected_sign": -1.0,
            "reading": "spectral / residence direction",
        },
        "phi_eff": {
            "metric": "integrated_strain_power",
            "expected_sign": 1.0,
            "reading": "compensated normalization-side direction",
        },
        "m_eff": {
            "metric": "bright_source_dominance",
            "expected_sign": 1.0,
            "reading": "mass-loading / bright-source-dominance direction",
        },
    }
    roles: dict[str, Any] = {}
    for key, spec in role_specs.items():
        ratio = _endpoint_ratio(scans[key], scans["baseline"]["summary"], spec["metric"])
        sign = float(np.sign(ratio["delta"]))
        roles[key] = {
            "metric": spec["metric"],
            "physical_reading": spec["reading"],
            "endpoint_ratio": ratio,
            "expected_sign": spec["expected_sign"],
            "observed_sign": sign,
            "passes_sign": bool(sign == spec["expected_sign"]),
        }
    baseline_diagnostics = scans["baseline"]["diagnostics"]
    second = np.asarray(baseline_diagnostics["second_moment_per_frequency"], dtype=float)
    fourth = np.asarray(baseline_diagnostics["fourth_moment_per_frequency"], dtype=float)
    moments_ok = bool(np.all(np.isfinite(second)) and np.all(np.isfinite(fourth)) and np.sum(second) > 0.0 and np.sum(fourth) > 0.0)
    return {
        "roles": roles,
        "moments_ok": moments_ok,
        "passes_acceptance": bool(moments_ok and all(item["passes_sign"] for item in roles.values())),
        "baseline_summary": scans["baseline"]["summary"],
    }


def summarize_kernel_perturbation_response(
    perturbation_scans: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    summaries = {name: _response_role_summary(scans) for name, scans in perturbation_scans.items()}
    failed = [name for name, item in summaries.items() if not item["passes_acceptance"]]
    return {
        "claim": "Forward-only kernel-physics perturbation check for effective-manifold response roles.",
        "perturbations": summaries,
        "passes_acceptance": len(failed) == 0,
        "failed_perturbations": failed,
        "acceptance_rule": (
            "For each modest one-at-a-time kernel perturbation, beta must keep the expected spectral-response sign, "
            "phi_eff must keep the expected integrated-power response sign, m_eff must keep the expected "
            "bright-source-dominance response sign, and the second/fourth moments must remain finite and positive."
        ),
        "scope": (
            "This is a forward-only stress test of the adopted phenomenological model family. It is not a posterior "
            "robustness proof and does not make the effective manifold simulator-independent."
        ),
    }


def write_kernel_perturbation_summary(summary: dict[str, Any], output_path: Path) -> None:
    lines = [
        "# Kernel-physics Perturbation Robustness Summary",
        "",
        "Date: 2026-04-24",
        "",
        "This is a forward-only robustness check.  It perturbs one phenomenological population-kernel ingredient at a time, does not retrain a posterior, and does not change the headline target set.",
        "",
        "## Result",
        "",
        f"- acceptance: `{'pass' if summary['passes_acceptance'] else 'fail'}`",
        f"- failed perturbations: `{summary['failed_perturbations']}`",
        "",
        "## Perturbation Outcomes",
        "",
    ]
    for name, item in summary["perturbations"].items():
        lines.extend(
            [
                f"### `{name}`",
                "",
                f"- acceptance: `{'pass' if item['passes_acceptance'] else 'fail'}`",
                f"- moments finite and positive: `{'pass' if item['moments_ok'] else 'fail'}`",
            ]
        )
        for role_name in ("beta", "phi_eff", "m_eff"):
            role = item["roles"][role_name]
            ratio = role["endpoint_ratio"]
            lines.append(
                f"- `{role_name}`: {role['physical_reading']}; metric `{role['metric']}`; "
                f"low `{ratio['low']:.6g}`, high `{ratio['high']:.6g}`, delta `{ratio['delta']:.6g}`; "
                f"sign `{'pass' if role['passes_sign'] else 'fail'}`"
            )
        lines.append("")
    lines.extend(
        [
            "## Scientific Reading",
            "",
            "Passing this check supports a limited robustness statement: the qualitative response hierarchy is not restricted to one exact setting of the current phenomenological population kernel.  It does not remove simulator dependence.  The correct manuscript language remains model-family-conditioned.",
            "",
            "The result is strongest for the sign and role ordering of the effective coordinates.  It should not be read as a claim that the numerical response amplitudes, or the fixed effective-coordinate coefficients, are universal.",
            "",
        ]
    )
    output_path.write_text("\n".join(lines), encoding="utf-8")


def generate_kernel_perturbation_package(
    *,
    config_path: Path = DEFAULT_CONFIG_PATH,
    ext_dataset_path: Path = DEFAULT_EXT_DATASET_PATH,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> dict[str, Any]:
    config = load_config(config_path)
    perturbation_configs = build_kernel_perturbation_configs(config)
    scans = {
        name: evaluate_effective_response_scans(variant_config, ext_dataset_path=ext_dataset_path)
        for name, variant_config in perturbation_configs.items()
    }
    summary = summarize_kernel_perturbation_response(scans)
    payload = {
        "baseline_config_path": str(config_path),
        "ext_dataset_path": str(ext_dataset_path),
        "perturbation_values": {
            name: {
                "epsilon0": variant.population.epsilon0,
                "gamma": variant.population.gamma,
                "merger_rate_turnover_z": variant.population.merger_rate_turnover_z,
                "M_BH_max": variant.population.M_BH_max,
                "chirp_mass_fraction": variant.population.chirp_mass_fraction,
            }
            for name, variant in perturbation_configs.items()
        },
        "scans": scans,
        "summary": summary,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "kernel_perturbation_results.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_kernel_perturbation_summary(summary, output_dir / "kernel_perturbation_summary.md")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run forward-only effective-manifold robustness checks.")
    parser.add_argument("--config", type=str, default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--ext-dataset", type=str, default=str(DEFAULT_EXT_DATASET_PATH))
    parser.add_argument("--output-dir", type=str, default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument(
        "--skip-grid",
        action="store_true",
        help="Only regenerate the existing-artifact sensitivity packages.",
    )
    parser.add_argument(
        "--kernel-only",
        action="store_true",
        help="Only run the forward-only kernel-perturbation package.",
    )
    args = parser.parse_args()
    if args.kernel_only:
        generate_kernel_perturbation_package(
            config_path=Path(args.config),
            ext_dataset_path=Path(args.ext_dataset),
            output_dir=Path(args.output_dir),
        )
        return
    if not args.skip_grid:
        generate_grid_resolution_response_package(
            config_path=Path(args.config),
            ext_dataset_path=Path(args.ext_dataset),
            output_dir=Path(args.output_dir),
        )
    generate_sensitivity_robustness_packages(output_dir=Path(args.output_dir))


if __name__ == "__main__":
    main()
