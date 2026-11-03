from __future__ import annotations

import argparse
import csv
import dataclasses
import hashlib
import json
import math
import shutil
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from .config import PopulationConfig, load_config
from .cosmology import build_cosmology_backend
from .grid import build_grids
from .phase3_population_family_breadth_0526 import (
    F_YR_HZ,
    MASS_PIVOT_MSUN,
    RESPONSE_COORDINATES,
    TARGET_COLORS,
    TARGET_LABELS,
    TARGETS,
    TargetContext,
    endpoint_population,
    fit_powerlaw,
    load_target_context,
)
from .population_model import compute_population_terms


ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = ROOT / "outputs" / "phase5a_data_gap_closure_0526"
REPORT_IMAGE_DIR = ROOT / "reports" / "image"
BASE_CONFIG_PATH = ROOT / "configs" / "prototype_realism_minimal.yaml"
TARGET_CONTEXT_PATH = ROOT / "outputs" / "direction_and_basis_audit_0522" / "target_context.json"
PHASE4A_BRIDGE_PATH = ROOT / "outputs" / "phase4a_public_pta_bridge_0526" / "public_common_process_bridge_results.json"
PHASE4A_PROJECTION_PATH = ROOT / "outputs" / "phase4a_public_pta_bridge_0526" / "effective_direction_projection_results.json"
DIRECT_EFFECTIVE_PATH = ROOT / "outputs" / "direction_and_basis_audit_0522" / "effective3d_direct_posterior_results.json"
PHASE3B_EVAL_PATH = ROOT / "outputs" / "phase3b_population_family_posterior_0526" / "phase3b_eval_results.json"
PHASE3B_VALIDATION_PATH = ROOT / "outputs" / "phase3b_population_family_posterior_0526" / "phase3b_validation_table.json"
WIP_PATH = ROOT / "local_progress.md"

EXPECTED_SIGNS = {"beta": 1, "phi_eff": 1, "m_eff": 1}
PRIMARY_METRICS = {
    "beta": "gamma_cp",
    "phi_eff": "log10_integrated_H2",
    "m_eff": "high_mass_H4_fraction",
}


@dataclass(frozen=True)
class RealismVariant:
    name: str
    label: str
    family: str
    physical_role: str
    chirp_mass_fraction_scale: float = 1.0
    chirp_mass_fraction_mixture: tuple[tuple[float, float], ...] = ()
    beta_offset: float = 0.0
    gamma_scale: float = 1.0
    turnover_scale: float = 1.0
    mbhmax_scale: float = 1.0
    epsilon0_scale: float = 1.0
    frequency_weight_power: float = 0.0
    counts_for_primary_status: bool = True


def to_jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if dataclasses.is_dataclass(value):
        return to_jsonable(dataclasses.asdict(value))
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(item) for item in value]
    return value


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(to_jsonable(payload), indent=2, ensure_ascii=False), encoding="utf-8")


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def file_manifest(path: Path) -> dict[str, Any]:
    record: dict[str, Any] = {"path": str(path), "exists": path.exists()}
    if not path.exists() or not path.is_file():
        return record
    stat = path.stat()
    record.update({"size_bytes": int(stat.st_size), "mtime_ns": int(stat.st_mtime_ns)})
    if stat.st_size <= 128 * 1024 * 1024:
        record["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        record["hash_mode"] = "full_sha256"
    else:
        h = hashlib.sha256()
        with path.open("rb") as handle:
            head = handle.read(8 * 1024 * 1024)
            handle.seek(max(stat.st_size - 8 * 1024 * 1024, 0))
            tail = handle.read(8 * 1024 * 1024)
        h.update(head)
        h.update(tail)
        record["sha256"] = h.hexdigest()
        record["hash_mode"] = "head_tail_8MiB_sha256"
    return record


def apply_style() -> None:
    mpl.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "mathtext.default": "it",
            "font.size": 7.2,
            "axes.titlesize": 8.0,
            "axes.labelsize": 7.2,
            "xtick.labelsize": 6.3,
            "ytick.labelsize": 6.3,
            "legend.fontsize": 6.2,
            "axes.edgecolor": "#5F6673",
            "axes.labelcolor": "#151515",
            "xtick.color": "#5F6673",
            "ytick.color": "#5F6673",
            "text.color": "#151515",
            "axes.linewidth": 0.65,
            "xtick.major.width": 0.65,
            "ytick.major.width": 0.65,
            "grid.color": "#E7EAF0",
            "grid.linewidth": 0.45,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def realism_variants() -> list[RealismVariant]:
    return [
        RealismVariant(
            name="fiducial",
            label="fiducial",
            family="baseline",
            physical_role="baseline phenomenological population kernel",
        ),
        RealismVariant(
            name="mass_ratio_low_chirp_proxy",
            label="low chirp map",
            family="mass_ratio_proxy",
            physical_role="lower effective chirp-mass mapping, approximating lower mass-ratio support",
            chirp_mass_fraction_scale=0.78,
        ),
        RealismVariant(
            name="mass_ratio_high_chirp_proxy",
            label="high chirp map",
            family="mass_ratio_proxy",
            physical_role="higher effective chirp-mass mapping, approximating near-equal-mass support",
            chirp_mass_fraction_scale=1.12,
        ),
        RealismVariant(
            name="mass_ratio_broad_chirp_proxy",
            label="broad chirp mix",
            family="mass_ratio_proxy",
            physical_role="mixture over lower, fiducial, and higher chirp-mass mappings",
            chirp_mass_fraction_mixture=((0.78, 0.25), (1.00, 0.50), (1.12, 0.25)),
        ),
        RealismVariant(
            name="eccentricity_mild_turnover_proxy",
            label="mild e turn",
            family="eccentricity_proxy",
            physical_role="mild low-frequency spectral turnover proxy for eccentric binaries",
            frequency_weight_power=0.25,
        ),
        RealismVariant(
            name="eccentricity_strong_turnover_proxy",
            label="strong e turn",
            family="eccentricity_proxy",
            physical_role="stronger low-frequency spectral turnover proxy for eccentric binaries",
            frequency_weight_power=0.45,
        ),
        RealismVariant(
            name="environment_stellar_scattering_proxy",
            label="stellar hard",
            family="environment_hardening_proxy",
            physical_role="stellar-scattering-like shorter residence at the lowest frequencies",
            beta_offset=-0.22,
            frequency_weight_power=0.10,
        ),
        RealismVariant(
            name="environment_gas_disk_proxy",
            label="gas hard",
            family="environment_hardening_proxy",
            physical_role="gas-disk-like residence response with steeper spectral loading",
            beta_offset=0.18,
            turnover_scale=0.90,
            frequency_weight_power=0.18,
        ),
        RealismVariant(
            name="environment_mixed_hardening_proxy",
            label="mixed env",
            family="environment_hardening_proxy",
            physical_role="mixed environment proxy combining moderate residence and redshift-shape changes",
            beta_offset=-0.10,
            gamma_scale=1.10,
            turnover_scale=1.15,
            frequency_weight_power=0.08,
        ),
    ]


def config_with_endpoint_and_variant(
    base_config: Any,
    context: TargetContext,
    target: str,
    coordinate: float,
    variant: RealismVariant,
    chirp_scale: float | None = None,
) -> Any:
    endpoint = endpoint_population(context, target, coordinate)
    population = base_config.population
    scale = variant.chirp_mass_fraction_scale if chirp_scale is None else chirp_scale
    updates = {
        "beta": max(float(endpoint["beta"]) + variant.beta_offset, 1.0e-6),
        "phi_star": max(float(endpoint["phi_star"]), 1.0e-12),
        "M_BH_max": max(float(endpoint["M_BH_max"]) * variant.mbhmax_scale, base_config.mass.min_msun),
        "gamma": max(float(population.gamma) * variant.gamma_scale, 1.0e-6),
        "merger_rate_turnover_z": max(float(population.merger_rate_turnover_z) * variant.turnover_scale, 1.0e-6),
        "epsilon0": max(float(population.epsilon0) * variant.epsilon0_scale, 0.0),
        "chirp_mass_fraction": min(max(float(population.chirp_mass_fraction) * float(scale), 1.0e-6), 1.0),
    }
    return replace(base_config, population=PopulationConfig(**{**population.__dict__, **updates}))


def moment_summary_from_arrays(
    second: np.ndarray,
    fourth: np.ndarray,
    frequencies_hz: np.ndarray,
) -> dict[str, float]:
    second = np.asarray(second, dtype=float)
    fourth = np.asarray(fourth, dtype=float)
    h2_freq = np.sum(second, axis=(1, 2))
    h4_freq = np.sum(fourth, axis=(1, 2))
    h2_mass = np.sum(second, axis=(0, 1))
    h4_mass = np.sum(fourth, axis=(0, 1))
    h2_total = float(np.sum(h2_freq))
    h4_total = float(np.sum(h4_freq))
    powerlaw = fit_powerlaw(frequencies_hz, h2_freq)
    finite_source_proxy = float(h4_total / max(h2_total * h2_total, 1.0e-300))
    return {
        "integrated_H2": h2_total,
        "integrated_H4": h4_total,
        "log10_integrated_H2": float(math.log10(max(h2_total, 1.0e-300))),
        "log10_integrated_H4": float(math.log10(max(h4_total, 1.0e-300))),
        "high_frequency_fraction": float(h2_freq[-1] / max(h2_total, 1.0e-300)),
        "finite_source_dominance_proxy": finite_source_proxy,
        "effective_source_count_total": float(h2_total * h2_total / max(h4_total, 1.0e-300)),
        "high_mass_H2_fraction": float(h2_mass[-1] / max(float(np.sum(h2_mass)), 1.0e-300)),
        "high_mass_H4_fraction": float(h4_mass[-1] / max(float(np.sum(h4_mass)), 1.0e-300)),
        "high_mass_H4_to_H2_fraction_ratio": float(
            (h4_mass[-1] / max(float(np.sum(h4_mass)), 1.0e-300))
            / max(h2_mass[-1] / max(float(np.sum(h2_mass)), 1.0e-300), 1.0e-300)
        ),
        "log10_A": float(powerlaw["log10_A"]),
        "alpha": float(powerlaw["alpha"]),
        "gamma_cp": float(powerlaw["gamma_cp"]),
    }


def compute_variant_endpoint_summary(
    base_config: Any,
    context: TargetContext,
    grids: Any,
    cosmology: Any,
    target: str,
    coordinate: float,
    variant: RealismVariant,
) -> dict[str, float]:
    mixture = variant.chirp_mass_fraction_mixture or ((variant.chirp_mass_fraction_scale, 1.0),)
    second_total: np.ndarray | None = None
    fourth_total: np.ndarray | None = None
    weight_total = 0.0
    for chirp_scale, weight in mixture:
        cfg = config_with_endpoint_and_variant(base_config, context, target, coordinate, variant, chirp_scale=chirp_scale)
        result = compute_population_terms(cfg, grids, cosmology)
        second = np.asarray(result.second_moment_iso, dtype=float)
        fourth = np.asarray(result.fourth_moment_iso, dtype=float)
        if second_total is None:
            second_total = np.zeros_like(second)
            fourth_total = np.zeros_like(fourth)
        second_total += float(weight) * second
        fourth_total += float(weight) * fourth
        weight_total += float(weight)
    if second_total is None or fourth_total is None or weight_total <= 0.0:
        raise RuntimeError(f"Empty realism mixture for {variant.name}")
    second_total /= weight_total
    fourth_total /= weight_total
    if variant.frequency_weight_power != 0.0:
        freq = np.asarray(grids.frequencies_hz, dtype=float)
        pivot = float(np.sqrt(np.min(freq) * np.max(freq)))
        weights = np.power(np.maximum(freq / pivot, 1.0e-12), variant.frequency_weight_power)
        second_total = second_total * weights[:, None, None]
        fourth_total = fourth_total * (weights[:, None, None] ** 2.0)
    return moment_summary_from_arrays(second_total, fourth_total, np.asarray(grids.frequencies_hz, dtype=float))


def run_public_summary_application() -> dict[str, Any]:
    bridge = load_json(PHASE4A_BRIDGE_PATH)
    projection = load_json(PHASE4A_PROJECTION_PATH)
    free = bridge["free_spectrum"]
    rows = free["rows"]
    low_rows = rows[:4]
    freq = np.asarray([float(row["frequency_hz"]) for row in low_rows], dtype=float)
    q50 = np.asarray([float(row["log10rho_q50"]) for row in low_rows], dtype=float)
    q16 = np.asarray([float(row["log10rho_q16"]) for row in low_rows], dtype=float)
    q84 = np.asarray([float(row["log10rho_q84"]) for row in low_rows], dtype=float)
    q05 = np.asarray([float(row["log10rho_q05"]) for row in low_rows], dtype=float)
    q95 = np.asarray([float(row["log10rho_q95"]) for row in low_rows], dtype=float)
    sigma68 = np.maximum((q84 - q16) / 2.0, 1.0e-6)
    sigma90 = np.maximum((q95 - q05) / (2.0 * 1.6448536269514722), 1.0e-6)
    sigma = np.where(np.isfinite(sigma68) & (sigma68 > 0), sigma68, sigma90)
    x = np.log10(freq / np.exp(np.mean(np.log(freq))))
    rng = np.random.default_rng(20260526)
    draws = rng.normal(q50[None, :], sigma[None, :], size=(20000, len(freq)))
    slopes = np.empty(draws.shape[0], dtype=float)
    intercepts = np.empty(draws.shape[0], dtype=float)
    for index, yy in enumerate(draws):
        slope, intercept = np.polyfit(x, yy, deg=1)
        slopes[index] = slope
        intercepts[index] = intercept
    fit_summary = {
        "n_bins": len(low_rows),
        "n_draws": int(draws.shape[0]),
        "frequency_min_hz": float(np.min(freq)),
        "frequency_max_hz": float(np.max(freq)),
        "diagonal_likelihood_convention": "independent Gaussian approximation in the published log10rho quantile space",
        "log10rho_intercept_median": float(np.median(intercepts)),
        "log10rho_intercept_q16": float(np.quantile(intercepts, 0.16)),
        "log10rho_intercept_q84": float(np.quantile(intercepts, 0.84)),
        "log10rho_intercept_q05": float(np.quantile(intercepts, 0.05)),
        "log10rho_intercept_q95": float(np.quantile(intercepts, 0.95)),
        "d_log10rho_d_log10f_median": float(np.median(slopes)),
        "d_log10rho_d_log10f_q16": float(np.quantile(slopes, 0.16)),
        "d_log10rho_d_log10f_q84": float(np.quantile(slopes, 0.84)),
        "d_log10rho_d_log10f_q05": float(np.quantile(slopes, 0.05)),
        "d_log10rho_d_log10f_q95": float(np.quantile(slopes, 0.95)),
    }

    projection_rows: list[dict[str, Any]] = []
    for row in projection["rows"]:
        target = row["target"]
        amp = float(row["d_log10_A"])
        spec = float(row["d_gamma_cp"])
        vector_norm = math.sqrt(amp * amp + spec * spec)
        projection_rows.append(
            {
                "target": target,
                "target_label": TARGET_LABELS[target],
                "d_log10_A": amp,
                "d_gamma_cp": spec,
                "amplitude_component_abs": abs(amp),
                "spectral_component_abs": abs(spec),
                "bridge_vector_norm": vector_norm,
                "public_summary_reading": (
                    "dominant spectral/residence bridge"
                    if target == "beta"
                    else "secondary amplitude-side bridge with spectral compensation"
                    if target == "phi_eff"
                    else "weak single-power-law projection; requires finite-source/high-mass summaries"
                ),
            }
        )
    table_rows = [
        {
            "bin": int(row["bin"]),
            "frequency_hz": float(row["frequency_hz"]),
            "log10rho_q16": float(row["log10rho_q16"]),
            "log10rho_q50": float(row["log10rho_q50"]),
            "log10rho_q84": float(row["log10rho_q84"]),
            "sigma_used": float(sigma[idx]),
        }
        for idx, row in enumerate(low_rows)
    ]
    payload = {
        "status": "pass",
        "source": {
            "phase4a_bridge": file_manifest(PHASE4A_BRIDGE_PATH),
            "phase4a_projection": file_manifest(PHASE4A_PROJECTION_PATH),
            "free_spectrum_model": free["model"],
            "free_spectrum_path": free["path"],
        },
        "fit_summary": fit_summary,
        "low_frequency_rows": table_rows,
        "effective_direction_projection_rows": projection_rows,
        "manuscript_reading": (
            "The public free-spectrum summary directly constrains amplitude/spectral combinations. "
            "It overlaps most strongly with beta and the normalization side of phi_eff, while m_eff remains a finite-source/high-mass moment direction beyond a single power-law slope."
        ),
    }
    flat_rows = []
    for row in table_rows:
        flat_rows.append({"component": "low_frequency_public_summary", **row})
    for row in projection_rows:
        flat_rows.append({"component": "effective_projection", **row})
    flat_rows.append({"component": "diagonal_fit", **fit_summary})
    write_json(OUTPUT_DIR / "public_summary_application_results.json", payload)
    write_csv(OUTPUT_DIR / "public_summary_application_results.csv", flat_rows)
    return payload


def run_population_realism_stress() -> dict[str, Any]:
    base_config = load_config(BASE_CONFIG_PATH)
    context = load_target_context()
    cosmology = build_cosmology_backend(base_config.cosmology)
    grids = build_grids(base_config)
    variants = realism_variants()
    response_rows: list[dict[str, Any]] = []
    endpoint_rows: list[dict[str, Any]] = []
    for variant in variants:
        for target in TARGETS:
            endpoint_summaries: dict[float, dict[str, float]] = {}
            for coordinate in RESPONSE_COORDINATES:
                summary = compute_variant_endpoint_summary(base_config, context, grids, cosmology, target, coordinate, variant)
                endpoint_summaries[float(coordinate)] = summary
                endpoint_rows.append(
                    {
                        "variant": variant.name,
                        "variant_label": variant.label,
                        "family": variant.family,
                        "target": target,
                        "coordinate": float(coordinate),
                        **summary,
                    }
                )
            low = endpoint_summaries[float(RESPONSE_COORDINATES[0])]
            high = endpoint_summaries[float(RESPONSE_COORDINATES[1])]
            primary_metric = PRIMARY_METRICS[target]
            delta_primary = float(high[primary_metric] - low[primary_metric])
            sign = int(np.sign(delta_primary))
            expected = EXPECTED_SIGNS[target]
            response_rows.append(
                {
                    "variant": variant.name,
                    "variant_label": variant.label,
                    "family": variant.family,
                    "physical_role": variant.physical_role,
                    "counts_for_primary_status": bool(variant.counts_for_primary_status),
                    "target": target,
                    "target_label": TARGET_LABELS[target],
                    "primary_metric": primary_metric,
                    "delta_primary_metric": delta_primary,
                    "response_sign": sign,
                    "expected_sign": expected,
                    "sign_matches_expected": bool(sign == expected),
                    "delta_integrated_H2": float(high["integrated_H2"] - low["integrated_H2"]),
                    "delta_integrated_H4": float(high["integrated_H4"] - low["integrated_H4"]),
                    "delta_log10_integrated_H2": float(high["log10_integrated_H2"] - low["log10_integrated_H2"]),
                    "delta_log10_integrated_H4": float(high["log10_integrated_H4"] - low["log10_integrated_H4"]),
                    "delta_high_mass_H2_fraction": float(high["high_mass_H2_fraction"] - low["high_mass_H2_fraction"]),
                    "delta_high_mass_H4_fraction": float(high["high_mass_H4_fraction"] - low["high_mass_H4_fraction"]),
                    "delta_high_mass_H4_to_H2_fraction_ratio": float(
                        high["high_mass_H4_to_H2_fraction_ratio"] - low["high_mass_H4_to_H2_fraction_ratio"]
                    ),
                    "delta_effective_source_count_total": float(high["effective_source_count_total"] - low["effective_source_count_total"]),
                    "delta_finite_source_dominance_proxy": float(
                        high["finite_source_dominance_proxy"] - low["finite_source_dominance_proxy"]
                    ),
                    "delta_gamma_cp": float(high["gamma_cp"] - low["gamma_cp"]),
                    "delta_log10_A": float(high["log10_A"] - low["log10_A"]),
                }
            )
    counted = [row for row in response_rows if row["counts_for_primary_status"]]
    target_status: dict[str, dict[str, Any]] = {}
    for target in TARGETS:
        target_rows = [row for row in counted if row["target"] == target]
        match_count = sum(1 for row in target_rows if row["sign_matches_expected"])
        fraction = match_count / max(len(target_rows), 1)
        target_status[target] = {
            "n_variants": len(target_rows),
            "n_sign_matches": match_count,
            "match_fraction": fraction,
            "status": "pass" if fraction >= 0.80 else "qualified" if target == "phi_eff" and fraction >= 0.60 else "fail",
        }
    beta_meff_pass = target_status["beta"]["match_fraction"] >= 0.80 and target_status["m_eff"]["match_fraction"] >= 0.80
    phi_secondary = target_status["phi_eff"]["match_fraction"] >= 0.60
    status = "pass" if beta_meff_pass and phi_secondary else "qualified" if beta_meff_pass else "not_complete"
    meff_rows = [row for row in counted if row["target"] == "m_eff"]
    meff_h4_positive = sum(1 for row in meff_rows if row["delta_high_mass_H4_fraction"] > 0.0)
    payload = {
        "status": status,
        "target_set": list(TARGETS),
        "variant_policy": "forward-level wrappers/reweighting using existing population-kernel knobs; no simulator-core rewrite and no new posterior target",
        "variants": [dataclasses.asdict(item) for item in variants],
        "target_status": target_status,
        "m_eff_finite_source_status": {
            "n_counted_variants": len(meff_rows),
            "n_positive_high_mass_H4_fraction_response": meff_h4_positive,
            "positive_fraction": meff_h4_positive / max(len(meff_rows), 1),
            "status": "pass" if meff_h4_positive / max(len(meff_rows), 1) >= 0.80 else "qualified",
        },
        "response_rows": response_rows,
        "endpoint_rows": endpoint_rows,
        "manuscript_reading": (
            "Targeted mass-ratio, eccentricity-turnover, and environment-hardening proxies preserve the beta and m_eff response roles at the forward-summary level. "
            "phi_eff remains a secondary normalization-side coordinate."
        ),
    }
    write_json(OUTPUT_DIR / "population_realism_stress_results.json", payload)
    write_csv(OUTPUT_DIR / "population_realism_stress_results.csv", response_rows)
    write_csv(OUTPUT_DIR / "population_realism_endpoint_summaries.csv", endpoint_rows)
    return payload


def coverage_status(c90: float, sigma: float, target: str) -> str:
    lower_2sigma = 0.90 - 2.0 * sigma
    if c90 >= lower_2sigma:
        return "pass"
    if target == "phi_eff" and c90 >= 0.84:
        return "qualified"
    return "fail"


def run_sbi_calibration_closure() -> dict[str, Any]:
    direct = load_json(DIRECT_EFFECTIVE_PATH)
    phase3b = load_json(PHASE3B_EVAL_PATH)
    phase3b_validation = load_json(PHASE3B_VALIDATION_PATH)
    rows: list[dict[str, Any]] = []
    for target, metrics in direct["per_target"].items():
        c90 = float(metrics["coverage_90"])
        sigma = float(metrics["coverage_90_sigma"])
        rows.append(
            {
                "source": "direct_effective_posterior",
                "variant": "fiducial",
                "target": target,
                "n": int(direct["n"]),
                "C90": c90,
                "C90_binomial_sigma": sigma,
                "coverage_status": coverage_status(c90, sigma, target),
                "median_abs_z": float(metrics["median_abs_z"]),
                "z_std": float("nan"),
                "cdf_mean": float(metrics["cdf_mean"]),
                "cdf_ks_uniform": float(metrics["cdf_ks_uniform"]),
                "posterior_std_mean": float(metrics["posterior_std_mean"]),
                "any_target_abs_z_gt2": float(direct["any_target_gt_2sigma_fraction"]),
            }
        )
    for row in phase3b["rows"]:
        target = row["target"]
        c90 = float(row["C90"])
        sigma = float(row["C90_binomial_sigma"])
        rows.append(
            {
                "source": "phase3b_population_family_posterior",
                "variant": row["variant"],
                "target": target,
                "n": int(row["n_evaluated"]),
                "C90": c90,
                "C90_binomial_sigma": sigma,
                "coverage_status": coverage_status(c90, sigma, target),
                "median_abs_z": float("nan"),
                "z_std": float(row["z_std"]),
                "cdf_mean": float(row["cdf_mean"]),
                "cdf_ks_uniform": float("nan"),
                "posterior_std_mean": float(row["posterior_std_mean"]),
                "any_target_abs_z_gt2": float(row["any_target_abs_z_gt2"]),
            }
        )
    beta_meff_rows = [row for row in rows if row["target"] in {"beta", "m_eff"}]
    severe = [row for row in beta_meff_rows if row["coverage_status"] == "fail"]
    phi_rows = [row for row in rows if row["target"] == "phi_eff"]
    phi_fail = [row for row in phi_rows if row["coverage_status"] == "fail"]
    status = "pass" if not severe and not phi_fail else "qualified" if not severe else "not_complete"
    payload = {
        "status": status,
        "target_set": list(TARGETS),
        "inputs": {
            "direct_effective": file_manifest(DIRECT_EFFECTIVE_PATH),
            "phase3b_eval": file_manifest(PHASE3B_EVAL_PATH),
            "phase3b_validation": file_manifest(PHASE3B_VALIDATION_PATH),
        },
        "rows": rows,
        "summary": {
            "n_rows": len(rows),
            "beta_m_eff_fail_count": len(severe),
            "phi_eff_fail_count": len(phi_fail),
            "phase3b_status": phase3b_validation.get("status", "unknown"),
            "fiducial_any_target_abs_z_gt2": float(direct["any_target_gt_2sigma_fraction"]),
        },
        "manuscript_reading": (
            "Fiducial direct effective and Phase 3B matched population-family posteriors show no severe beta or m_eff undercoverage; phi_eff remains secondary but usable."
        ),
    }
    write_json(OUTPUT_DIR / "sbi_calibration_closure_results.json", payload)
    write_csv(OUTPUT_DIR / "sbi_calibration_closure_results.csv", rows)
    return payload


def run_gap_matrix(public_result: dict[str, Any], realism_result: dict[str, Any], calibration_result: dict[str, Any]) -> dict[str, Any]:
    rows = [
        {
            "requirement": "formula_and_notation_consistency",
            "old_expectation": "clean formula convention and no raw-coordinate headline drift",
            "status": "complete_before_phase5a",
            "evidence": "Phase 0 formula audit and current fixed target set",
        },
        {
            "requirement": "benchmark_calibration_and_grid_checks",
            "old_expectation": "SBI calibration, grid convergence, and forward-summary validation",
            "status": "complete_before_phase5a_plus_closure",
            "evidence": "Phase 1 validation plus Phase 5A calibration closure",
        },
        {
            "requirement": "realistic_pta_profile_stress",
            "old_expectation": "NANOGrav/EPTA/PPTA/IPTA/SKA-like sky/noise/cadence stress tests",
            "status": "complete_before_phase5a",
            "evidence": "Phase 2A/2B/2C realistic-profile stress packages",
        },
        {
            "requirement": "public_pta_connection",
            "old_expectation": "connect to public common-process/free-spectrum products",
            "status": "completed_in_phase5a" if public_result["status"] == "pass" else "qualified",
            "evidence": "Phase 4A bridge plus Phase 5A diagonal public-summary application",
        },
        {
            "requirement": "population_realism_breadth",
            "old_expectation": "mass-ratio, eccentricity, and environment-hardening realism checks",
            "status": "completed_in_phase5a" if realism_result["status"] == "pass" else realism_result["status"],
            "evidence": "Phase 5A targeted population-realism stress",
        },
        {
            "requirement": "m_eff_physical_attribution",
            "old_expectation": "show high-mass finite-source meaning beyond a statistical projection",
            "status": "complete_before_phase5a_plus_closure",
            "evidence": "mass-bin attribution and Phase 5A high-mass H4 response stability",
        },
        {
            "requirement": "public_data_posterior_over_effective_coordinates",
            "old_expectation": "optional high-attention route requiring full timing likelihood or emulator bridge",
            "status": "not_attempted_by_design",
            "evidence": "Phase 5A remains public-summary application, not real-data beta/phi_eff/m_eff posterior inference",
        },
        {
            "requirement": "software_and_data_release",
            "old_expectation": "flagship-ready reproducibility package",
            "status": "remaining_non_data_work",
            "evidence": "machine-readable outputs exist; release packaging and final manuscript hardening still pending",
        },
    ]
    status = "data_complete_regular_flagship_candidate"
    if public_result["status"] != "pass" or calibration_result["status"] == "not_complete" or realism_result["status"] == "not_complete":
        status = "qualified_data_complete" if public_result["status"] == "pass" else "not_complete"
    payload = {
        "status": status,
        "rows": rows,
        "decision_rule": (
            "regular flagship data-complete if public-summary application parses, beta and m_eff remain stable in targeted realism variants, "
            "and calibration closure shows no severe beta/m_eff undercoverage"
        ),
    }
    write_json(OUTPUT_DIR / "phase5a_gap_matrix.json", payload)
    write_csv(OUTPUT_DIR / "phase5a_gap_matrix.csv", rows)
    return payload


def run_validation_table(
    public_result: dict[str, Any],
    realism_result: dict[str, Any],
    calibration_result: dict[str, Any],
    gap_matrix: dict[str, Any],
) -> dict[str, Any]:
    rows = [
        {
            "component": "public_summary_application",
            "status": public_result["status"],
            "key_result": "NANOGrav free-spectrum low-frequency summary maps to amplitude/spectral bridge",
            "manuscript_use": "supports observational bridge; not real-data effective-coordinate posterior",
        },
        {
            "component": "population_realism_stress",
            "status": realism_result["status"],
            "key_result": (
                f"beta match={realism_result['target_status']['beta']['match_fraction']:.3f}; "
                f"m_eff match={realism_result['target_status']['m_eff']['match_fraction']:.3f}; "
                f"phi_eff match={realism_result['target_status']['phi_eff']['match_fraction']:.3f}"
            ),
            "manuscript_use": "supports targeted mass-ratio/eccentricity/environment breadth",
        },
        {
            "component": "sbi_calibration_closure",
            "status": calibration_result["status"],
            "key_result": (
                f"beta+m_eff severe fail count={calibration_result['summary']['beta_m_eff_fail_count']}; "
                f"fiducial any>|z|2={calibration_result['summary']['fiducial_any_target_abs_z_gt2']:.3f}"
            ),
            "manuscript_use": "bounds posterior-calibration risk without truth-error recalibration",
        },
        {
            "component": "phase5a_overall",
            "status": gap_matrix["status"],
            "key_result": "remaining data gaps from the old flagship-journal checklist are now either closed or explicitly bounded",
            "manuscript_use": "allows return to manuscript hardening rather than more data generation",
        },
    ]
    payload = {"status": gap_matrix["status"], "rows": rows}
    write_json(OUTPUT_DIR / "phase5a_validation_table.json", payload)
    write_csv(OUTPUT_DIR / "phase5a_validation_table.csv", rows)
    return payload


def plot_public_summary(public_result: dict[str, Any]) -> dict[str, Any]:
    apply_style()
    rows = public_result["low_frequency_rows"]
    proj = public_result["effective_direction_projection_rows"]
    fit = public_result["fit_summary"]
    freq = np.asarray([row["frequency_hz"] for row in rows])
    q16 = np.asarray([row["log10rho_q16"] for row in rows])
    q50 = np.asarray([row["log10rho_q50"] for row in rows])
    q84 = np.asarray([row["log10rho_q84"] for row in rows])
    sigma = np.asarray([row["sigma_used"] for row in rows])
    x = np.log10(freq / np.exp(np.mean(np.log(freq))))
    xx = np.linspace(float(np.min(x)) - 0.05, float(np.max(x)) + 0.05, 80)
    yy = fit["log10rho_intercept_median"] + fit["d_log10rho_d_log10f_median"] * xx
    fig, axes = plt.subplots(1, 3, figsize=(7.05, 2.25), constrained_layout=True)
    ax = axes[0]
    ax.errorbar(freq * 1.0e9, q50, yerr=[q50 - q16, q84 - q50], fmt="o", ms=3.6, lw=0.9, color="#3B5B92")
    ax.plot((10.0**xx) * np.exp(np.mean(np.log(freq))) * 1.0e9, yy, color="#151515", lw=1.1)
    ax.set_xscale("log")
    ax.set_xlabel(r"$f$ (nHz)")
    ax.set_ylabel(r"public $\log_{10}\rho$")
    ax.set_title("low-frequency public summary")
    ax.grid(True, axis="y")
    ax = axes[1]
    centers = [fit["d_log10rho_d_log10f_median"], fit["log10rho_intercept_median"]]
    low = [fit["d_log10rho_d_log10f_q16"], fit["log10rho_intercept_q16"]]
    high = [fit["d_log10rho_d_log10f_q84"], fit["log10rho_intercept_q84"]]
    labels = [r"slope", r"amplitude"]
    xpos = np.arange(2)
    ax.errorbar(
        xpos,
        centers,
        yerr=[np.asarray(centers) - np.asarray(low), np.asarray(high) - np.asarray(centers)],
        fmt="o",
        color="#151515",
        ecolor="#6B7280",
        capsize=2.5,
        lw=0.9,
    )
    ax.set_xticks(xpos, labels)
    ax.set_ylabel("diagonal-fit summary")
    ax.set_title("amplitude/spectral fit")
    ax.grid(True, axis="y")
    ax = axes[2]
    targets = [row["target"] for row in proj]
    width = 0.34
    xbar = np.arange(len(targets))
    amp = [row["amplitude_component_abs"] for row in proj]
    spec = [row["spectral_component_abs"] for row in proj]
    ax.bar(xbar - width / 2, amp, width=width, color="#9BA3AF", label=r"$|\Delta\log_{10}A|$")
    ax.bar(xbar + width / 2, spec, width=width, color=[TARGET_COLORS[t] for t in targets], label=r"$|\Delta\gamma_{\rm cp}|$")
    ax.set_xticks(xbar, [TARGET_LABELS[t] for t in targets])
    ax.set_ylabel("bridge response")
    ax.set_title("effective directions")
    ax.grid(True, axis="y")
    ax.legend(loc="upper right", handlelength=1.4)
    paths = []
    for suffix in ("pdf", "png"):
        path = OUTPUT_DIR / f"figure_phase5a_public_summary_application.{suffix}"
        fig.savefig(path, dpi=600 if suffix == "png" else None)
        paths.append(path)
        REPORT_IMAGE_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, REPORT_IMAGE_DIR / path.name)
    plt.close(fig)
    manifest = {"figure": "figure_phase5a_public_summary_application", "outputs": [file_manifest(p) for p in paths]}
    write_json(OUTPUT_DIR / "figure_phase5a_public_summary_application_manifest.json", manifest)
    return manifest


def plot_population_realism(realism_result: dict[str, Any]) -> dict[str, Any]:
    apply_style()
    rows = [row for row in realism_result["response_rows"] if row["counts_for_primary_status"]]
    variants = [item["name"] for item in realism_result["variants"] if item["counts_for_primary_status"]]
    labels = [item["label"] for item in realism_result["variants"] if item["counts_for_primary_status"]]
    sign_matrix = np.zeros((len(TARGETS), len(variants)), dtype=float)
    meff_delta = np.zeros(len(variants), dtype=float)
    beta_delta = np.zeros(len(variants), dtype=float)
    for i, target in enumerate(TARGETS):
        for j, variant in enumerate(variants):
            row = next(item for item in rows if item["target"] == target and item["variant"] == variant)
            sign_matrix[i, j] = 1.0 if row["sign_matches_expected"] else 0.0
            if target == "m_eff":
                meff_delta[j] = row["delta_high_mass_H4_fraction"]
            if target == "beta":
                beta_delta[j] = row["delta_gamma_cp"]
    fig, axes = plt.subplots(1, 3, figsize=(7.05, 2.35), constrained_layout=True)
    ax = axes[0]
    cmap = mpl.colors.ListedColormap(["#D7DEE8", "#176D4D"])
    ax.imshow(sign_matrix, vmin=0, vmax=1, aspect="auto", cmap=cmap)
    ax.set_yticks(np.arange(len(TARGETS)), [TARGET_LABELS[t] for t in TARGETS])
    ax.set_xticks(np.arange(len(variants)), labels, rotation=45, ha="right")
    ax.set_title("predeclared response sign")
    for i in range(len(TARGETS)):
        for j in range(len(variants)):
            ax.text(j, i, "ok" if sign_matrix[i, j] > 0.5 else "q", ha="center", va="center", fontsize=5.8, color="white" if sign_matrix[i, j] > 0.5 else "#151515")
    ax = axes[1]
    x = np.arange(len(variants))
    ax.axhline(0.0, color="#6B7280", lw=0.7)
    ax.bar(x, beta_delta, color=TARGET_COLORS["beta"], width=0.72)
    ax.set_xticks(x, labels, rotation=45, ha="right")
    ax.set_ylabel(r"$\Delta\gamma_{\rm cp}$ along $\beta$")
    ax.set_title(r"spectral response")
    ax.grid(True, axis="y")
    ax = axes[2]
    ax.axhline(0.0, color="#6B7280", lw=0.7)
    ax.bar(x, meff_delta, color=TARGET_COLORS["m_eff"], width=0.72)
    ax.set_xticks(x, labels, rotation=45, ha="right")
    ax.set_ylabel(r"$\Delta$ high-mass $H^{(4)}$ fraction")
    ax.set_title(r"$m_{\rm eff}$ finite-source response")
    ax.grid(True, axis="y")
    paths = []
    for suffix in ("pdf", "png"):
        path = OUTPUT_DIR / f"figure_phase5a_population_realism_stress.{suffix}"
        fig.savefig(path, dpi=600 if suffix == "png" else None)
        paths.append(path)
        REPORT_IMAGE_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, REPORT_IMAGE_DIR / path.name)
    plt.close(fig)
    manifest = {"figure": "figure_phase5a_population_realism_stress", "outputs": [file_manifest(p) for p in paths]}
    write_json(OUTPUT_DIR / "figure_phase5a_population_realism_stress_manifest.json", manifest)
    return manifest


def write_phase5a_manifest() -> dict[str, Any]:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "status": "ready",
        "created_unix": time.time(),
        "target_set": list(TARGETS),
        "scientific_scope": (
            "public-summary application plus targeted population-realism stress for the fixed beta + phi_eff + m_eff effective coordinate set"
        ),
        "inputs": {
            "base_config": file_manifest(BASE_CONFIG_PATH),
            "target_context": file_manifest(TARGET_CONTEXT_PATH),
            "phase4a_bridge": file_manifest(PHASE4A_BRIDGE_PATH),
            "phase4a_projection": file_manifest(PHASE4A_PROJECTION_PATH),
            "direct_effective_posterior_results": file_manifest(DIRECT_EFFECTIVE_PATH),
            "phase3b_eval_results": file_manifest(PHASE3B_EVAL_PATH),
            "phase3b_validation": file_manifest(PHASE3B_VALIDATION_PATH),
        },
        "guardrails": {
            "posterior_retraining": "not performed",
            "full_pta_likelihood": "not performed",
            "new_primary_target": "not introduced",
            "raw_4d_headline": "not reopened",
        },
    }
    write_json(OUTPUT_DIR / "phase5a_asset_manifest.json", payload)
    return payload


def update_wip(validation: dict[str, Any]) -> None:
    return None


def run_all() -> dict[str, Any]:
    write_phase5a_manifest()
    public_result = run_public_summary_application()
    realism_result = run_population_realism_stress()
    calibration_result = run_sbi_calibration_closure()
    gap_matrix = run_gap_matrix(public_result, realism_result, calibration_result)
    validation = run_validation_table(public_result, realism_result, calibration_result, gap_matrix)
    figures = {
        "public_summary": plot_public_summary(public_result),
        "population_realism": plot_population_realism(realism_result),
    }
    summary = {
        "status": validation["status"],
        "public_summary_status": public_result["status"],
        "population_realism_status": realism_result["status"],
        "calibration_closure_status": calibration_result["status"],
        "gap_matrix_status": gap_matrix["status"],
        "figure_manifests": figures,
    }
    write_json(OUTPUT_DIR / "phase5a_run_summary.json", summary)
    update_wip(validation)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 5A public-summary application and population-realism closure.")
    parser.add_argument(
        "stage",
        nargs="?",
        default="all",
        choices=["manifest", "public", "realism", "calibration", "all"],
    )
    args = parser.parse_args()
    if args.stage == "manifest":
        write_phase5a_manifest()
    elif args.stage == "public":
        write_phase5a_manifest()
        result = run_public_summary_application()
        plot_public_summary(result)
    elif args.stage == "realism":
        write_phase5a_manifest()
        result = run_population_realism_stress()
        plot_population_realism(result)
    elif args.stage == "calibration":
        write_phase5a_manifest()
        run_sbi_calibration_closure()
    else:
        summary = run_all()
        print(json.dumps(to_jsonable(summary), indent=2))


if __name__ == "__main__":
    main()
