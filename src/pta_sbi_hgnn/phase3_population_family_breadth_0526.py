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
import yaml

from .config import PopulationConfig, load_config
from .cosmology import build_cosmology_backend
from .grid import build_grids
from .population_model import compute_population_terms


ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = ROOT / "outputs" / "phase3_population_family_breadth_0526"
REPORT_IMAGE_DIR = ROOT / "reports" / "image"
BASE_CONFIG_PATH = ROOT / "configs" / "prototype_realism_minimal.yaml"
TARGET_CONTEXT_PATH = ROOT / "outputs" / "direction_and_basis_audit_0522" / "target_context.json"

TARGETS = ("beta", "phi_eff", "m_eff")
TARGET_LABELS = {
    "beta": r"$\beta$",
    "phi_eff": r"$\phi_{\rm eff}$",
    "m_eff": r"$m_{\rm eff}$",
}
TARGET_COLORS = {"beta": "#0072B2", "phi_eff": "#D55E00", "m_eff": "#009E73"}
MASS_PIVOT_MSUN = 1.0e10
SECONDS_PER_YEAR = 365.25 * 24.0 * 3600.0
F_YR_HZ = 1.0 / SECONDS_PER_YEAR
RESPONSE_COORDINATES = (-1.0, 1.0)
EXPECTED_SIGNS = {"beta": 1, "phi_eff": 1, "m_eff": 1}
PRIMARY_RESPONSE_METRICS = {
    "beta": "gamma_cp",
    "phi_eff": "integrated_H2",
    "m_eff": "high_mass_H4_fraction",
}
VECTOR_METRICS = (
    "log10_integrated_H2",
    "high_frequency_fraction",
    "bright_source_dominance",
    "high_mass_H4_fraction",
    "log10_integrated_H4",
    "gamma_cp",
)


@dataclass(frozen=True)
class TargetContext:
    beta_mean: float
    beta_std: float
    phi_mean: float
    phi_std: float
    ell_m_mean: float
    ell_m_std: float
    phi_eff_beta_weight: float
    phi_eff_phi_weight: float
    m_eff_phi_weight: float
    m_eff_ell_m_weight: float


@dataclass(frozen=True)
class FamilyVariant:
    name: str
    label: str
    physical_role: str
    gamma_scale: float = 1.0
    turnover_scale: float = 1.0
    mbhmax_scale: float = 1.0
    epsilon0_scale: float = 1.0
    chirp_mass_fraction_scale: float = 1.0
    beta_offset: float = 0.0
    b_bh_scale: float = 1.0
    counts_for_primary_family_status: bool = True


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
    fieldnames = list(rows[0].keys())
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
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "mathtext.fontset": "dejavusans",
            "mathtext.default": "it",
            "font.size": 8.0,
            "axes.titlesize": 8.6,
            "axes.labelsize": 8.0,
            "xtick.labelsize": 7.2,
            "ytick.labelsize": 7.2,
            "legend.fontsize": 7.0,
            "axes.edgecolor": "#596170",
            "axes.labelcolor": "#151515",
            "xtick.color": "#596170",
            "ytick.color": "#596170",
            "text.color": "#151515",
            "axes.linewidth": 0.65,
            "xtick.major.width": 0.65,
            "ytick.major.width": 0.65,
            "xtick.major.size": 2.7,
            "ytick.major.size": 2.7,
            "xtick.minor.size": 1.6,
            "ytick.minor.size": 1.6,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.minor.visible": True,
            "ytick.minor.visible": True,
            "grid.color": "#E8EBF0",
            "grid.linewidth": 0.45,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def load_target_context() -> TargetContext:
    payload = load_json(TARGET_CONTEXT_PATH)
    return TargetContext(
        beta_mean=float(payload["beta_mean"]),
        beta_std=float(payload["beta_std"]),
        phi_mean=float(payload["phi_star_mean"]),
        phi_std=float(payload["phi_star_std"]),
        ell_m_mean=float(payload["ell_M_mean"]),
        ell_m_std=float(payload["ell_M_std"]),
        phi_eff_beta_weight=float(payload["phi_eff_weights"]["beta"]),
        phi_eff_phi_weight=float(payload["phi_eff_weights"]["phi_star"]),
        m_eff_phi_weight=float(payload["m_eff_weights"]["phi_star"]),
        m_eff_ell_m_weight=float(payload["m_eff_weights"]["ell_M"]),
    )


def family_variants() -> list[FamilyVariant]:
    return [
        FamilyVariant("fiducial", "fiducial", "baseline phenomenological kernel"),
        FamilyVariant(
            "redshift_shallow",
            "redshift shallow",
            "slower redshift suppression / broader high-z support",
            gamma_scale=0.70,
            turnover_scale=1.35,
        ),
        FamilyVariant(
            "redshift_steep",
            "redshift steep",
            "faster redshift suppression / lower high-z weight",
            gamma_scale=1.35,
            turnover_scale=0.75,
        ),
        FamilyVariant(
            "mass_tail_soft",
            "mass tail soft",
            "softer high-mass cutoff and weaker scatter boost",
            mbhmax_scale=0.80,
            epsilon0_scale=0.80,
        ),
        FamilyVariant(
            "mass_tail_heavy",
            "mass tail heavy",
            "heavier high-mass cutoff and stronger scatter boost",
            mbhmax_scale=1.25,
            epsilon0_scale=1.30,
        ),
        FamilyVariant(
            "chirp_mass_fraction_low",
            "chirp mass low",
            "lower chirp-mass mapping proxy",
            chirp_mass_fraction_scale=0.85,
        ),
        FamilyVariant(
            "chirp_mass_fraction_high",
            "chirp mass high",
            "higher chirp-mass mapping proxy",
            chirp_mass_fraction_scale=1.15,
        ),
        FamilyVariant(
            "residence_soft",
            "residence soft",
            "shallower residence-time environmental response",
            beta_offset=-0.18,
        ),
        FamilyVariant(
            "residence_hard",
            "residence hard",
            "steeper residence-time environmental response",
            beta_offset=0.18,
        ),
        FamilyVariant(
            "angular_bias_low",
            "angular bias low",
            "lower LSS angular-bias amplitude; forward population moments unchanged except manifest",
            b_bh_scale=0.50,
            counts_for_primary_family_status=False,
        ),
        FamilyVariant(
            "angular_bias_high",
            "angular bias high",
            "higher LSS angular-bias amplitude; forward population moments unchanged except manifest",
            b_bh_scale=1.50,
            counts_for_primary_family_status=False,
        ),
    ]


def endpoint_population(context: TargetContext, target: str, coordinate: float) -> dict[str, float]:
    z_beta = 0.0
    z_phi = 0.0
    z_ell = 0.0
    if target == "beta":
        z_beta = float(coordinate)
    elif target == "phi_eff":
        z_beta = context.phi_eff_beta_weight * float(coordinate)
        z_phi = context.phi_eff_phi_weight * float(coordinate)
    elif target == "m_eff":
        z_phi = context.m_eff_phi_weight * float(coordinate)
        z_ell = context.m_eff_ell_m_weight * float(coordinate)
    else:
        raise ValueError(f"Unknown target: {target}")
    beta = context.beta_mean + context.beta_std * z_beta
    phi = context.phi_mean + context.phi_std * z_phi
    ell_m = context.ell_m_mean + context.ell_m_std * z_ell
    return {
        "beta": float(beta),
        "phi_star": max(float(phi), 1.0e-9),
        "M_BH_max": float((10.0**ell_m) * MASS_PIVOT_MSUN),
    }


def config_with_variant_and_endpoint(base_config: Any, variant: FamilyVariant, context: TargetContext, target: str, coordinate: float) -> Any:
    endpoint = endpoint_population(context, target, coordinate)
    population = base_config.population
    updates = {
        "beta": max(endpoint["beta"] + variant.beta_offset, 1.0e-6),
        "phi_star": endpoint["phi_star"],
        "M_BH_max": max(endpoint["M_BH_max"] * variant.mbhmax_scale, base_config.mass.min_msun),
        "gamma": max(float(population.gamma) * variant.gamma_scale, 1.0e-6),
        "merger_rate_turnover_z": max(float(population.merger_rate_turnover_z) * variant.turnover_scale, 1.0e-6),
        "epsilon0": max(float(population.epsilon0) * variant.epsilon0_scale, 0.0),
        "chirp_mass_fraction": min(max(float(population.chirp_mass_fraction) * variant.chirp_mass_fraction_scale, 1.0e-6), 1.0),
        "b_BH": max(float(population.b_BH) * variant.b_bh_scale, 0.0),
    }
    new_population = PopulationConfig(**{**population.__dict__, **updates})
    return replace(base_config, population=new_population)


def fit_powerlaw(frequencies_hz: np.ndarray, second_moment_per_frequency: np.ndarray) -> dict[str, float]:
    h_c = np.sqrt(np.maximum(np.asarray(second_moment_per_frequency, dtype=float), 0.0))
    freq = np.asarray(frequencies_hz, dtype=float)
    mask = (freq > 0.0) & (h_c > 0.0) & np.isfinite(freq) & np.isfinite(h_c)
    if np.count_nonzero(mask) < 2:
        return {"log10_A": float("nan"), "alpha": float("nan"), "gamma_cp": float("nan")}
    x = np.log(freq[mask] / F_YR_HZ)
    y = np.log(h_c[mask])
    alpha, log_a = np.polyfit(x, y, deg=1)
    return {
        "log10_A": float(log_a / math.log(10.0)),
        "alpha": float(alpha),
        "gamma_cp": float(3.0 - 2.0 * alpha),
    }


def summarize_population_result(result: Any, frequencies_hz: np.ndarray) -> dict[str, float]:
    second = np.asarray(result.second_moment_iso, dtype=float)
    fourth = np.asarray(result.fourth_moment_iso, dtype=float)
    h2_freq = np.sum(second, axis=(1, 2))
    h4_freq = np.sum(fourth, axis=(1, 2))
    h2_mass = np.sum(second, axis=(0, 1))
    h4_mass = np.sum(fourth, axis=(0, 1))
    h2_total = float(np.sum(h2_freq))
    h4_total = float(np.sum(h4_freq))
    powerlaw = fit_powerlaw(frequencies_hz, h2_freq)
    return {
        "integrated_H2": h2_total,
        "integrated_H4": h4_total,
        "log10_integrated_H2": float(math.log10(max(h2_total, 1.0e-300))),
        "log10_integrated_H4": float(math.log10(max(h4_total, 1.0e-300))),
        "high_frequency_fraction": float(h2_freq[-1] / max(h2_total, 1.0e-300)),
        "bright_source_dominance": float(
            np.max(np.asarray(result.diagnostics["dominant_fraction_iso_per_frequency"], dtype=float))
        ),
        "effective_source_count_total": float(h2_total * h2_total / max(h4_total, 1.0e-300)),
        "high_mass_H2_fraction": float(h2_mass[-1] / max(float(np.sum(h2_mass)), 1.0e-300)),
        "high_mass_H4_fraction": float(h4_mass[-1] / max(float(np.sum(h4_mass)), 1.0e-300)),
        "high_mass_H4_to_H2_fraction_ratio": float(
            (h4_mass[-1] / max(float(np.sum(h4_mass)), 1.0e-300))
            / max(h2_mass[-1] / max(float(np.sum(h2_mass)), 1.0e-300), 1.0e-300)
        ),
        "expected_counts_total_on_sky": float(np.asarray(result.diagnostics["expected_counts_total_on_sky"], dtype=float)[0]),
        "log10_A": float(powerlaw["log10_A"]),
        "alpha": float(powerlaw["alpha"]),
        "gamma_cp": float(powerlaw["gamma_cp"]),
    }


def make_asset_manifest() -> dict[str, Any]:
    payload = {
        "status": "ready",
        "scientific_question": "population-family breadth of the beta + phi_eff + m_eff effective information ordering",
        "target_set": list(TARGETS),
        "inputs": {
            "base_config": file_manifest(BASE_CONFIG_PATH),
            "target_context": file_manifest(TARGET_CONTEXT_PATH),
        },
        "execution": {
            "requires_healpy_route": "WSL preferred for forward grid construction; this script only recomputes population moments and does not generate residual datasets.",
            "posterior_retraining": "not executed in Phase 3A",
        },
    }
    write_json(OUTPUT_DIR / "phase3_asset_manifest.json", payload)
    return payload


def write_variant_manifest(base_config: Any) -> dict[str, Any]:
    variants = family_variants()
    rows = [dataclasses.asdict(item) for item in variants]
    payload = {
        "status": "complete",
        "base_config": str(BASE_CONFIG_PATH),
        "target_context": str(TARGET_CONTEXT_PATH),
        "variant_count": len(variants),
        "variant_policy": "controlled perturbations of existing phenomenological population-kernel knobs; no new posterior target",
        "base_population": dataclasses.asdict(base_config.population),
        "variants": rows,
    }
    write_json(OUTPUT_DIR / "phase3_variant_manifest.json", payload)
    write_csv(OUTPUT_DIR / "phase3_variant_manifest.csv", rows)
    snapshot = dataclasses.asdict(base_config)
    (OUTPUT_DIR / "base_config_snapshot.yaml").write_text(yaml.safe_dump(to_jsonable(snapshot), sort_keys=False), encoding="utf-8")
    return payload


def response_vectors(response_rows: list[dict[str, Any]]) -> dict[str, dict[str, np.ndarray]]:
    vectors: dict[str, dict[str, np.ndarray]] = {}
    by_variant_target: dict[tuple[str, str], dict[str, float]] = {}
    for row in response_rows:
        by_variant_target[(row["variant"], row["target"])] = {metric: float(row[f"delta_{metric}"]) for metric in VECTOR_METRICS}
    for variant in sorted({row["variant"] for row in response_rows}):
        vectors[variant] = {}
        raw = np.asarray([[by_variant_target[(variant, target)][metric] for metric in VECTOR_METRICS] for target in TARGETS], dtype=float)
        scales = np.maximum(np.nanmax(np.abs(raw), axis=0), 1.0e-30)
        scaled = raw / scales
        for index, target in enumerate(TARGETS):
            vectors[variant][target] = scaled[index]
    return vectors


def plane_diagnostic_rows(response_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    vectors = response_vectors(response_rows)
    rows: list[dict[str, Any]] = []
    for variant, target_vectors in vectors.items():
        for left, right in (("beta", "phi_eff"), ("beta", "m_eff"), ("phi_eff", "m_eff")):
            distance = float(np.linalg.norm(target_vectors[left] - target_vectors[right]))
            rows.append(
                {
                    "variant": variant,
                    "plane": f"{left}-{right}",
                    "local_response_vector_distance": distance,
                    "metric_basis": ";".join(VECTOR_METRICS),
                }
            )
    return rows


def run_forward_family_breadth() -> dict[str, Any]:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    base_config = load_config(BASE_CONFIG_PATH)
    context = load_target_context()
    grids = build_grids(base_config)
    cosmology = build_cosmology_backend(base_config.cosmology)
    variants = family_variants()
    endpoint_rows: list[dict[str, Any]] = []
    response_rows: list[dict[str, Any]] = []
    t0 = time.time()
    for variant in variants:
        endpoint_summaries: dict[tuple[str, float], dict[str, float]] = {}
        endpoint_populations: dict[tuple[str, float], dict[str, float]] = {}
        for target in TARGETS:
            for coordinate in RESPONSE_COORDINATES:
                config = config_with_variant_and_endpoint(base_config, variant, context, target, coordinate)
                result = compute_population_terms(config, grids, cosmology)
                summary = summarize_population_result(result, grids.frequencies_hz)
                key = (target, float(coordinate))
                endpoint_summaries[key] = summary
                endpoint_populations[key] = dataclasses.asdict(config.population)
                endpoint_rows.append(
                    {
                        "variant": variant.name,
                        "variant_label": variant.label,
                        "target": target,
                        "coordinate": float(coordinate),
                        "physical_role": variant.physical_role,
                        **summary,
                    }
                )
        for target in TARGETS:
            low = endpoint_summaries[(target, -1.0)]
            high = endpoint_summaries[(target, 1.0)]
            metric = PRIMARY_RESPONSE_METRICS[target]
            delta = float(high[metric] - low[metric])
            sign = 1 if delta > 0.0 else (-1 if delta < 0.0 else 0)
            row: dict[str, Any] = {
                "variant": variant.name,
                "variant_label": variant.label,
                "target": target,
                "primary_response_metric": metric,
                "low_value": low[metric],
                "high_value": high[metric],
                "delta": delta,
                "sign": sign,
                "expected_sign": EXPECTED_SIGNS[target],
                "matches_expected": bool(sign == EXPECTED_SIGNS[target]),
                "physical_role": variant.physical_role,
                "counts_for_primary_family_status": bool(variant.counts_for_primary_family_status),
            }
            for item in VECTOR_METRICS:
                row[f"delta_{item}"] = float(high[item] - low[item])
                row[f"low_{item}"] = low[item]
                row[f"high_{item}"] = high[item]
            if low[metric] != 0.0 and np.isfinite(low[metric]):
                row["high_to_low_ratio"] = float(high[metric] / low[metric])
                row["log10_high_to_low_ratio"] = float(math.log10(max(high[metric], 1.0e-300)) - math.log10(max(low[metric], 1.0e-300)))
            else:
                row["high_to_low_ratio"] = float("nan")
                row["log10_high_to_low_ratio"] = float("nan")
            response_rows.append(row)
        write_json(
            OUTPUT_DIR / "phase3_forward_progress.json",
            {
                "completed_variants": sorted({row["variant"] for row in response_rows}),
                "elapsed_seconds": time.time() - t0,
            },
        )

    plane_rows = plane_diagnostic_rows(response_rows)
    target_status: dict[str, Any] = {}
    counted_variants = [variant for variant in variants if variant.counts_for_primary_family_status]
    n_variants = len(counted_variants)
    pass_threshold = math.ceil(0.8 * n_variants)
    for target in TARGETS:
        rows = [row for row in response_rows if row["target"] == target and bool(row["counts_for_primary_family_status"])]
        stable = sum(bool(row["matches_expected"]) for row in rows)
        target_status[target] = {
            "stable_variant_count": stable,
            "n_variants": n_variants,
            "pass_threshold": pass_threshold,
            "passes_80_percent": bool(stable >= pass_threshold),
            "primary_response_metric": PRIMARY_RESPONSE_METRICS[target],
            "status_count_scope": "population-kernel variants only; angular-bias bookkeeping variants are retained separately but not counted",
        }
    status = "pass" if target_status["beta"]["passes_80_percent"] and target_status["m_eff"]["passes_80_percent"] else "qualified"
    payload = {
        "status": status,
        "status_rule": "pass if beta and m_eff primary response signs remain stable in at least 80 percent of population-family variants",
        "status_count_scope": "primary pass/fail excludes angular-bias bookkeeping variants because the population-moment recomputation is sky-mean isotropic",
        "target_set": list(TARGETS),
        "fixed_coordinate_note": "phi_eff and m_eff coefficients are held fixed; this package tests breadth rather than redefining directions.",
        "target_status": target_status,
        "endpoint_rows": endpoint_rows,
        "response_rows": response_rows,
        "plane_rows": plane_rows,
        "runtime_seconds": time.time() - t0,
    }
    write_json(OUTPUT_DIR / "phase3_forward_family_results.json", payload)
    write_csv(OUTPUT_DIR / "phase3_forward_family_endpoints.csv", endpoint_rows)
    write_csv(OUTPUT_DIR / "phase3_response_summary.csv", response_rows)
    write_csv(OUTPUT_DIR / "phase3_plane_diagnostic.csv", plane_rows)
    return payload


def choose_phase3b_variants(forward: dict[str, Any]) -> dict[str, Any]:
    rows = [row for row in forward["response_rows"] if row["variant"] != "fiducial"]
    beta_rows = [row for row in rows if row["target"] == "beta"]
    meff_rows = [row for row in rows if row["target"] == "m_eff"]
    phi_rows = [row for row in rows if row["target"] == "phi_eff"]
    selected: list[str] = []
    if meff_rows:
        selected.append(max(meff_rows, key=lambda row: abs(float(row["log10_high_to_low_ratio"])))["variant"])
    if beta_rows:
        selected.append(max(beta_rows, key=lambda row: abs(float(row["delta_gamma_cp"])))["variant"])
    if phi_rows:
        selected.append(min(phi_rows, key=lambda row: abs(float(row["delta_log10_integrated_H2"])))["variant"])
    deduped = []
    for item in selected:
        if item not in deduped:
            deduped.append(item)
    while len(deduped) < 3:
        for candidate in ("mass_tail_heavy", "redshift_steep", "chirp_mass_fraction_high", "residence_hard"):
            if candidate not in deduped:
                deduped.append(candidate)
                break
    payload = {
        "status": "deferred_extended_run",
        "selected_variants": deduped[:3],
        "selection_rule": "largest m_eff high-mass-H4 response, largest beta gamma_cp response, and weakest phi_eff amplitude response; deduplicated with physics-prior fallbacks",
        "recommended_training": {
            "preferred": {"n_train": 2048, "n_external": 256},
            "fallback": {"n_train": 1024, "n_external": 256},
            "target_names": list(TARGETS),
        },
        "reason_not_run_in_phase3a": "Phase 3A is a forward-level breadth package; limited posterior retraining is reserved for an explicit extended run after inspecting the variant response table.",
    }
    write_json(OUTPUT_DIR / "phase3b_selection_manifest.json", payload)
    return payload


def validation_table(forward: dict[str, Any], phase3b: dict[str, Any]) -> dict[str, Any]:
    beta = forward["target_status"]["beta"]
    phi = forward["target_status"]["phi_eff"]
    meff = forward["target_status"]["m_eff"]
    rows = [
        {
            "component": "forward_family_beta",
            "status": "pass" if beta["passes_80_percent"] else "qualified",
            "key_result": f"{beta['stable_variant_count']}/{beta['n_variants']} variants keep the beta spectral/power-law response sign",
            "manuscript_reading": "beta remains the residence/spectral direction across controlled population-family perturbations",
        },
        {
            "component": "forward_family_m_eff",
            "status": "pass" if meff["passes_80_percent"] else "qualified",
            "key_result": f"{meff['stable_variant_count']}/{meff['n_variants']} variants keep the m_eff high-mass finite-source response sign",
            "manuscript_reading": "m_eff remains the high-mass-loading / finite-source direction",
        },
        {
            "component": "forward_family_phi_eff",
            "status": "pass" if phi["passes_80_percent"] else "qualified",
            "key_result": f"{phi['stable_variant_count']}/{phi['n_variants']} variants keep the phi_eff amplitude-side response sign",
            "manuscript_reading": "phi_eff remains a secondary beta-compensated normalization coordinate",
        },
        {
            "component": "phase3b_posterior_check",
            "status": phase3b["status"],
            "key_result": "selected variants: " + ", ".join(phase3b["selected_variants"]),
            "manuscript_reading": "posterior-level population-family breadth remains the next extended run",
        },
    ]
    overall = "pass" if rows[0]["status"] == "pass" and rows[1]["status"] == "pass" else "qualified"
    payload = {"status": overall, "rows": rows}
    write_json(OUTPUT_DIR / "phase3_validation_table.json", payload)
    write_csv(OUTPUT_DIR / "phase3_validation_table.csv", rows)
    return payload


def plot_phase3(forward: dict[str, Any]) -> dict[str, str]:
    apply_style()
    response_rows = forward["response_rows"]
    variants = [item.name for item in family_variants()]
    variant_labels = [item.label for item in family_variants()]
    matrix = np.zeros((len(TARGETS), len(variants)), dtype=float)
    for row in response_rows:
        i = TARGETS.index(row["target"])
        j = variants.index(row["variant"])
        matrix[i, j] = 1.0 if row["matches_expected"] else -1.0

    meff_log = [
        next(row for row in response_rows if row["variant"] == variant and row["target"] == "m_eff")["log10_high_to_low_ratio"]
        for variant in variants
    ]
    beta_gamma = [
        next(row for row in response_rows if row["variant"] == variant and row["target"] == "beta")["delta_gamma_cp"]
        for variant in variants
    ]
    phi_log_h2 = [
        next(row for row in response_rows if row["variant"] == variant and row["target"] == "phi_eff")["delta_log10_integrated_H2"]
        for variant in variants
    ]

    fig = plt.figure(figsize=(7.1, 3.55))
    grid = fig.add_gridspec(1, 3, width_ratios=[1.35, 1.16, 1.07], wspace=0.48)
    axes = [fig.add_subplot(grid[0, index]) for index in range(3)]

    cmap = mpl.colors.ListedColormap(["#D95F02", "#E9EDF2", "#2F8D5B"])
    norm = mpl.colors.BoundaryNorm([-1.5, -0.5, 0.5, 1.5], cmap.N)
    axes[0].imshow(matrix, aspect="auto", cmap=cmap, norm=norm)
    axes[0].set_yticks(np.arange(len(TARGETS)), [TARGET_LABELS[target] for target in TARGETS])
    axes[0].set_xticks(np.arange(len(variants)), variant_labels, rotation=58, ha="right")
    axes[0].set_xticks(np.arange(-0.5, len(variants), 1.0), minor=True)
    axes[0].set_yticks(np.arange(-0.5, len(TARGETS), 1.0), minor=True)
    axes[0].grid(which="minor", color="white", linewidth=0.9)
    axes[0].tick_params(which="minor", bottom=False, left=False)
    axes[0].set_title("response-sign stability", loc="left", fontweight="bold", pad=3)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            axes[0].text(j, i, "ok" if matrix[i, j] > 0 else "x", ha="center", va="center", fontsize=5.3)

    y = np.arange(len(variants))
    axes[1].barh(y, meff_log, color=TARGET_COLORS["m_eff"], alpha=0.86)
    axes[1].axvline(0.0, color="#596170", lw=0.75)
    axes[1].set_yticks(y, variant_labels)
    axes[1].invert_yaxis()
    axes[1].set_xlabel(r"$\Delta\log_{10} f_{H^{(4)},\,{\rm high}\,M}$")
    axes[1].set_title(r"$m_{\rm eff}$ mass-tail response", loc="left", fontweight="bold", pad=3)
    axes[1].grid(axis="x", alpha=0.65)

    axes[2].plot(beta_gamma, y, marker="o", lw=1.15, color=TARGET_COLORS["beta"], label=r"$\beta$: $\Delta\gamma_{\rm cp}$")
    axes[2].plot(phi_log_h2, y, marker="s", lw=1.0, color=TARGET_COLORS["phi_eff"], label=r"$\phi_{\rm eff}$: $\Delta\log_{10}H^{(2)}$")
    axes[2].axvline(0.0, color="#596170", lw=0.75)
    axes[2].set_yticks(y, [])
    axes[2].invert_yaxis()
    axes[2].set_xlabel("endpoint response")
    axes[2].set_title("spectral/amplitude handles", loc="left", fontweight="bold", pad=3)
    axes[2].legend(loc="upper left", handlelength=1.2)
    axes[2].grid(axis="x", alpha=0.65)
    for axis in axes:
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
    fig.subplots_adjust(left=0.075, right=0.99, bottom=0.30, top=0.88)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    pdf = OUTPUT_DIR / "figure_phase3_population_family_breadth.pdf"
    png = OUTPUT_DIR / "figure_phase3_population_family_breadth.png"
    fig.savefig(pdf, bbox_inches="tight", facecolor="white")
    fig.savefig(png, bbox_inches="tight", facecolor="white", dpi=600)
    plt.close(fig)
    report_pdf = REPORT_IMAGE_DIR / pdf.name
    report_png = REPORT_IMAGE_DIR / png.name
    shutil.copyfile(pdf, report_pdf)
    shutil.copyfile(png, report_png)
    payload = {"output_pdf": str(pdf), "output_png": str(png), "report_pdf": str(report_pdf), "report_png": str(report_png)}
    write_json(OUTPUT_DIR / "phase3_figure_manifest.json", payload)
    return payload


def run_all() -> dict[str, Any]:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    make_asset_manifest()
    base_config = load_config(BASE_CONFIG_PATH)
    write_variant_manifest(base_config)
    forward = run_forward_family_breadth()
    phase3b = choose_phase3b_variants(forward)
    table = validation_table(forward, phase3b)
    figure = plot_phase3(forward)
    payload = {"forward": forward["status"], "validation": table["status"], "phase3b": phase3b["status"], "figure": figure}
    write_json(OUTPUT_DIR / "phase3_run_summary.json", payload)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 3 population-family breadth validation.")
    parser.add_argument("--stage", choices=("all", "manifest", "forward", "table", "figures"), default="all")
    args = parser.parse_args()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.stage == "manifest":
        make_asset_manifest()
        write_variant_manifest(load_config(BASE_CONFIG_PATH))
    elif args.stage == "forward":
        make_asset_manifest()
        write_variant_manifest(load_config(BASE_CONFIG_PATH))
        forward = run_forward_family_breadth()
        phase3b = choose_phase3b_variants(forward)
        validation_table(forward, phase3b)
    elif args.stage == "table":
        forward = load_json(OUTPUT_DIR / "phase3_forward_family_results.json")
        phase3b = load_json(OUTPUT_DIR / "phase3b_selection_manifest.json")
        validation_table(forward, phase3b)
    elif args.stage == "figures":
        forward = load_json(OUTPUT_DIR / "phase3_forward_family_results.json")
        plot_phase3(forward)
    else:
        print(json.dumps(to_jsonable(run_all()), indent=2))


if __name__ == "__main__":
    main()
