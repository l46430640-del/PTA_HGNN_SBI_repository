from __future__ import annotations

import argparse
import csv
import dataclasses
import hashlib
import json
import math
import shutil
import time
import urllib.error
import urllib.request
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
    FamilyVariant as PosteriorFamilyVariant,
    TargetContext,
    apply_style,
    endpoint_population,
    fit_powerlaw,
    load_target_context,
)
from .population_model import compute_population_terms


ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = ROOT / "outputs" / "phase7b_astrophysical_population_family_upgrade_0526"
PUBLIC_DIR = OUTPUT_DIR / "public_sources"
REPORT_IMAGE_DIR = ROOT / "reports" / "image"
BASE_CONFIG_PATH = ROOT / "configs" / "prototype_realism_minimal.yaml"
TARGET_CONTEXT_PATH = ROOT / "outputs" / "direction_and_basis_audit_0522" / "target_context.json"

TARGETS = ("beta", "phi_eff", "m_eff")
TARGET_LABELS = {"beta": r"$\beta$", "phi_eff": r"$\phi_{\rm eff}$", "m_eff": r"$m_{\rm eff}$"}
TARGET_COLORS = {"beta": "#0072B2", "phi_eff": "#D55E00", "m_eff": "#009E73"}
PRIMARY_RESPONSE_METRICS = {"beta": "gamma_cp", "phi_eff": "log10_integrated_H2", "m_eff": "high_mass_H4_fraction"}
EXPECTED_SIGNS = {"beta": 1, "phi_eff": 1, "m_eff": 1}
F_YR_HZ = 1.0 / (365.25 * 24.0 * 3600.0)
EQUAL_MASS_CHIRP_FRACTION = 2.0 ** (-6.0 / 5.0)
FALLBACK_POSTERIOR_FAMILIES = ("host_relation_scatter_high", "mass_ratio_broad_lowq", "environment_stellar")


@dataclass(frozen=True)
class AstroFamily:
    name: str
    label: str
    category: str
    physical_role: str
    counts_for_status: bool = True
    gamma_scale: float = 1.0
    turnover_scale: float = 1.0
    mbhmax_scale: float = 1.0
    epsilon0_scale: float = 1.0
    beta_offset: float = 0.0
    b_bh_scale: float = 1.0
    chirp_mass_fraction_scale: float = 1.0
    q_min: float | None = None
    q_slope: float = 0.0
    q_name: str | None = None
    eccentricity_turnover_strength: float = 0.0
    environment_turnover_strength: float = 0.0
    turnover_frequency_hz: float = 3.0e-9
    host_scatter_delta_dex: float = 0.0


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
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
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
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def file_manifest(path: Path) -> dict[str, Any]:
    record: dict[str, Any] = {"path": str(path), "exists": path.exists()}
    if not path.exists() or not path.is_file():
        return record
    stat = path.stat()
    record.update({"size_bytes": int(stat.st_size), "mtime_ns": int(stat.st_mtime_ns)})
    h = hashlib.sha256()
    if stat.st_size <= 128 * 1024 * 1024:
        h.update(path.read_bytes())
        record["hash_mode"] = "full_sha256"
    else:
        with path.open("rb") as handle:
            head = handle.read(8 * 1024 * 1024)
            handle.seek(max(stat.st_size - 8 * 1024 * 1024, 0))
            tail = handle.read(8 * 1024 * 1024)
        h.update(head)
        h.update(tail)
        record["hash_mode"] = "head_tail_8MiB_sha256"
    record["sha256"] = h.hexdigest()
    return record


def q_chirp_fraction(q: np.ndarray) -> np.ndarray:
    q = np.clip(np.asarray(q, dtype=float), 1.0e-6, 1.0)
    return np.power(q, 3.0 / 5.0) / np.power(1.0 + q, 6.0 / 5.0)


def q_moment_scales(q_min: float | None, slope: float) -> dict[str, float]:
    if q_min is None:
        return {"q2_scale": 1.0, "q4_scale": 1.0, "effective_chirp_fraction_scale": 1.0}
    q = np.linspace(float(q_min), 1.0, 4096)
    w = np.power(np.clip(q, 1.0e-6, None), float(slope))
    trapezoid = getattr(np, "trapezoid", np.trapz)
    w = w / trapezoid(w, q)
    chirp = q_chirp_fraction(q)
    mean2 = float(trapezoid(w * chirp**2, q))
    mean4 = float(trapezoid(w * chirp**4, q))
    equal2 = EQUAL_MASS_CHIRP_FRACTION**2
    equal4 = EQUAL_MASS_CHIRP_FRACTION**4
    return {
        "q2_scale": mean2 / equal2,
        "q4_scale": mean4 / equal4,
        "effective_chirp_fraction_scale": math.sqrt(max(mean2, 1.0e-30)) / EQUAL_MASS_CHIRP_FRACTION,
    }


def fallback_catalog_rows() -> list[dict[str, Any]]:
    return [
        {
            "source": "NANOGrav 15-year SMBHB population constraints",
            "url": "https://arxiv.org/abs/2306.16220",
            "role": "observational population-model comparison anchor",
            "quantity": "observed low-frequency GWB shape and SMBHB population-model motivation",
            "value": "used qualitatively for family selection",
        },
        {
            "source": "IllustrisTNG public group catalog field specification",
            "url": "https://www.tng-project.org/data/docs/specifications/",
            "role": "host/BH mass catalog-field anchor",
            "quantity": "Subhalo stellar mass and BH mass fields",
            "value": "API subset attempted; literature proxy used when compact data are unavailable",
        },
        {
            "source": "literature-calibrated proxy table",
            "url": "local fallback",
            "role": "compact host/BH distribution proxy",
            "quantity": "log10_MBH_median, log10_MBH_p95, host_scatter_dex",
            "value": "8.7, 10.0, 0.35",
        },
    ]


def download_url(url: str, destination: Path, timeout: int = 45) -> dict[str, Any]:
    record: dict[str, Any] = {"url": url, "path": str(destination), "status": "pending"}
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "PTA-SBI-HGNN Phase7B/1.0"})
        with urllib.request.urlopen(request, timeout=timeout) as response:
            size = response.headers.get("Content-Length")
            if size is not None and int(size) > 2 * 1024**3:
                record.update({"status": "skipped_too_large", "content_length": int(size)})
                return record
            data = response.read()
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(data)
        record.update({"status": "downloaded", "size_bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()})
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        record.update({"status": "failed", "error": repr(exc)})
    return record


def stage_audit() -> dict[str, Any]:
    payload = {
        "status": "ready",
        "target_set": list(TARGETS),
        "scientific_question": "astrophysically anchored population-family breadth of beta + phi_eff + m_eff",
        "inputs": {
            "base_config": file_manifest(BASE_CONFIG_PATH),
            "target_context": file_manifest(TARGET_CONTEXT_PATH),
        },
        "environment_policy": {
            "forward_residual_generation": "WSL route required for healpy",
            "posterior_training": "Windows CUDA preferred, WSL allowed",
            "large_public_files": "record availability; do not automatically download files above 2 GB",
        },
    }
    write_json(OUTPUT_DIR / "phase7b_asset_manifest.json", payload)
    return payload


def stage_download() -> dict[str, Any]:
    sources = [
        (
            "nanograv15_smbhb_arxiv",
            "https://arxiv.org/abs/2306.16220",
            PUBLIC_DIR / "nanograv15_smbhb_constraints_arxiv.html",
        ),
        (
            "illustris_specs",
            "https://www.illustris-project.org/data/docs/specifications/",
            PUBLIC_DIR / "illustris_data_specs.html",
        ),
        (
            "tng_specs",
            "https://www.tng-project.org/data/docs/specifications/",
            PUBLIC_DIR / "tng_data_specs.html",
        ),
        (
            "tng_api_subhalo_probe",
            "https://www.tng-project.org/api/TNG100-1/snapshots/99/subhalos/?limit=100&order_by=-mass_stars",
            PUBLIC_DIR / "tng100_snapshot99_subhalo_probe.json",
        ),
    ]
    records = []
    for name, url, path in sources:
        record = download_url(url, path)
        record["name"] = name
        records.append(record)
    fallback_path = PUBLIC_DIR / "phase7b_literature_proxy_table.csv"
    write_csv(fallback_path, fallback_catalog_rows())
    payload = {
        "status": "complete",
        "records": records,
        "fallback_proxy_table": file_manifest(fallback_path),
    }
    write_json(OUTPUT_DIR / "phase7b_public_catalog_manifest.json", payload)
    return payload


def parse_tng_probe(path: Path) -> dict[str, Any] | None:
    if not path.exists() or path.stat().st_size == 0:
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(payload, dict) or "results" not in payload:
        return None
    results = payload.get("results")
    if not isinstance(results, list) or not results:
        return None
    return {"n_records": len(results), "raw_keys": sorted(results[0].keys())[:32], "status": "api_listing_parsed"}


def stage_catalog() -> dict[str, Any]:
    tng_probe = parse_tng_probe(PUBLIC_DIR / "tng100_snapshot99_subhalo_probe.json")
    fallback_rows = fallback_catalog_rows()
    host_anchor = {
        "status": "literature_proxy",
        "log10_mbh_median": 8.7,
        "log10_mbh_p95": 10.0,
        "host_scatter_dex": 0.35,
        "catalog_mbhmax_scale": 1.0,
        "tng_probe": tng_probe,
    }
    if tng_probe is not None:
        host_anchor["status"] = "public_api_metadata_plus_literature_proxy"
    rows = list(fallback_rows)
    rows.append({"source": "phase7b_catalog_summary", "url": "", "role": "computed anchor", "quantity": "status", "value": host_anchor["status"]})
    write_csv(OUTPUT_DIR / "phase7b_catalog_anchor_summary.csv", rows)
    payload = {"status": "complete", "host_anchor": host_anchor, "rows": rows}
    write_json(OUTPUT_DIR / "phase7b_catalog_anchor_summary.json", payload)
    return payload


def astro_families(catalog: dict[str, Any] | None = None) -> list[AstroFamily]:
    anchor = (catalog or {}).get("host_anchor", {})
    catalog_scale = float(anchor.get("catalog_mbhmax_scale", 1.0))
    return [
        AstroFamily("fiducial_catalog_matched", "fiducial catalog", "baseline", "fiducial kernel with catalog/table normalization anchor", mbhmax_scale=catalog_scale),
        AstroFamily("host_relation_scatter_low", "host scatter low", "host_relation", "lower SMBH-host scatter and softer high-mass tail", mbhmax_scale=0.88 * catalog_scale, epsilon0_scale=0.70, host_scatter_delta_dex=-0.15),
        AstroFamily("host_relation_scatter_high", "host scatter high", "host_relation", "higher SMBH-host scatter and heavier high-mass tail", mbhmax_scale=1.22 * catalog_scale, epsilon0_scale=1.45, host_scatter_delta_dex=0.20),
        AstroFamily("mass_ratio_broad_lowq", "broad low-q", "mass_ratio", "broad mass-ratio population with extra low-q support", q_min=0.05, q_slope=-0.55, q_name="lowq"),
        AstroFamily("mass_ratio_broad_highq", "broad high-q", "mass_ratio", "mass-ratio population weighted toward near-equal masses", q_min=0.25, q_slope=1.00, q_name="highq"),
        AstroFamily("eccentricity_turnover_mild", "mild eccentric", "eccentricity", "mild low-frequency spectral turnover proxy", beta_offset=-0.10, eccentricity_turnover_strength=0.25),
        AstroFamily("eccentricity_turnover_strong", "strong eccentric", "eccentricity", "stronger low-frequency spectral turnover proxy", beta_offset=-0.22, eccentricity_turnover_strength=0.55),
        AstroFamily("environment_stellar", "stellar hardening", "environment", "stellar-scattering-like residence response", beta_offset=-0.15, environment_turnover_strength=0.25),
        AstroFamily("environment_gas", "gas hardening", "environment", "gas-disk-like steeper residence response", beta_offset=0.18, environment_turnover_strength=-0.15),
        AstroFamily("environment_gw", "GW driven", "environment", "GW-driven residence reference", beta_offset=0.0),
        AstroFamily("environment_mixed", "mixed environment", "environment", "mixed environment response with redshift-shape change", beta_offset=0.06, gamma_scale=1.10, turnover_scale=0.92, environment_turnover_strength=0.10),
        AstroFamily("redshift_delay_short", "short delay", "redshift_delay", "short merger-delay proxy with broader high-z support", gamma_scale=0.80, turnover_scale=1.25),
        AstroFamily("redshift_delay_long", "long delay", "redshift_delay", "long merger-delay proxy with lower high-z support", gamma_scale=1.25, turnover_scale=0.78),
    ]


def config_with_family(base_config: Any, family: AstroFamily, context: TargetContext, target: str, coordinate: float) -> Any:
    endpoint = endpoint_population(context, target, coordinate)
    population = base_config.population
    q_scales = q_moment_scales(family.q_min, family.q_slope)
    updates = {
        "beta": max(endpoint["beta"] + family.beta_offset, 1.0e-6),
        "phi_star": endpoint["phi_star"],
        "M_BH_max": max(endpoint["M_BH_max"] * family.mbhmax_scale, base_config.mass.min_msun),
        "gamma": max(float(population.gamma) * family.gamma_scale, 1.0e-6),
        "merger_rate_turnover_z": max(float(population.merger_rate_turnover_z) * family.turnover_scale, 1.0e-6),
        "epsilon0": max(float(population.epsilon0) * family.epsilon0_scale, 0.0),
        "chirp_mass_fraction": min(max(float(population.chirp_mass_fraction) * family.chirp_mass_fraction_scale * q_scales["effective_chirp_fraction_scale"], 1.0e-6), 1.0),
        "b_BH": max(float(population.b_BH) * family.b_bh_scale, 0.0),
    }
    return replace(base_config, population=PopulationConfig(**{**population.__dict__, **updates}))


def moment_arrays_with_wrappers(result: Any, frequencies_hz: np.ndarray, family: AstroFamily) -> tuple[np.ndarray, np.ndarray]:
    second = np.asarray(result.second_moment_iso, dtype=float).copy()
    fourth = np.asarray(result.fourth_moment_iso, dtype=float).copy()
    q_scales = q_moment_scales(family.q_min, family.q_slope)
    second *= q_scales["q2_scale"]
    fourth *= q_scales["q4_scale"]
    freq = np.asarray(frequencies_hz, dtype=float)
    turn = np.ones_like(freq)
    if family.eccentricity_turnover_strength != 0.0:
        x = np.power(np.clip(family.turnover_frequency_hz / np.maximum(freq, 1.0e-30), 0.0, 1.0e8), 1.0)
        turn *= 1.0 / (1.0 + family.eccentricity_turnover_strength * x)
    if family.environment_turnover_strength != 0.0:
        x = np.power(np.clip(family.turnover_frequency_hz / np.maximum(freq, 1.0e-30), 0.0, 1.0e8), 0.7)
        if family.environment_turnover_strength > 0.0:
            turn *= 1.0 / (1.0 + family.environment_turnover_strength * x)
        else:
            turn *= 1.0 + abs(family.environment_turnover_strength) / (1.0 + x)
    second *= turn[:, None, None]
    fourth *= np.square(turn)[:, None, None]
    return second, fourth


def summarize_moments(result: Any, frequencies_hz: np.ndarray, family: AstroFamily) -> dict[str, float]:
    second, fourth = moment_arrays_with_wrappers(result, frequencies_hz, family)
    h2_freq = np.sum(second, axis=(1, 2))
    h4_freq = np.sum(fourth, axis=(1, 2))
    h2_mass = np.sum(second, axis=(0, 1))
    h4_mass = np.sum(fourth, axis=(0, 1))
    h2_total = float(np.sum(h2_freq))
    h4_total = float(np.sum(h4_freq))
    dominant_per_frequency = np.max(second, axis=(1, 2)) / np.maximum(h2_freq, 1.0e-300)
    powerlaw = fit_powerlaw(frequencies_hz, h2_freq)
    return {
        "integrated_H2": h2_total,
        "integrated_H4": h4_total,
        "log10_integrated_H2": float(math.log10(max(h2_total, 1.0e-300))),
        "log10_integrated_H4": float(math.log10(max(h4_total, 1.0e-300))),
        "high_frequency_fraction": float(h2_freq[-1] / max(h2_total, 1.0e-300)),
        "bright_source_dominance": float(np.max(dominant_per_frequency)),
        "effective_source_count_total": float(h2_total * h2_total / max(h4_total, 1.0e-300)),
        "high_mass_H2_fraction": float(h2_mass[-1] / max(float(np.sum(h2_mass)), 1.0e-300)),
        "high_mass_H4_fraction": float(h4_mass[-1] / max(float(np.sum(h4_mass)), 1.0e-300)),
        "high_mass_H4_to_H2_fraction_ratio": float((h4_mass[-1] / max(float(np.sum(h4_mass)), 1.0e-300)) / max(h2_mass[-1] / max(float(np.sum(h2_mass)), 1.0e-300), 1.0e-300)),
        "expected_counts_total_on_sky": float(np.asarray(result.diagnostics["expected_counts_total_on_sky"], dtype=float)[0]),
        "log10_A": float(powerlaw["log10_A"]),
        "alpha": float(powerlaw["alpha"]),
        "gamma_cp": float(powerlaw["gamma_cp"]),
    }


def stage_family_manifest() -> dict[str, Any]:
    catalog = load_json(OUTPUT_DIR / "phase7b_catalog_anchor_summary.json") if (OUTPUT_DIR / "phase7b_catalog_anchor_summary.json").exists() else {}
    families = astro_families(catalog)
    rows = []
    for family in families:
        row = dataclasses.asdict(family)
        row.update(q_moment_scales(family.q_min, family.q_slope))
        rows.append(row)
    payload = {"status": "complete", "target_set": list(TARGETS), "families": rows}
    write_json(OUTPUT_DIR / "phase7b_family_manifest.json", payload)
    write_csv(OUTPUT_DIR / "phase7b_family_manifest.csv", rows)
    return payload


def stage_forward() -> dict[str, Any]:
    catalog = load_json(OUTPUT_DIR / "phase7b_catalog_anchor_summary.json") if (OUTPUT_DIR / "phase7b_catalog_anchor_summary.json").exists() else {}
    families = astro_families(catalog)
    base_config = load_config(BASE_CONFIG_PATH)
    context = load_target_context()
    grids = build_grids(base_config)
    cosmology = build_cosmology_backend(base_config.cosmology)
    endpoint_rows: list[dict[str, Any]] = []
    response_rows: list[dict[str, Any]] = []
    for family in families:
        by_target: dict[str, dict[float, dict[str, float]]] = {}
        for target in TARGETS:
            by_target[target] = {}
            for coordinate in (-1.0, 1.0):
                config = config_with_family(base_config, family, context, target, coordinate)
                result = compute_population_terms(config, grids, cosmology)
                summary = summarize_moments(result, grids.frequencies_hz, family)
                by_target[target][coordinate] = summary
                endpoint_rows.append(
                    {
                        "family": family.name,
                        "label": family.label,
                        "category": family.category,
                        "target": target,
                        "coordinate": coordinate,
                        "physical_role": family.physical_role,
                        **summary,
                    }
                )
        for target in TARGETS:
            metric = PRIMARY_RESPONSE_METRICS[target]
            low = by_target[target][-1.0][metric]
            high = by_target[target][1.0][metric]
            delta = float(high - low)
            stable = int(np.sign(delta) == EXPECTED_SIGNS[target])
            response_rows.append(
                {
                    "family": family.name,
                    "label": family.label,
                    "category": family.category,
                    "counts_for_status": bool(family.counts_for_status),
                    "target": target,
                    "target_label": TARGET_LABELS[target],
                    "primary_metric": metric,
                    "response_delta": delta,
                    "expected_sign": EXPECTED_SIGNS[target],
                    "observed_sign": int(np.sign(delta)),
                    "sign_stable": bool(stable),
                    "low_value": low,
                    "high_value": high,
                }
            )
    counted = [row for row in response_rows if row["counts_for_status"]]
    status_by_target = {}
    for target in TARGETS:
        rows = [row for row in counted if row["target"] == target]
        stable_count = int(sum(bool(row["sign_stable"]) for row in rows))
        threshold = math.ceil((0.70 if target == "phi_eff" else 0.80) * len(rows))
        status_by_target[target] = {
            "stable_count": stable_count,
            "n_families": len(rows),
            "threshold": threshold,
            "passes": stable_count >= threshold,
        }
    status = "pass" if status_by_target["beta"]["passes"] and status_by_target["m_eff"]["passes"] else "downgrade"
    payload = {
        "status": status,
        "target_set": list(TARGETS),
        "status_by_target": status_by_target,
        "endpoint_rows": endpoint_rows,
        "response_rows": response_rows,
    }
    write_json(OUTPUT_DIR / "phase7b_forward_results.json", payload)
    write_csv(OUTPUT_DIR / "phase7b_forward_results.csv", endpoint_rows)
    write_csv(OUTPUT_DIR / "phase7b_response_summary.csv", response_rows)
    return payload


def endpoint_for_plane(context: TargetContext, plane: str, angle_deg: float, coordinate: float) -> dict[str, float]:
    angle = math.radians(angle_deg)
    if plane == "phi":
        z_phi = math.cos(angle) * coordinate
        z_beta = math.sin(angle) * coordinate
        z_ell = 0.0
    elif plane == "mass":
        z_phi = math.cos(angle) * coordinate
        z_beta = 0.0
        z_ell = math.sin(angle) * coordinate
    else:
        raise ValueError(plane)
    return {
        "beta": float(context.beta_mean + context.beta_std * z_beta),
        "phi_star": max(float(context.phi_mean + context.phi_std * z_phi), 1.0e-9),
        "M_BH_max": float(10.0 ** (context.ell_m_mean + context.ell_m_std * z_ell) * 1.0e10),
    }


def config_with_endpoint_and_family(base_config: Any, family: AstroFamily, endpoint: dict[str, float]) -> Any:
    population = base_config.population
    q_scales = q_moment_scales(family.q_min, family.q_slope)
    updates = {
        "beta": max(endpoint["beta"] + family.beta_offset, 1.0e-6),
        "phi_star": endpoint["phi_star"],
        "M_BH_max": max(endpoint["M_BH_max"] * family.mbhmax_scale, base_config.mass.min_msun),
        "gamma": max(float(population.gamma) * family.gamma_scale, 1.0e-6),
        "merger_rate_turnover_z": max(float(population.merger_rate_turnover_z) * family.turnover_scale, 1.0e-6),
        "epsilon0": max(float(population.epsilon0) * family.epsilon0_scale, 0.0),
        "chirp_mass_fraction": min(max(float(population.chirp_mass_fraction) * family.chirp_mass_fraction_scale * q_scales["effective_chirp_fraction_scale"], 1.0e-6), 1.0),
        "b_BH": max(float(population.b_BH) * family.b_bh_scale, 0.0),
    }
    return replace(base_config, population=PopulationConfig(**{**population.__dict__, **updates}))


def stage_direction_stability() -> dict[str, Any]:
    catalog = load_json(OUTPUT_DIR / "phase7b_catalog_anchor_summary.json") if (OUTPUT_DIR / "phase7b_catalog_anchor_summary.json").exists() else {}
    families = astro_families(catalog)
    base_config = load_config(BASE_CONFIG_PATH)
    context = load_target_context()
    grids = build_grids(base_config)
    cosmology = build_cosmology_backend(base_config.cosmology)
    rows: list[dict[str, Any]] = []
    for family in families:
        for plane, angles, metric, fixed_angle in (
            ("phi", np.linspace(-45.0, -1.0, 45), "log10_integrated_H2", -45.0),
            ("mass", np.linspace(50.0, 89.0, 40), "high_mass_H4_fraction", math.degrees(math.atan2(0.983, 0.181))),
        ):
            best: dict[str, Any] | None = None
            fixed_score = float("nan")
            for angle in angles:
                values = []
                for coordinate in (-1.0, 1.0):
                    endpoint = endpoint_for_plane(context, plane, float(angle), coordinate)
                    config = config_with_endpoint_and_family(base_config, family, endpoint)
                    result = compute_population_terms(config, grids, cosmology)
                    values.append(summarize_moments(result, grids.frequencies_hz, family)[metric])
                score = float(values[1] - values[0])
                if abs(float(angle) - fixed_angle) < 0.51:
                    fixed_score = score
                if best is None or score > float(best["score"]):
                    best = {"angle_deg": float(angle), "score": score}
            if best is None:
                continue
            rows.append(
                {
                    "family": family.name,
                    "category": family.category,
                    "plane": plane,
                    "metric": metric,
                    "fixed_angle_deg": fixed_angle,
                    "best_angle_deg": best["angle_deg"],
                    "angle_drift_deg": float(best["angle_deg"] - fixed_angle),
                    "best_score": best["score"],
                    "fixed_score": fixed_score,
                }
            )
    payload = {"status": "complete", "rows": rows, "definition_policy": "fixed manuscript coordinates; scans document stability only"}
    write_json(OUTPUT_DIR / "phase7b_direction_stability.json", payload)
    write_csv(OUTPUT_DIR / "phase7b_direction_stability.csv", rows)
    return payload


def stage_select() -> dict[str, Any]:
    forward = load_json(OUTPUT_DIR / "phase7b_forward_results.json")
    rows = [row for row in forward["response_rows"] if row.get("sign_stable") and row.get("counts_for_status")]
    families_by_name = {family.name: family for family in astro_families(load_json(OUTPUT_DIR / "phase7b_catalog_anchor_summary.json") if (OUTPUT_DIR / "phase7b_catalog_anchor_summary.json").exists() else {})}
    selected: list[str] = []
    groups = [
        ("host_or_mass", {"host_relation", "baseline", "redshift_delay"}, "m_eff"),
        ("q_or_eccentricity", {"mass_ratio", "eccentricity"}, "m_eff"),
        ("environment", {"environment"}, "beta"),
    ]
    for _, categories, target in groups:
        candidates = [row for row in rows if row["category"] in categories and row["target"] == target]
        candidates.sort(key=lambda row: abs(float(row["response_delta"])), reverse=True)
        if candidates:
            selected.append(str(candidates[0]["family"]))
    if len(selected) != 3 or len(set(selected)) != 3:
        selected = list(FALLBACK_POSTERIOR_FAMILIES)
    selected = [name for name in selected if name in families_by_name]
    payload = {
        "status": "complete" if len(selected) == 3 else "fallback_incomplete",
        "selected_families": selected,
        "fallback_families": list(FALLBACK_POSTERIOR_FAMILIES),
        "selection_policy": "strongest stable host/mass-tail, q/eccentricity, and environment families",
        "posterior_variant_parameters": [dataclasses.asdict(to_posterior_variant(families_by_name[name])) for name in selected],
    }
    write_json(OUTPUT_DIR / "phase7b_posterior_selection_manifest.json", payload)
    return payload


def to_posterior_variant(family: AstroFamily) -> PosteriorFamilyVariant:
    q_scales = q_moment_scales(family.q_min, family.q_slope)
    return PosteriorFamilyVariant(
        name=family.name,
        label=family.label,
        physical_role=family.physical_role,
        gamma_scale=family.gamma_scale,
        turnover_scale=family.turnover_scale,
        mbhmax_scale=family.mbhmax_scale,
        epsilon0_scale=family.epsilon0_scale,
        chirp_mass_fraction_scale=family.chirp_mass_fraction_scale * q_scales["effective_chirp_fraction_scale"],
        beta_offset=family.beta_offset,
        b_bh_scale=family.b_bh_scale,
        counts_for_primary_family_status=family.counts_for_status,
    )


def selected_posterior_variants() -> list[PosteriorFamilyVariant]:
    catalog = load_json(OUTPUT_DIR / "phase7b_catalog_anchor_summary.json") if (OUTPUT_DIR / "phase7b_catalog_anchor_summary.json").exists() else {}
    by_name = {family.name: family for family in astro_families(catalog)}
    selection_path = OUTPUT_DIR / "phase7b_posterior_selection_manifest.json"
    names = list(FALLBACK_POSTERIOR_FAMILIES)
    if selection_path.exists():
        payload = load_json(selection_path)
        names = [str(name) for name in payload.get("selected_families", names)]
    return [to_posterior_variant(by_name[name]) for name in names if name in by_name]


def configure_phase3b_reuse() -> Any:
    from . import phase3b_population_family_posterior_0526 as p3b

    p3b.OUTPUT_DIR = OUTPUT_DIR
    p3b.CONFIG_DIR = OUTPUT_DIR / "variant_configs"
    p3b.RAW_DATASET_DIR = OUTPUT_DIR / "raw_datasets"
    p3b.ADAPTED_DIR = OUTPUT_DIR / "adapted"
    p3b.TARGET_CONTEXT_DIR = OUTPUT_DIR / "target_contexts"
    p3b.POSTERIOR_DIR = OUTPUT_DIR / "posteriors"
    p3b.REPORT_IMAGE_DIR = REPORT_IMAGE_DIR
    p3b.selected_variants = selected_posterior_variants  # type: ignore[assignment]
    return p3b


def alias_posterior_outputs() -> dict[str, Any]:
    aliases = {}
    pairs = [
        ("phase3b_eval_results.json", "phase7b_posterior_eval_results.json"),
        ("phase3b_eval_results.csv", "phase7b_posterior_eval_results.csv"),
        ("phase3b_eval_summary.csv", "phase7b_posterior_eval_summary.csv"),
        ("phase3b_validation_table.json", "phase7b_posterior_validation_table.json"),
        ("phase3b_validation_table.csv", "phase7b_posterior_validation_table.csv"),
        ("phase3b_dataset_manifest.json", "phase7b_dataset_manifest.json"),
        ("phase3b_adapted_dataset_manifest.json", "phase7b_adapted_dataset_manifest.json"),
        ("phase3b_training_manifest.json", "phase7b_training_manifest.json"),
        ("phase3b_target_context_manifest.json", "phase7b_target_context_manifest.json"),
    ]
    for source_name, target_name in pairs:
        source = OUTPUT_DIR / source_name
        target = OUTPUT_DIR / target_name
        if source.exists():
            shutil.copyfile(source, target)
            aliases[target_name] = file_manifest(target)
    for ext in ("pdf", "png"):
        source = OUTPUT_DIR / f"figure_phase3b_population_family_posterior.{ext}"
        target = OUTPUT_DIR / f"figure_phase7b_posterior_breadth.{ext}"
        report_target = REPORT_IMAGE_DIR / target.name
        if source.exists():
            shutil.copyfile(source, target)
            REPORT_IMAGE_DIR.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, report_target)
            aliases[target.name] = file_manifest(target)
            aliases[f"reports/image/{target.name}"] = file_manifest(report_target)
    return aliases


def stage_data(train_samples: int, external_samples: int) -> dict[str, Any]:
    p3b = configure_phase3b_reuse()
    result = p3b.generate_datasets(train_samples=train_samples, external_samples=external_samples)
    aliases = alias_posterior_outputs()
    return {"status": result.get("status", "complete"), "phase3b_reuse_result": result, "aliases": aliases}


def stage_adapt() -> dict[str, Any]:
    p3b = configure_phase3b_reuse()
    result = p3b.adapt_and_enrich_datasets()
    aliases = alias_posterior_outputs()
    return {"status": result.get("status", "complete"), "phase3b_reuse_result": result, "aliases": aliases}


def stage_train(device: str, epochs: int, posterior_samples: int, selection_seeds: int, max_test_evaluations: int) -> dict[str, Any]:
    p3b = configure_phase3b_reuse()
    result = p3b.train_posteriors(
        device=device,
        epochs=epochs,
        posterior_samples=posterior_samples,
        selection_seeds=selection_seeds,
        max_test_evaluations=max_test_evaluations,
    )
    aliases = alias_posterior_outputs()
    return {"status": result.get("status", "complete"), "phase3b_reuse_result": result, "aliases": aliases}


def stage_eval(device: str, posterior_samples: int, max_external_evaluations: int) -> dict[str, Any]:
    p3b = configure_phase3b_reuse()
    result = p3b.evaluate_posteriors(device=device, posterior_samples=posterior_samples, max_evaluations=max_external_evaluations)
    aliases = alias_posterior_outputs()
    return {"status": result.get("status", "complete"), "phase3b_reuse_result": result, "aliases": aliases}


def plot_forward_matrix() -> dict[str, Any]:
    forward_path = OUTPUT_DIR / "phase7b_forward_results.json"
    if not forward_path.exists():
        return {"status": "missing_forward"}
    forward = load_json(forward_path)
    rows = [row for row in forward["response_rows"] if row.get("counts_for_status")]
    families = list(dict.fromkeys(str(row["family"]) for row in rows))
    matrix = np.zeros((len(TARGETS), len(families)))
    for i, target in enumerate(TARGETS):
        for j, family in enumerate(families):
            match = [row for row in rows if row["target"] == target and row["family"] == family]
            matrix[i, j] = 1.0 if match and match[0].get("sign_stable") else 0.0
    apply_style()
    fig, ax = plt.subplots(figsize=(7.05, 2.55), constrained_layout=True)
    ax.imshow(matrix, aspect="auto", cmap=mpl.colors.ListedColormap(["#D9D9D9", "#2E8B57"]), vmin=0, vmax=1)
    ax.set_yticks(np.arange(len(TARGETS)), [TARGET_LABELS[target] for target in TARGETS])
    ax.set_xticks(np.arange(len(families)), [name.replace("_", "\n") for name in families], rotation=0)
    ax.set_title("catalog-anchored population-family response stability")
    for i in range(len(TARGETS)):
        for j in range(len(families)):
            ax.text(j, i, "stable" if matrix[i, j] > 0 else "check", ha="center", va="center", fontsize=5.8, color="white" if matrix[i, j] > 0 else "#333333")
    pdf = OUTPUT_DIR / "figure_phase7b_population_family_matrix.pdf"
    png = OUTPUT_DIR / "figure_phase7b_population_family_matrix.png"
    fig.savefig(pdf, bbox_inches="tight", facecolor="white")
    fig.savefig(png, bbox_inches="tight", dpi=600, facecolor="white")
    plt.close(fig)
    REPORT_IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(pdf, REPORT_IMAGE_DIR / pdf.name)
    shutil.copyfile(png, REPORT_IMAGE_DIR / png.name)
    return {"status": "complete", "pdf": str(pdf), "png": str(png), "report_pdf": str(REPORT_IMAGE_DIR / pdf.name)}


def plot_meff_anchor() -> dict[str, Any]:
    forward_path = OUTPUT_DIR / "phase7b_forward_results.json"
    if not forward_path.exists():
        return {"status": "missing_forward"}
    rows = [row for row in load_json(forward_path)["endpoint_rows"] if row["target"] == "m_eff" and float(row["coordinate"]) == 1.0]
    rows = [row for row in rows if row["category"] in {"host_relation", "mass_ratio", "eccentricity", "environment", "redshift_delay", "baseline"}]
    short_labels = {
        "fiducial_catalog_matched": "fiducial",
        "host_relation_scatter_low": "host scatter low",
        "host_relation_scatter_high": "host scatter high",
        "mass_ratio_broad_lowq": "broad low-q",
        "mass_ratio_broad_highq": "broad high-q",
        "eccentricity_turnover_mild": "eccentric mild",
        "eccentricity_turnover_strong": "eccentric strong",
        "environment_stellar": "stellar env.",
        "environment_gas": "gas env.",
        "environment_gw": "GW env.",
        "environment_mixed": "mixed env.",
        "redshift_delay_short": "short delay",
        "redshift_delay_long": "long delay",
    }
    labels = [short_labels.get(str(row["family"]), str(row["family"]).replace("_", " ")) for row in rows]
    h4 = np.asarray([float(row["high_mass_H4_fraction"]) for row in rows])
    neff = np.asarray([float(row["effective_source_count_total"]) for row in rows])
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(7.05, 4.6), constrained_layout=True, sharey=True)
    y = np.arange(len(rows))
    axes[0].barh(y, h4, color=TARGET_COLORS["m_eff"])
    axes[0].set_xlabel(r"high-mass $H^{(4)}$ fraction")
    axes[0].set_title(r"$m_{\rm eff}$ high endpoint")
    axes[1].barh(y, np.log10(np.maximum(neff, 1.0e-300)), color="#777777")
    axes[1].set_xlabel(r"$\log_{10}N_{\rm eff}$ proxy")
    axes[1].set_title("finite-source participation")
    axes[0].set_yticks(y, labels)
    axes[1].tick_params(labelleft=False)
    for ax in axes:
        ax.invert_yaxis()
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="x", alpha=0.45)
    pdf = OUTPUT_DIR / "figure_phase7b_meff_finite_source_catalog_anchor.pdf"
    png = OUTPUT_DIR / "figure_phase7b_meff_finite_source_catalog_anchor.png"
    fig.savefig(pdf, bbox_inches="tight", facecolor="white")
    fig.savefig(png, bbox_inches="tight", dpi=600, facecolor="white")
    plt.close(fig)
    REPORT_IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(pdf, REPORT_IMAGE_DIR / pdf.name)
    shutil.copyfile(png, REPORT_IMAGE_DIR / png.name)
    return {"status": "complete", "pdf": str(pdf), "png": str(png), "report_pdf": str(REPORT_IMAGE_DIR / pdf.name)}


def stage_figures() -> dict[str, Any]:
    manifests = {"matrix": plot_forward_matrix(), "meff": plot_meff_anchor()}
    p3b = configure_phase3b_reuse()
    posterior_fig = p3b.plot_phase3b_eval()
    aliases = alias_posterior_outputs()
    manifests["posterior"] = posterior_fig
    manifests["aliases"] = aliases
    write_json(OUTPUT_DIR / "phase7b_figure_manifest.json", manifests)
    return manifests


def classify_phase7b() -> dict[str, Any]:
    forward = load_json(OUTPUT_DIR / "phase7b_forward_results.json") if (OUTPUT_DIR / "phase7b_forward_results.json").exists() else {}
    posterior_validation = load_json(OUTPUT_DIR / "phase7b_posterior_validation_table.json") if (OUTPUT_DIR / "phase7b_posterior_validation_table.json").exists() else {}
    forward_status = str(forward.get("status", "missing"))
    posterior_status = str(posterior_validation.get("status", "missing"))
    if forward_status == "pass" and posterior_status == "strong_pass":
        status = "strong_pass"
    elif forward_status == "pass" and posterior_status in {"qualified_pass", "missing"}:
        status = "forward_pass_posterior_pending" if posterior_status == "missing" else "qualified_pass"
    else:
        status = "needs_review"
    payload = {
        "status": status,
        "forward_status": forward_status,
        "posterior_status": posterior_status,
        "manuscript_reading": "catalog-anchored astrophysical population-family tests strengthen the ApJ/MNRAS/A&A case when beta and m_eff remain stable",
    }
    write_json(OUTPUT_DIR / "phase7b_validation_table.json", payload)
    write_csv(OUTPUT_DIR / "phase7b_validation_table.csv", [{"component": "phase7b_astrophysical_population_family", **payload}])
    return payload


def stage_summary() -> dict[str, Any]:
    validation = classify_phase7b()
    lines = [
        "# Phase 7B astrophysical population-family upgrade",
        "",
        f"- status: {validation['status']}",
        f"- forward status: {validation['forward_status']}",
        f"- posterior status: {validation['posterior_status']}",
        "- target set: beta, phi_eff, m_eff",
        "- coordinate policy: fixed manuscript definitions; direction scans are stability evidence.",
        "- public anchors: NANOGrav 15-year SMBHB population paper and Illustris/TNG public catalog field sources with compact fallback table.",
    ]
    path = OUTPUT_DIR / "phase7b_population_family_upgrade_summary.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"status": "complete", "summary_path": str(path), "validation": validation}


def stage_wip_update() -> dict[str, Any]:
    return None


def device_cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 7B astrophysical population-family upgrade.")
    parser.add_argument("--stage", choices=("audit", "download", "catalog", "family", "forward", "direction", "select", "data", "adapt", "train", "eval", "figures", "summary", "wip", "all"), default="audit")
    parser.add_argument("--train-samples", type=int, default=2048)
    parser.add_argument("--external-samples", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--posterior-samples", type=int, default=256)
    parser.add_argument("--selection-seeds", type=int, default=1)
    parser.add_argument("--max-test-evaluations", type=int, default=256)
    parser.add_argument("--max-external-evaluations", type=int, default=256)
    parser.add_argument("--device", default="cuda" if device_cuda_available() else "cpu")
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.stage in ("audit", "all"):
        stage_audit()
    if args.stage in ("download", "all"):
        stage_download()
    if args.stage in ("catalog", "all"):
        stage_catalog()
    if args.stage in ("family", "all"):
        stage_family_manifest()
    if args.stage in ("forward", "all"):
        stage_forward()
    if args.stage in ("direction", "all"):
        stage_direction_stability()
    if args.stage in ("select", "all"):
        stage_select()
    if args.stage in ("data", "all"):
        stage_data(train_samples=int(args.train_samples), external_samples=int(args.external_samples))
    if args.stage in ("adapt", "all"):
        stage_adapt()
    if args.stage in ("train", "all"):
        stage_train(
            device=str(args.device),
            epochs=int(args.epochs),
            posterior_samples=int(args.posterior_samples),
            selection_seeds=int(args.selection_seeds),
            max_test_evaluations=int(args.max_test_evaluations),
        )
    if args.stage in ("eval", "all"):
        stage_eval(device=str(args.device), posterior_samples=int(args.posterior_samples), max_external_evaluations=int(args.max_external_evaluations))
    if args.stage in ("figures", "all"):
        stage_figures()
    if args.stage in ("summary", "all"):
        stage_summary()
    if args.stage in ("wip", "all"):
        stage_wip_update()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
