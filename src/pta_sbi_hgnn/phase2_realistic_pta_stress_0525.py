from __future__ import annotations

import argparse
import csv
import dataclasses
import hashlib
import json
import math
import shutil
import tempfile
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

from .config import (
    ArrayHeterogeneityConfig,
    CommonModeSystematicsConfig,
    DMNoiseConfig,
    ObservationConfig,
    PulsarConfig,
    RedNoiseConfig,
    WhiteNoiseConfig,
    load_config,
)
from .grid import unit_vector_from_lonlat
from .hgnn_data_adapter import adapt_residual_v1_formal_dataset
from .pipeline import run_pipeline
from .pta_response import hellings_downs_matrix
from .residual_dataset import generate_residual_v1_pilot_dataset


ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = ROOT / "outputs" / "phase2_realistic_pta_stress_0525"
PROFILE_CONFIG_DIR = OUTPUT_DIR / "phase2_profile_configs"
REPORT_IMAGE_DIR = ROOT / "reports" / "image"

BASE_CONFIG_PATH = ROOT / "configs" / "prototype_realism_minimal.yaml"
TARGET_CONTEXT_PATH = ROOT / "outputs" / "direction_and_basis_audit_0522" / "target_context.json"
DIRECT_EFFECTIVE_ARTIFACT_PATH = (
    ROOT
    / "outputs"
    / "direction_and_basis_audit_0522"
    / "effective3d_direct"
    / "effective3d_direct_posterior_artifact.pt"
)

TARGETS = ("beta", "phi_eff", "m_eff")
TARGET_LABELS = {
    "beta": r"$\beta$",
    "phi_eff": r"$\phi_{\rm eff}$",
    "m_eff": r"$m_{\rm eff}$",
}
TARGET_COLORS = {"beta": "#0072B2", "phi_eff": "#D55E00", "m_eff": "#009E73"}
INK = "#151515"
MUTED = "#596170"
GRID = "#E8EBF0"
MASS_PIVOT_MSUN = 1.0e10
FORWARD_RESPONSE_PULSAR_CAP = 32
PROFILE_DEPENDENT_RESPONSE_METRIC = {
    "beta": "background_cross_power_rms",
    "phi_eff": "cross_power_rms",
    "m_eff": "angular_pair_residual_mean",
}


@dataclass(frozen=True)
class ProfileSpec:
    name: str
    n_pulsars: int
    span_years: float
    mean_cadence_days: float
    sigma_toa_seconds: float
    equad_seconds: float
    red_A: float
    red_gamma: float
    dm_A: float
    multi_band_epoch_fraction: float
    lat_shift_deg: float
    lon_shift_deg: float
    cadence_scatter: float
    noise_scatter: float
    source_label: str
    source_urls: tuple[str, ...]
    source_status: str = "deterministic_release_informed_template"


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
            "axes.edgecolor": MUTED,
            "axes.labelcolor": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "text.color": INK,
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
            "grid.color": GRID,
            "grid.linewidth": 0.45,
            "grid.alpha": 1.0,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def save_figure(fig: plt.Figure, stem: str) -> dict[str, str]:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    paths = {"pdf": OUTPUT_DIR / f"{stem}.pdf", "png": OUTPUT_DIR / f"{stem}.png"}
    fig.savefig(paths["pdf"], bbox_inches="tight", facecolor="white")
    fig.savefig(paths["png"], bbox_inches="tight", facecolor="white", dpi=600)
    plt.close(fig)
    copied: dict[str, str] = {}
    for suffix, source in paths.items():
        target = REPORT_IMAGE_DIR / f"{stem}.{suffix}"
        shutil.copyfile(source, target)
        copied[f"report_{suffix}"] = str(target)
    return {"output_pdf": str(paths["pdf"]), "output_png": str(paths["png"]), **copied}


def profile_specs() -> list[ProfileSpec]:
    return [
        ProfileSpec(
            name="nanograv15_like",
            n_pulsars=68,
            span_years=15.0,
            mean_cadence_days=30.0,
            sigma_toa_seconds=3.5e-7,
            equad_seconds=8.0e-8,
            red_A=3.0e-14,
            red_gamma=4.0,
            dm_A=1.2e-14,
            multi_band_epoch_fraction=0.55,
            lat_shift_deg=8.0,
            lon_shift_deg=15.0,
            cadence_scatter=0.32,
            noise_scatter=0.26,
            source_label="NANOGrav 15-year timing release: 68 pulsars, roughly monthly, >15 yr for some pulsars.",
            source_urls=("https://nanograv.org/15yr/Summary/Timing", "https://nanograv.org/science/data"),
        ),
        ProfileSpec(
            name="epta_dr2_like",
            n_pulsars=25,
            span_years=20.0,
            mean_cadence_days=21.0,
            sigma_toa_seconds=2.7e-7,
            equad_seconds=7.0e-8,
            red_A=2.8e-14,
            red_gamma=4.1,
            dm_A=1.0e-14,
            multi_band_epoch_fraction=0.65,
            lat_shift_deg=18.0,
            lon_shift_deg=60.0,
            cadence_scatter=0.38,
            noise_scatter=0.30,
            source_label="EPTA DR2: 25 pulsars, European multi-telescope data, 14--25 yr spans.",
            source_urls=("https://www.epta.eu.org/epta-dr2.html",),
        ),
        ProfileSpec(
            name="ppta_dr3_like",
            n_pulsars=32,
            span_years=18.0,
            mean_cadence_days=21.0,
            sigma_toa_seconds=2.8e-7,
            equad_seconds=7.5e-8,
            red_A=2.5e-14,
            red_gamma=3.9,
            dm_A=1.0e-14,
            multi_band_epoch_fraction=0.72,
            lat_shift_deg=-22.0,
            lon_shift_deg=210.0,
            cadence_scatter=0.30,
            noise_scatter=0.24,
            source_label="PPTA DR3: 32 pulsars observed with Parkes/Murriyang, including UWL-era data.",
            source_urls=("https://arxiv.org/abs/2306.16230", "https://www.cambridge.org/core/journals/publications-of-the-astronomical-society-of-australia/article/parkes-pulsar-timing-array-third-data-release/0871479709CE59FD647EF794AFCF3960"),
        ),
        ProfileSpec(
            name="ipta_dr2_like",
            n_pulsars=65,
            span_years=20.0,
            mean_cadence_days=21.0,
            sigma_toa_seconds=2.3e-7,
            equad_seconds=6.5e-8,
            red_A=3.0e-14,
            red_gamma=4.1,
            dm_A=1.1e-14,
            multi_band_epoch_fraction=0.70,
            lat_shift_deg=0.0,
            lon_shift_deg=120.0,
            cadence_scatter=0.45,
            noise_scatter=0.35,
            source_label="IPTA DR2: 65 MSPs combining regional PTA data.",
            source_urls=("https://academic.oup.com/mnras/article/490/4/4666/5586597", "https://ipta4gw.org/data-release/"),
        ),
        ProfileSpec(
            name="ska_like",
            n_pulsars=96,
            span_years=10.0,
            mean_cadence_days=14.0,
            sigma_toa_seconds=1.2e-7,
            equad_seconds=3.0e-8,
            red_A=1.8e-14,
            red_gamma=3.8,
            dm_A=6.0e-15,
            multi_band_epoch_fraction=0.85,
            lat_shift_deg=-5.0,
            lon_shift_deg=300.0,
            cadence_scatter=0.20,
            noise_scatter=0.20,
            source_label="SKA-like forecast profile: broad-sky, high-quality MSP sample with two-week cadence and 80--230 ns timing bracket.",
            source_urls=("https://www.skao.int/en/science-users/science-working-groups/pulsars",),
        ),
    ]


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


def generate_profile_pulsars(spec: ProfileSpec) -> list[PulsarConfig]:
    golden_angle = math.pi * (3.0 - math.sqrt(5.0))
    pulsars: list[PulsarConfig] = []
    for index in range(spec.n_pulsars):
        z = 1.0 - 2.0 * (index + 0.5) / spec.n_pulsars
        lat = math.degrees(math.asin(np.clip(z, -1.0, 1.0))) + spec.lat_shift_deg
        lat = float(np.clip(lat, -82.0, 82.0))
        lon = (math.degrees(index * golden_angle) + spec.lon_shift_deg) % 360.0
        distance = 0.7 + 3.6 * ((index * 37) % max(spec.n_pulsars, 1)) / max(spec.n_pulsars - 1, 1)
        pulsars.append(PulsarConfig(name=f"{spec.name[:3].upper()}_{index:03d}", lon_deg=float(lon), lat_deg=float(lat), distance_kpc=float(distance)))
    return pulsars


def representative_pulsars(pulsars: list[PulsarConfig], n_select: int) -> list[PulsarConfig]:
    lon = np.asarray([item.lon_deg for item in pulsars], dtype=float)
    lat = np.asarray([item.lat_deg for item in pulsars], dtype=float)
    directions = unit_vector_from_lonlat(lon, lat)
    chosen = [int(np.argmax(lat))]
    n_select = min(max(1, int(n_select)), len(pulsars))
    while len(chosen) < n_select:
        remaining = [index for index in range(len(pulsars)) if index not in chosen]
        scores = []
        for index in remaining:
            dots = np.clip(directions[index] @ directions[np.asarray(chosen)].T, -1.0, 1.0)
            min_sep = float(np.min(np.arccos(dots)))
            scores.append((min_sep, -abs(float(lat[index])), index))
        chosen.append(max(scores)[2])
    return [pulsars[index] for index in chosen]


def representative_four(pulsars: list[PulsarConfig]) -> list[PulsarConfig]:
    return representative_pulsars(pulsars, 4)


def profile_config(spec: ProfileSpec, *, four_node: bool = False, seed_offset: int = 0) -> Any:
    base = load_config(BASE_CONFIG_PATH)
    pulsars = generate_profile_pulsars(spec)
    if four_node:
        pulsars = representative_four(pulsars)
    observation = replace(
        base.observation,
        start_mjd=53000.0,
        end_mjd=53000.0 + spec.span_years * 365.25,
        mean_cadence_days=spec.mean_cadence_days,
        cadence_jitter_fraction=min(0.75, max(0.05, spec.cadence_scatter)),
        min_observations=max(32, int(spec.span_years * 365.25 / max(spec.mean_cadence_days * 1.8, 1.0))),
        radio_band_centers_mhz=(700.0, 1400.0, 2200.0, 3100.0),
        multi_band_epoch_fraction=spec.multi_band_epoch_fraction,
        max_bands_per_epoch=3,
        interband_offset_days=0.35,
        epoch_keep_probability=0.96,
        band_keep_probability=0.92,
        pulsar_quality_state_strength=0.35,
        epoch_block_outage_rate=0.08,
        epoch_block_length_scale=2.5,
        band_coupling_strength=0.30,
        history_persistence_strength=0.50,
        real_history_library_path="",
    )
    heterogeneity = ArrayHeterogeneityConfig(
        enabled=True,
        cadence_fractional_scatter=spec.cadence_scatter,
        cadence_jitter_scatter=0.10,
        seasonal_gap_start_scatter_days=25.0,
        seasonal_gap_duration_scatter_days=10.0,
        sigma_toa_log10_scatter=spec.noise_scatter,
        equad_log10_scatter=0.25,
        A_red_log10_scatter=0.30,
        gamma_red_scatter=0.30,
    )
    white = WhiteNoiseConfig(sigma_toa=spec.sigma_toa_seconds, efac=1.0, equad=spec.equad_seconds)
    red = RedNoiseConfig(A_red=spec.red_A, gamma_red=spec.red_gamma, n_red_modes=20)
    dm = replace(base.dm_noise, enabled=True, A_dm=spec.dm_A, gamma_dm=2.6, n_dm_modes=20)
    common = replace(
        base.common_mode_systematics,
        clock_enabled=True,
        ephemeris_enabled=True,
        backend_enabled=True,
        band_common_chromatic_enabled=True,
    )
    return replace(
        base,
        seed=int(base.seed + seed_offset),
        observation=observation,
        array_heterogeneity=heterogeneity,
        white_noise=white,
        red_noise=red,
        dm_noise=dm,
        common_mode_systematics=common,
        pulsars=pulsars,
    )


def write_profile_configs() -> dict[str, Any]:
    PROFILE_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    manifest: dict[str, Any] = {}
    for spec in profile_specs():
        for kind, four_node in (("full", False), ("four_node", True)):
            config = profile_config(spec, four_node=four_node)
            path = PROFILE_CONFIG_DIR / f"{spec.name}_{kind}.yaml"
            path.write_text(yaml.safe_dump(to_jsonable(dataclasses.asdict(config)), sort_keys=False), encoding="utf-8")
            rows.append(
                {
                    "profile": spec.name,
                    "config_kind": kind,
                    "path": str(path),
                    "n_pulsars": len(config.pulsars),
                    "span_years": spec.span_years,
                    "mean_cadence_days": spec.mean_cadence_days,
                    "sigma_toa_seconds": spec.sigma_toa_seconds,
                }
            )
        manifest[spec.name] = {
            **to_jsonable(spec),
            "full_config": str(PROFILE_CONFIG_DIR / f"{spec.name}_full.yaml"),
            "four_node_config": str(PROFILE_CONFIG_DIR / f"{spec.name}_four_node.yaml"),
            "representative_four": [dataclasses.asdict(item) for item in representative_four(generate_profile_pulsars(spec))],
        }
    write_csv(OUTPUT_DIR / "phase2_profile_configs.csv", rows)
    write_json(
        OUTPUT_DIR / "profile_source_manifest.json",
        {
            "status": "complete",
            "policy": "Public .par/.tim parsing is allowed, but Phase 2A uses deterministic release-informed templates to guarantee the five-profile stress pilot within the approved local budget. The fallback is recorded explicitly.",
            "profiles": manifest,
            "source_files": {
                "base_config": file_manifest(BASE_CONFIG_PATH),
                "target_context": file_manifest(TARGET_CONTEXT_PATH),
                "direct_effective_artifact": file_manifest(DIRECT_EFFECTIVE_ARTIFACT_PATH),
            },
        },
    )
    return manifest


def endpoint_population(context: TargetContext, target: str, coordinate: float) -> dict[str, float]:
    z_beta = 0.0
    z_phi = 0.0
    z_ell = 0.0
    if target == "beta":
        z_beta = coordinate
    elif target == "phi_eff":
        z_beta = context.phi_eff_beta_weight * coordinate
        z_phi = context.phi_eff_phi_weight * coordinate
    elif target == "m_eff":
        z_phi = context.m_eff_phi_weight * coordinate
        z_ell = context.m_eff_ell_m_weight * coordinate
    else:
        raise ValueError(f"Unknown target: {target}")
    beta = context.beta_mean + context.beta_std * z_beta
    phi = context.phi_mean + context.phi_std * z_phi
    ell_m = context.ell_m_mean + context.ell_m_std * z_ell
    return {
        "beta": float(max(beta, 0.2)),
        "phi_star": float(max(phi, 1.0)),
        "M_BH_max": float(MASS_PIVOT_MSUN * 10.0**ell_m),
    }


def config_with_population(base_config: Any, target: str, coordinate: float, context: TargetContext, *, output_dir: Path, seed_offset: int) -> Any:
    updates = endpoint_population(context, target, coordinate)
    population = replace(base_config.population, **updates)
    output = replace(base_config.output, directory=str(output_dir), filename=f"{target}_{coordinate:+.1f}.json")
    return replace(base_config, seed=int(base_config.seed + seed_offset), population=population, output=output)


def flatten_pair_values(pair_summary: dict[str, Any]) -> np.ndarray:
    values = np.asarray(pair_summary["pair_cross_power"], dtype=float)
    return values.reshape(-1)


def pipeline_metrics(result: dict[str, Any]) -> dict[str, float]:
    fg_h2 = np.asarray(result["split"]["foreground_total"], dtype=float)
    bg_h2 = np.asarray(result["split"]["background_power_total"], dtype=float)
    fg_power = np.asarray(result["split"]["foreground_fraction"], dtype=float)
    fg_h4 = np.asarray(result["split"]["background_fourth_moment_map"], dtype=float)
    foreground_power_total = np.asarray(result["split"]["diagnostics"].get("second_contribution_total_map", result["split"]["foreground_total"]), dtype=float)
    fourth_total_map = np.asarray(result["split"]["diagnostics"].get("fourth_contribution_total_map", fg_h4), dtype=float)
    total_h2_by_frequency = np.sum(np.asarray(foreground_power_total, dtype=float).reshape(foreground_power_total.shape[0], -1), axis=1)
    total_h4_by_frequency = np.sum(np.asarray(fourth_total_map, dtype=float).reshape(fourth_total_map.shape[0], -1), axis=1)
    total_h2 = float(np.sum(total_h2_by_frequency))
    total_h4 = float(np.sum(total_h4_by_frequency))
    total_pairs = flatten_pair_values(result["pta_response"]["total_pairs"])
    background_pairs = flatten_pair_values(result["pta_response"]["background_pairs"])
    schedules = result["residual_backbone"]["observation_schedules"]
    counts = np.asarray([int(item["n_valid_toas"]) for item in schedules], dtype=float)
    span = np.asarray([float(item["span_days"]) for item in schedules], dtype=float)
    cadence = np.asarray([float(item["mean_cadence_days"]) for item in schedules if float(item["mean_cadence_days"]) > 0.0], dtype=float)
    anis = result["pta_response"]["diagnostics"]["anisotropy"]
    anisotropy_contrast = np.asarray(
        anis.get(
            "anisotropy_contrast_per_frequency",
            anis.get("observable_directional_modes", {})
            .get("background", {})
            .get("anisotropic_to_hd_rms_ratio_per_frequency", [0.0]),
        ),
        dtype=float,
    )
    angular_residual = np.asarray(anis.get("cross_power_residual_to_hd_per_frequency", [0.0]), dtype=float)
    return {
        "log10_total_H2": float(np.log10(max(total_h2, 1.0e-300))),
        "log10_total_H4": float(np.log10(max(total_h4, 1.0e-300))),
        "log10_Neff_proxy": float(np.log10(max(total_h2 * total_h2 / max(total_h4, 1.0e-300), 1.0e-300))),
        "foreground_fraction_mean": float(np.mean(fg_power)),
        "high_frequency_power_fraction": float(total_h2_by_frequency[-1] / max(total_h2, 1.0e-300)),
        "cross_power_mean": float(np.mean(total_pairs)) if total_pairs.size else 0.0,
        "cross_power_rms": float(np.sqrt(np.mean(total_pairs**2))) if total_pairs.size else 0.0,
        "background_cross_power_rms": float(np.sqrt(np.mean(background_pairs**2))) if background_pairs.size else 0.0,
        "anisotropy_contrast_mean": float(np.mean(anisotropy_contrast)),
        "angular_pair_residual_mean": float(np.mean(angular_residual)),
        "median_valid_toas": float(np.median(counts)),
        "median_span_days": float(np.median(span)),
        "median_cadence_days": float(np.median(cadence)) if cadence.size else 0.0,
        "n_foreground_sources": float(result["metadata"]["n_foreground_sources"]),
        "n_pulsars": float(result["metadata"]["n_pulsars"]),
    }


def profile_geometry(config: Any) -> dict[str, float]:
    lon = np.asarray([item.lon_deg for item in config.pulsars], dtype=float)
    lat = np.asarray([item.lat_deg for item in config.pulsars], dtype=float)
    dirs = unit_vector_from_lonlat(lon, lat)
    hd = hellings_downs_matrix(dirs)
    mask = ~np.eye(hd.shape[0], dtype=bool)
    pair_sep = np.degrees(np.arccos(np.clip(dirs @ dirs.T, -1.0, 1.0)))[mask]
    offdiag = hd[mask]
    hist, _ = np.histogram(pair_sep, bins=np.linspace(0.0, 180.0, 7))
    return {
        "n_pulsars": float(len(config.pulsars)),
        "n_pairs": float(len(config.pulsars) * (len(config.pulsars) - 1) // 2),
        "pair_sep_median_deg": float(np.median(pair_sep)),
        "pair_sep_q10_deg": float(np.quantile(pair_sep, 0.10)),
        "pair_sep_q90_deg": float(np.quantile(pair_sep, 0.90)),
        "hd_offdiag_std": float(np.std(offdiag)),
        "hd_offdiag_abs_mean": float(np.mean(np.abs(offdiag))),
        "pair_sep_hist_0_30": float(hist[0]),
        "pair_sep_hist_30_60": float(hist[1]),
        "pair_sep_hist_60_90": float(hist[2]),
        "pair_sep_hist_90_120": float(hist[3]),
        "pair_sep_hist_120_150": float(hist[4]),
        "pair_sep_hist_150_180": float(hist[5]),
    }


def run_forward_stress() -> dict[str, Any]:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    context = load_target_context()
    rows: list[dict[str, Any]] = []
    response_rows: list[dict[str, Any]] = []
    geometry_rows: list[dict[str, Any]] = []
    t0 = time.time()
    for profile_index, spec in enumerate(profile_specs()):
        full_config = profile_config(spec, four_node=False, seed_offset=1000 * profile_index)
        geometry_rows.append({"profile": spec.name, "geometry_scope": "full_profile", **profile_geometry(full_config)})
        if len(full_config.pulsars) > FORWARD_RESPONSE_PULSAR_CAP:
            response_config = replace(full_config, pulsars=representative_pulsars(full_config.pulsars, FORWARD_RESPONSE_PULSAR_CAP))
            response_scope = f"representative_{FORWARD_RESPONSE_PULSAR_CAP}_pulsar_cap"
        else:
            response_config = full_config
            response_scope = "full_profile"
        profile_run_dir = OUTPUT_DIR / "forward_runs" / spec.name
        profile_run_dir.mkdir(parents=True, exist_ok=True)
        endpoints: dict[tuple[str, float], dict[str, float]] = {}
        for target in TARGETS:
            for coordinate in (-1.0, 1.0):
                with tempfile.TemporaryDirectory(dir=profile_run_dir) as temp_dir:
                    run_config = config_with_population(
                        response_config,
                        target,
                        coordinate,
                        context,
                        output_dir=Path(temp_dir),
                        seed_offset=int(100 * (profile_index + 1) + (0 if coordinate < 0 else 1)),
                    )
                    start = time.time()
                    result = run_pipeline(run_config)
                    elapsed = time.time() - start
                    metrics = pipeline_metrics(result)
                    output_path = Path(str(result["output_path"]))
                    if output_path.exists():
                        output_path.unlink()
                    endpoints[(target, coordinate)] = metrics
                    rows.append(
                        {
                            "profile": spec.name,
                            "response_scope": response_scope,
                            "full_profile_n_pulsars": len(full_config.pulsars),
                            "response_n_pulsars": len(response_config.pulsars),
                            "target": target,
                            "coordinate": coordinate,
                            "elapsed_seconds": elapsed,
                            **metrics,
                        }
                    )
        for target in TARGETS:
            low = endpoints[(target, -1.0)]
            high = endpoints[(target, 1.0)]
            metric_name = PROFILE_DEPENDENT_RESPONSE_METRIC[target]
            delta = float(high[metric_name] - low[metric_name])
            response_rows.append(
                {
                    "profile": spec.name,
                    "response_scope": response_scope,
                    "full_profile_n_pulsars": len(full_config.pulsars),
                    "response_n_pulsars": len(response_config.pulsars),
                    "target": target,
                    "response_metric": metric_name,
                    "response_metric_family": "profile_dependent_pta_response",
                    "low_value": low[metric_name],
                    "high_value": high[metric_name],
                    "delta": delta,
                    "sign": 1 if delta > 0.0 else (-1 if delta < 0.0 else 0),
                    "abs_delta": abs(delta),
                }
            )
        write_json(
            OUTPUT_DIR / "forward_progress.json",
            {
                "completed_response_profiles": sorted(set(row["profile"] for row in response_rows)),
                "elapsed_seconds": time.time() - t0,
                "response_pulsar_cap": FORWARD_RESPONSE_PULSAR_CAP,
            },
        )

    target_status: dict[str, Any] = {}
    for target in TARGETS:
        signs = [int(row["sign"]) for row in response_rows if row["target"] == target]
        nonzero = [sign for sign in signs if sign != 0]
        if nonzero:
            majority_sign = 1 if sum(sign > 0 for sign in nonzero) >= sum(sign < 0 for sign in nonzero) else -1
            stable_count = sum(sign == majority_sign for sign in nonzero)
        else:
            majority_sign = 0
            stable_count = 0
        target_status[target] = {
            "majority_sign": majority_sign,
            "stable_profile_count": stable_count,
            "n_profiles": len(profile_specs()),
            "passes_4_of_5": stable_count >= 4,
        }
    overall = "pass" if target_status["beta"]["passes_4_of_5"] and target_status["m_eff"]["passes_4_of_5"] else "qualified"
    result = {
        "status": overall,
        "status_rule": "pass if beta and m_eff signs are stable in at least 4/5 profile-dependent PTA-response endpoint stress tests",
        "response_scope_note": f"Full-profile pair geometry is retained. Residual-level endpoint response uses a representative cap of {FORWARD_RESPONSE_PULSAR_CAP} pulsars when a full profile exceeds this cap.",
        "response_metric_note": "Response signs are computed from PTA-response handles, not population-only H2/H4 controls: beta uses background cross-power RMS, phi_eff uses total cross-power RMS, and m_eff uses the residual-to-HD angular pair response.",
        "target_status": target_status,
        "endpoint_rows": rows,
        "response_rows": response_rows,
        "geometry_rows": geometry_rows,
        "runtime_seconds": time.time() - t0,
        "source_config_manifest": str(OUTPUT_DIR / "profile_source_manifest.json"),
    }
    write_json(OUTPUT_DIR / "phase2_forward_stress_results.json", result)
    write_csv(OUTPUT_DIR / "phase2_forward_stress_results.csv", rows)
    write_csv(OUTPUT_DIR / "phase2_forward_response_summary.csv", response_rows)
    write_csv(OUTPUT_DIR / "phase2_profile_geometry.csv", geometry_rows)
    return result


def generate_transfer_datasets(n_samples: int) -> dict[str, Any]:
    records: dict[str, Any] = {}
    for index, spec in enumerate(profile_specs()):
        config_path = PROFILE_CONFIG_DIR / f"{spec.name}_four_node.yaml"
        output_dir = OUTPUT_DIR / "posterior_transfer_datasets" / spec.name
        if (output_dir / "residual_v1_pilot_dataset.npz").exists():
            records[spec.name] = {"status": "skipped_existing", "dataset_path": str(output_dir / "residual_v1_pilot_dataset.npz")}
            continue
        result = generate_residual_v1_pilot_dataset(
            config_path,
            output_dir,
            n_samples=n_samples,
            validate=False,
            persist_run_outputs=False,
        )
        records[spec.name] = {"status": "generated", **to_jsonable(result)}
        write_json(OUTPUT_DIR / "posterior_transfer_dataset_progress.json", records)
    write_json(OUTPUT_DIR / "posterior_transfer_dataset_manifest.json", records)
    return records


def enrich_adapted_dataset(source: Path, destination: Path) -> Path:
    context = load_target_context()
    with np.load(source, allow_pickle=False) as handle:
        arrays = {key: handle[key] for key in handle.files}
    names = [str(item) for item in arrays["core_parameter_names"].tolist()]
    core = np.asarray(arrays["core_parameters"], dtype=float)
    lookup = {name: index for index, name in enumerate(names)}
    beta = core[:, lookup["beta"]]
    phi = core[:, lookup["phi_star"]]
    ell_m = np.log10(np.clip(core[:, lookup["M_BH_max"]] / MASS_PIVOT_MSUN, 1.0e-30, None))
    z_beta = (beta - context.beta_mean) / context.beta_std
    z_phi = (phi - context.phi_mean) / context.phi_std
    z_ell = (ell_m - context.ell_m_mean) / context.ell_m_std
    additions: list[tuple[str, np.ndarray]] = []
    if "ell_M" not in names:
        additions.append(("ell_M", ell_m))
    if "phi_eff" not in names:
        additions.append(("phi_eff", context.phi_eff_phi_weight * z_phi + context.phi_eff_beta_weight * z_beta))
    if "m_eff" not in names:
        additions.append(("m_eff", context.m_eff_phi_weight * z_phi + context.m_eff_ell_m_weight * z_ell))
    if additions:
        arrays["core_parameter_names"] = np.asarray(names + [name for name, _ in additions])
        arrays["core_parameters"] = np.column_stack([core] + [values for _, values in additions])
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destination, **arrays)
    index_source = source.with_name("adapted_benchmark_dataset_index.json")
    if index_source.exists():
        shutil.copyfile(index_source, destination.with_name("adapted_benchmark_dataset_index.json"))
    return destination


def evaluate_transfer_posterior(num_posterior_samples: int, max_evaluations: int | None) -> dict[str, Any]:
    from .sbi_4d import evaluate_saved_sbi_4d_posterior

    rows: list[dict[str, Any]] = []
    examples: dict[str, Any] = {}
    for spec in profile_specs():
        raw_dataset = OUTPUT_DIR / "posterior_transfer_datasets" / spec.name / "residual_v1_pilot_dataset.npz"
        if not raw_dataset.exists():
            rows.append({"profile": spec.name, "status": "missing_dataset"})
            continue
        adapted_dir = OUTPUT_DIR / "posterior_transfer_adapted" / spec.name / "adapted_source"
        adapted = adapt_residual_v1_formal_dataset(raw_dataset, adapted_dir)["dataset_path"]
        enriched = enrich_adapted_dataset(Path(adapted), OUTPUT_DIR / "posterior_transfer_adapted" / spec.name / "adapted_benchmark_dataset.npz")
        try:
            result = evaluate_saved_sbi_4d_posterior(
                DIRECT_EFFECTIVE_ARTIFACT_PATH,
                dataset_path=str(enriched),
                device="cuda" if _torch_cuda_available() else "cpu",
                num_posterior_samples=num_posterior_samples,
                max_evaluations=max_evaluations,
            )
        except Exception as exc:
            rows.append({"profile": spec.name, "status": "evaluation_failed", "error": repr(exc)})
            continue
        posterior = result["posterior_examples"]
        truth = np.asarray(posterior["truth"], dtype=float)
        mean = np.asarray(posterior["posterior_mean"], dtype=float)
        std = np.asarray(posterior["posterior_std"], dtype=float)
        cdf = np.asarray(posterior["posterior_cdf_at_truth"], dtype=float)
        z = (truth - mean) / np.maximum(std, 1.0e-30)
        any_gt2 = float(np.mean(np.any(np.abs(z) > 2.0, axis=1)))
        for target_index, target in enumerate(result["target_names"]):
            c90 = float(np.mean((cdf[:, target_index] >= 0.05) & (cdf[:, target_index] <= 0.95)))
            rows.append(
                {
                    "profile": spec.name,
                    "status": "evaluated",
                    "target": target,
                    "n_evaluated": int(result["n_evaluated"]),
                    "C90": c90,
                    "z_std": float(np.std(z[:, target_index])),
                    "posterior_std_mean": float(np.mean(std[:, target_index])),
                    "posterior_mean_mae": float(np.mean(np.abs(mean[:, target_index] - truth[:, target_index]))),
                    "any_target_abs_z_gt2": any_gt2,
                }
            )
        examples[spec.name] = {
            "target_names": result["target_names"],
            "n_evaluated": int(result["n_evaluated"]),
            "truth": posterior["truth"],
            "posterior_mean": posterior["posterior_mean"],
            "posterior_std": posterior["posterior_std"],
            "posterior_cdf_at_truth": posterior["posterior_cdf_at_truth"],
        }
    evaluated_profiles = sorted({row["profile"] for row in rows if row.get("status") == "evaluated"})
    transfer_compatible_profiles = []
    for profile in evaluated_profiles:
        profile_rows = [row for row in rows if row.get("profile") == profile and row.get("status") == "evaluated"]
        profile_any_gt2 = max(float(row.get("any_target_abs_z_gt2", 1.0)) for row in profile_rows)
        min_c90 = min(float(row.get("C90", 0.0)) for row in profile_rows)
        if profile_any_gt2 <= 0.50 and min_c90 >= 0.50:
            transfer_compatible_profiles.append(profile)
    status = "pass" if len(evaluated_profiles) >= 4 and len(transfer_compatible_profiles) >= 4 else "qualified"
    result = {
        "status": status,
        "status_rule": "pass if at least four profile four-node transfer datasets can be evaluated and at least four have any-target |z|>2 fraction <= 0.50 with minimum target C90 >= 0.50",
        "evaluated_profiles": evaluated_profiles,
        "transfer_compatible_profiles": transfer_compatible_profiles,
        "rows": rows,
        "examples_by_profile": examples,
        "artifact_path": str(DIRECT_EFFECTIVE_ARTIFACT_PATH),
        "num_posterior_samples": int(num_posterior_samples),
        "max_evaluations": max_evaluations,
    }
    write_json(OUTPUT_DIR / "phase2_posterior_transfer_results.json", result)
    write_csv(OUTPUT_DIR / "phase2_posterior_transfer_results.csv", rows)
    return result


def _torch_cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def validation_table() -> dict[str, Any]:
    forward = load_json(OUTPUT_DIR / "phase2_forward_stress_results.json") if (OUTPUT_DIR / "phase2_forward_stress_results.json").exists() else None
    transfer = load_json(OUTPUT_DIR / "phase2_posterior_transfer_results.json") if (OUTPUT_DIR / "phase2_posterior_transfer_results.json").exists() else None
    rows = []
    if forward is not None:
        beta = forward["target_status"]["beta"]
        meff = forward["target_status"]["m_eff"]
        phi = forward["target_status"]["phi_eff"]
        rows.append(
            {
                "component": "full_profile_forward_response",
                "status": forward["status"],
                "key_result": f"beta stable {beta['stable_profile_count']}/5; m_eff stable {meff['stable_profile_count']}/5; phi_eff stable {phi['stable_profile_count']}/5",
                "manuscript_reading": "forward profile stress supports hierarchy" if forward["status"] == "pass" else "forward profile stress is qualified",
            }
        )
    if transfer is not None:
        evaluated_profiles = transfer.get("evaluated_profiles", sorted({row["profile"] for row in transfer["rows"] if row.get("status") == "evaluated"}))
        compatible_profiles = transfer.get("transfer_compatible_profiles", [])
        rows.append(
            {
                "component": "four_node_posterior_transfer",
                "status": transfer["status"],
                "key_result": f"{len(evaluated_profiles)}/5 profiles evaluated; {len(compatible_profiles)}/5 remain calibration-compatible under the smoke-test thresholds",
                "manuscript_reading": "existing four-node posterior is not a full realistic-array posterior; profile-specific or variable-node retraining remains Phase 2B",
            }
        )
    overall = "pass" if rows and all(row["status"] == "pass" for row in rows) else "qualified"
    result = {"status": overall, "rows": rows}
    write_json(OUTPUT_DIR / "phase2_validation_table.json", result)
    write_csv(OUTPUT_DIR / "phase2_validation_table.csv", rows)
    return result


def plot_profile_geometry() -> dict[str, str]:
    rows = load_json(OUTPUT_DIR / "phase2_forward_stress_results.json")["geometry_rows"]
    labels = [row["profile"].replace("_like", "").replace("_", "\n") for row in rows]
    x = np.arange(len(rows))
    fig, axes = plt.subplots(1, 2, figsize=(7.05, 2.45), constrained_layout=True)
    axes[0].bar(x, [row["n_pulsars"] for row in rows], color="#4C78A8", width=0.68)
    axes[0].set_xticks(x, labels)
    axes[0].set_ylabel("pulsars")
    axes[0].set_title("profile scale")
    axes[1].errorbar(
        x,
        [row["pair_sep_median_deg"] for row in rows],
        yerr=[
            [row["pair_sep_median_deg"] - row["pair_sep_q10_deg"] for row in rows],
            [row["pair_sep_q90_deg"] - row["pair_sep_median_deg"] for row in rows],
        ],
        marker="o",
        color="#D55E00",
        linewidth=1.0,
        capsize=2.5,
    )
    axes[1].set_xticks(x, labels)
    axes[1].set_ylabel("pair separation [deg]")
    axes[1].set_title("angular coverage")
    for label, ax in zip(("a", "b"), axes, strict=True):
        ax.text(-0.10, 1.06, label, transform=ax.transAxes, fontweight="bold", fontsize=8.4)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", alpha=0.6)
    return save_figure(fig, "figure_phase2_profile_geometry")


def plot_response_stability() -> dict[str, str]:
    rows = load_json(OUTPUT_DIR / "phase2_forward_stress_results.json")["response_rows"]
    profiles = [spec.name for spec in profile_specs()]
    matrix = np.zeros((len(TARGETS), len(profiles)))
    for row in rows:
        matrix[TARGETS.index(row["target"]), profiles.index(row["profile"])] = float(row["delta"])
    scaled = np.zeros_like(matrix)
    for i in range(matrix.shape[0]):
        denom = max(float(np.max(np.abs(matrix[i]))), 1.0e-300)
        scaled[i] = matrix[i] / denom
    fig, ax = plt.subplots(figsize=(7.05, 2.35), constrained_layout=True)
    image = ax.imshow(scaled, aspect="auto", cmap="coolwarm", vmin=-1.0, vmax=1.0)
    ax.set_yticks(np.arange(len(TARGETS)), [TARGET_LABELS[t] for t in TARGETS])
    ax.set_xticks(np.arange(len(profiles)), [item.replace("_like", "").replace("_", "\n") for item in profiles])
    ax.set_title("endpoint response sign and relative strength")
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, f"{matrix[i, j]:+.2g}", ha="center", va="center", fontsize=6.2, color=INK)
    cbar = fig.colorbar(image, ax=ax, fraction=0.035, pad=0.02)
    cbar.set_label("row-normalized response")
    return save_figure(fig, "figure_phase2_response_stability")


def plot_posterior_transfer() -> dict[str, str] | None:
    path = OUTPUT_DIR / "phase2_posterior_transfer_results.json"
    if not path.exists():
        return None
    rows = [row for row in load_json(path)["rows"] if row.get("status") == "evaluated"]
    if not rows:
        return None
    profiles = [spec.name for spec in profile_specs()]
    fig, axes = plt.subplots(1, 2, figsize=(7.05, 2.7), constrained_layout=True)
    width = 0.24
    x = np.arange(len(profiles))
    for i, target in enumerate(TARGETS):
        target_rows = {row["profile"]: row for row in rows if row.get("target") == target}
        axes[0].bar(x + (i - 1) * width, [target_rows.get(profile, {}).get("C90", np.nan) for profile in profiles], width=width, color=TARGET_COLORS[target], label=TARGET_LABELS[target])
        axes[1].bar(x + (i - 1) * width, [target_rows.get(profile, {}).get("z_std", np.nan) for profile in profiles], width=width, color=TARGET_COLORS[target], label=TARGET_LABELS[target])
    axes[0].axhline(0.90, color="#999999", linestyle="--", linewidth=0.8)
    axes[0].set_ylabel(r"$C_{90}$")
    axes[0].set_title("coverage transfer")
    axes[1].axhline(1.0, color="#999999", linestyle="--", linewidth=0.8)
    axes[1].set_ylabel(r"$z$ standard deviation")
    axes[1].set_title("width transfer")
    for label, ax in zip(("a", "b"), axes, strict=True):
        ax.text(-0.10, 1.06, label, transform=ax.transAxes, fontweight="bold", fontsize=8.4)
        ax.set_xticks(x, [item.replace("_like", "").replace("_", "\n") for item in profiles])
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", alpha=0.6)
    axes[0].legend(loc="upper center", bbox_to_anchor=(1.08, 1.27), ncol=3)
    return save_figure(fig, "figure_phase2_posterior_transfer")


def write_figures() -> dict[str, Any]:
    apply_style()
    figures = {
        "profile_geometry": plot_profile_geometry(),
        "response_stability": plot_response_stability(),
    }
    posterior = plot_posterior_transfer()
    if posterior is not None:
        figures["posterior_transfer"] = posterior
    write_json(OUTPUT_DIR / "phase2_figure_manifest.json", figures)
    return figures


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 2 realistic PTA profile stress tests.")
    parser.add_argument("--stage", choices=("all", "profiles", "forward", "transfer-datasets", "transfer-eval", "figures", "table"), default="all")
    parser.add_argument("--transfer-samples", type=int, default=128)
    parser.add_argument("--posterior-samples", type=int, default=128)
    parser.add_argument("--max-transfer-evaluations", type=int, default=128)
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.stage in {"all", "profiles", "forward", "transfer-datasets"}:
        write_profile_configs()
    if args.stage in {"all", "forward"}:
        run_forward_stress()
    if args.stage in {"all", "transfer-datasets"}:
        generate_transfer_datasets(int(args.transfer_samples))
    if args.stage in {"all", "transfer-eval"}:
        evaluate_transfer_posterior(int(args.posterior_samples), int(args.max_transfer_evaluations))
    if args.stage in {"all", "table"}:
        validation_table()
    if args.stage in {"all", "figures"}:
        write_figures()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
