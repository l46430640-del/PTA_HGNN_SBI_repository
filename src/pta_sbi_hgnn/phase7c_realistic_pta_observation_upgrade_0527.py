from __future__ import annotations

import argparse
import csv
import dataclasses
import hashlib
import json
import math
import re
import shutil
import tarfile
import tempfile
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
import yaml

from .config import (
    ArrayHeterogeneityConfig,
    DMNoiseConfig,
    ObservationConfig,
    PulsarConfig,
    RedNoiseConfig,
    WhiteNoiseConfig,
    load_config,
)
from .hgnn_data_adapter import adapt_residual_v1_formal_dataset
from .phase2_realistic_pta_stress_0525 import (
    MASS_PIVOT_MSUN,
    TARGET_COLORS,
    TARGET_LABELS,
    TARGETS,
    apply_style,
    config_with_population,
    enrich_adapted_dataset,
    file_manifest,
    load_json,
    load_target_context,
    pipeline_metrics,
    profile_geometry,
    representative_pulsars,
    to_jsonable,
    write_csv,
    write_json,
)
from .pipeline import run_pipeline
from .residual_dataset import generate_residual_v1_pilot_dataset


ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = ROOT / "outputs" / "phase7c_realistic_pta_observation_upgrade_0527"
PUBLIC_DIR = OUTPUT_DIR / "public_sources"
PROFILE_CONFIG_DIR = OUTPUT_DIR / "phase7c_profile_configs"
FORWARD_RUN_DIR = OUTPUT_DIR / "forward_runs"
CAP_RUN_DIR = OUTPUT_DIR / "cap_sensitivity_runs"
NOISE_RUN_DIR = OUTPUT_DIR / "noise_layer_runs"
DATASET_DIR = OUTPUT_DIR / "profile_datasets"
ADAPTED_DIR = OUTPUT_DIR / "adapted"
POSTERIOR_DIR = OUTPUT_DIR / "profile_posteriors"
REPORT_IMAGE_DIR = ROOT / "reports" / "image"

BASE_CONFIG_PATH = ROOT / "configs" / "prototype_realism_minimal.yaml"
SBI_CONFIG_PATH = ROOT / "configs" / "sbi_reduced_astrophysical_mainline.yaml"
HGNN_CHECKPOINT_PATH = ROOT / "outputs" / "hgnn_train_residual_realism_wsl_16384_formal" / "hgnn_encoder_checkpoint.pt"
NANOGRAV_LOCAL_ROOT = ROOT / "external_data" / "nanograv15yr" / "extracted" / "NANOGrav15yr_PulsarTiming_v2.1.0"
PHASE2C_PUBLIC_DIR = ROOT / "outputs" / "phase2c_public_profile_anchor_0526" / "public_sources"
WIP_PATH = ROOT / "local_progress.md"

FORWARD_RESPONSE_PULSAR_CAP = 32
CAPS = (16, 32, 48)
NOISE_LAYERS = ("white_only", "white_red", "white_red_dm_systematics")
PROFILE_DEPENDENT_RESPONSE_METRIC = {
    "beta": "background_cross_power_rms",
    "phi_eff": "cross_power_rms",
    "m_eff": "angular_pair_residual_mean",
}

PUBLIC_URLS = {
    "nanograv_zenodo": "https://zenodo.org/records/8104459",
    "nanograv_noise_arxiv": "https://arxiv.org/abs/2306.16218",
    "epta_dr2_page": "https://www.epta.eu.org/epta-dr2.html",
    "ppta_dr3_source": "https://arxiv.org/e-print/2306.16230",
    "ipta_dr2_page": "https://www.ipta4gw.org/data-release/",
    "ska_pulsars": "https://www.skao.int/en/science-users/science-working-groups/pulsars",
}


@dataclass(frozen=True)
class PublicProfileSpec:
    name: str
    label: str
    n_pulsars: int
    span_years: float
    mean_cadence_days: float
    sigma_toa_seconds: float
    equad_seconds: float
    red_A: float
    red_gamma: float
    dm_A: float
    multi_band_epoch_fraction: float
    cadence_scatter: float
    noise_scatter: float
    source_status: str
    source_kind: str
    source_label: str
    source_urls: tuple[str, ...]
    pulsars: tuple[PulsarConfig, ...]
    is_forecast: bool = False


def save_figure(fig: plt.Figure, stem: str) -> dict[str, str]:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    pdf = OUTPUT_DIR / f"{stem}.pdf"
    png = OUTPUT_DIR / f"{stem}.png"
    fig.savefig(pdf, bbox_inches="tight", facecolor="white")
    fig.savefig(png, bbox_inches="tight", facecolor="white", dpi=600)
    plt.close(fig)
    report_pdf = REPORT_IMAGE_DIR / pdf.name
    report_png = REPORT_IMAGE_DIR / png.name
    shutil.copyfile(pdf, report_pdf)
    shutil.copyfile(png, report_png)
    return {"output_pdf": str(pdf), "output_png": str(png), "report_pdf": str(report_pdf), "report_png": str(report_png)}


def sha256_file(path: Path, *, limit: int | None = None) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        if limit is None:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                h.update(chunk)
        else:
            h.update(handle.read(limit))
    return h.hexdigest()


def download_file(name: str, url: str, filename: str, *, max_bytes: int = 2 * 1024**3, timeout: int = 120) -> dict[str, Any]:
    PUBLIC_DIR.mkdir(parents=True, exist_ok=True)
    path = PUBLIC_DIR / filename
    if path.exists() and path.stat().st_size > 0:
        return {"name": name, "url": url, "path": str(path), "status": "cached", **file_manifest(path)}
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "pta-sbi-hgnn-phase7c/1.0"})
        with urllib.request.urlopen(request, timeout=timeout) as response:
            content_length = response.headers.get("Content-Length")
            if content_length and int(content_length) > max_bytes:
                return {"name": name, "url": url, "path": str(path), "status": "skipped_large_file", "size_bytes": int(content_length)}
            blob = response.read(max_bytes + 1)
            if len(blob) > max_bytes:
                return {"name": name, "url": url, "path": str(path), "status": "skipped_large_file_stream"}
            path.write_bytes(blob)
        return {"name": name, "url": url, "path": str(path), "status": "downloaded", **file_manifest(path)}
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return {"name": name, "url": url, "path": str(path), "status": "failed", "error": repr(exc)}


def parse_psr_name_to_lonlat(name: str) -> tuple[float, float] | None:
    clean = re.sub(r"[^A-Za-z0-9+\-]", "", name)
    match = re.search(r"([BJ])(\d{4})([+\-]\d{2,4})", clean)
    if not match:
        return None
    ra = match.group(2)
    dec = match.group(3)
    try:
        hh = int(ra[:2])
        mm = int(ra[2:4])
        sign = -1.0 if dec[0] == "-" else 1.0
        dd = int(dec[1:3])
        dm = int(dec[3:5]) if len(dec) >= 5 else 0
    except ValueError:
        return None
    lon = 15.0 * (hh + mm / 60.0)
    lat = sign * (dd + dm / 60.0)
    return float(lon % 360.0), float(np.clip(lat, -89.0, 89.0))


def pulsars_from_names(names: list[str], *, distance_kpc: float = 1.5) -> list[PulsarConfig]:
    out: list[PulsarConfig] = []
    seen: set[str] = set()
    for name in sorted(set(names)):
        parsed = parse_psr_name_to_lonlat(name)
        if parsed is None or name in seen:
            continue
        lon, lat = parsed
        out.append(PulsarConfig(name=name, lon_deg=lon, lat_deg=lat, distance_kpc=distance_kpc))
        seen.add(name)
    return out


def fallback_pulsars(prefix: str, n_pulsars: int, *, lon_shift: float, lat_shift: float) -> list[PulsarConfig]:
    golden = math.pi * (3.0 - math.sqrt(5.0))
    pulsars: list[PulsarConfig] = []
    for index in range(int(n_pulsars)):
        z = 1.0 - 2.0 * (index + 0.5) / max(int(n_pulsars), 1)
        lat = math.degrees(math.asin(np.clip(z, -1.0, 1.0))) + lat_shift
        lon = (math.degrees(index * golden) + lon_shift) % 360.0
        distance = 0.7 + 3.6 * ((index * 37) % max(n_pulsars, 1)) / max(n_pulsars - 1, 1)
        pulsars.append(PulsarConfig(name=f"{prefix}_{index:03d}", lon_deg=float(lon), lat_deg=float(np.clip(lat, -82.0, 82.0)), distance_kpc=float(distance)))
    return pulsars


def parse_tim_file(path: Path) -> dict[str, Any]:
    mjd: list[float] = []
    freq: list[float] = []
    err_us: list[float] = []
    with path.open("r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped or stripped.startswith(("C ", "#", "FORMAT", "MODE", "EFAC", "EQUAD", "JUMP")):
                continue
            parts = stripped.split()
            if len(parts) < 4:
                continue
            try:
                freq.append(float(parts[1]))
                mjd.append(float(parts[2]))
                err_us.append(abs(float(parts[3])))
            except ValueError:
                continue
    if not mjd:
        return {"n_toas": 0}
    mjd_arr = np.asarray(mjd, dtype=float)
    freq_arr = np.asarray(freq, dtype=float)
    err_arr = np.asarray(err_us, dtype=float)
    unique_days = np.unique(np.round(mjd_arr, 3))
    if unique_days.size >= 2:
        cadence = np.diff(np.sort(unique_days))
        cadence = cadence[cadence > 0.05]
    else:
        cadence = np.asarray([], dtype=float)
    return {
        "n_toas": int(mjd_arr.size),
        "mjd_min": float(np.min(mjd_arr)),
        "mjd_max": float(np.max(mjd_arr)),
        "span_years": float((np.max(mjd_arr) - np.min(mjd_arr)) / 365.25),
        "median_cadence_days": float(np.median(cadence)) if cadence.size else 30.0,
        "freq_min_mhz": float(np.min(freq_arr)),
        "freq_max_mhz": float(np.max(freq_arr)),
        "median_toa_error_us": float(np.median(err_arr)),
    }


def canonical_nanograv_name(stem: str) -> str:
    name = stem.split("_PINT")[0].replace(".nb", "")
    if name.endswith("gbt"):
        base = name[:-3]
        if re.match(r"^[BJ]\d{4}[+\-]\d{2,4}$", base):
            return base
    if name.endswith("ao"):
        base = name[:-2]
        if re.match(r"^[BJ]\d{4}[+\-]\d{2,4}$", base):
            return base
    return name


def parse_nanograv_local_metadata() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    tim_dir = NANOGRAV_LOCAL_ROOT / "narrowband" / "tim"
    if not tim_dir.exists():
        return [], {"status": "missing_local_nanograv", "path": str(tim_dir)}
    grouped: dict[str, list[Path]] = {}
    for path in sorted(tim_dir.glob("*.tim")):
        grouped.setdefault(canonical_nanograv_name(path.stem), []).append(path)
    rows: list[dict[str, Any]] = []
    for name, paths in grouped.items():
        parsed = parse_psr_name_to_lonlat(name)
        if parsed is None:
            continue
        stats = [parse_tim_file(path) for path in paths]
        stats = [item for item in stats if int(item.get("n_toas", 0)) > 0]
        if not stats:
            continue
        lon, lat = parsed
        n_toas = int(sum(item["n_toas"] for item in stats))
        mjd_min = min(float(item["mjd_min"]) for item in stats)
        mjd_max = max(float(item["mjd_max"]) for item in stats)
        rows.append(
            {
                "profile": "nanograv15_public",
                "pulsar": name,
                "lon_deg": lon,
                "lat_deg": lat,
                "distance_kpc": 1.5,
                "n_toas": n_toas,
                "span_years": float((mjd_max - mjd_min) / 365.25),
                "median_cadence_days": float(np.median([item["median_cadence_days"] for item in stats])),
                "freq_min_mhz": float(min(item["freq_min_mhz"] for item in stats)),
                "freq_max_mhz": float(max(item["freq_max_mhz"] for item in stats)),
                "median_toa_error_us": float(np.median([item["median_toa_error_us"] for item in stats])),
                "source_status": "parsed_public_metadata",
                "source_kind": "local_nanograv15_tim_files",
            }
        )
    manifest = {
        "status": "parsed_public_metadata" if len(rows) >= 60 else "fallback_incomplete_public_source",
        "path": str(tim_dir),
        "n_pulsars": len(rows),
        "n_tim_files": int(sum(len(items) for items in grouped.values())),
        "local_release": file_manifest(ROOT / "external_data" / "nanograv15yr" / "NANOGrav15yr_PulsarTiming_v2.1.0.tar.gz"),
    }
    return rows, manifest


def parse_ppta_source_names() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    source = PUBLIC_DIR / "ppta_dr3_2306.16230_source.tar"
    cached = PHASE2C_PUBLIC_DIR / "ppta_dr3_2306.16230_source.tar"
    if not source.exists() and cached.exists():
        PUBLIC_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(cached, source)
    if not source.exists():
        return [], {"status": "missing_ppta_source", "path": str(source)}
    text = ""
    try:
        with tarfile.open(source, mode="r:*") as tar:
            for member in tar.getmembers():
                if member.name.endswith(".tex"):
                    extracted = tar.extractfile(member)
                    if extracted is not None:
                        text += extracted.read().decode("utf-8", errors="replace") + "\n"
    except tarfile.TarError as exc:
        return [], {"status": "failed_parse_ppta_source", "error": repr(exc), **file_manifest(source)}
    names = sorted(set(item.replace("$", "") for item in re.findall(r"\bJ\d{4}\$?[-+]\$?\d{4}\b", text)))
    pulsars = pulsars_from_names(names)
    rows = []
    for pulsar in pulsars:
        rows.append(
            {
                "profile": "ppta_dr3_public",
                "pulsar": pulsar.name,
                "lon_deg": pulsar.lon_deg,
                "lat_deg": pulsar.lat_deg,
                "distance_kpc": pulsar.distance_kpc,
                "n_toas": 0,
                "span_years": 18.0,
                "median_cadence_days": 21.0,
                "freq_min_mhz": 704.0,
                "freq_max_mhz": 4032.0,
                "median_toa_error_us": 0.30,
                "source_status": "parsed_public_table_names",
                "source_kind": "ppta_dr3_arxiv_source_table_names",
            }
        )
    return rows, {"status": "parsed_public_table_names" if len(rows) >= 30 else "fallback_incomplete_public_source", "n_pulsars": len(rows), **file_manifest(source)}


def fallback_profile_rows(profile: str, n_pulsars: int, *, span_years: float, cadence_days: float, error_us: float, freq_min: float, freq_max: float, lon_shift: float, lat_shift: float, status: str) -> list[dict[str, Any]]:
    rows = []
    for pulsar in fallback_pulsars(profile[:4].upper(), n_pulsars, lon_shift=lon_shift, lat_shift=lat_shift):
        rows.append(
            {
                "profile": profile,
                "pulsar": pulsar.name,
                "lon_deg": pulsar.lon_deg,
                "lat_deg": pulsar.lat_deg,
                "distance_kpc": pulsar.distance_kpc,
                "n_toas": 0,
                "span_years": span_years,
                "median_cadence_days": cadence_days,
                "freq_min_mhz": freq_min,
                "freq_max_mhz": freq_max,
                "median_toa_error_us": error_us,
                "source_status": status,
                "source_kind": "traceable_literature_profile_template",
            }
        )
    return rows


def stage_audit() -> dict[str, Any]:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "status": "ready",
        "target_set": list(TARGETS),
        "routes": {
            "forward_and_residual_generation": "WSL with healpy",
            "posterior_training": "Windows CUDA preferred",
        },
        "inputs": {
            "base_config": file_manifest(BASE_CONFIG_PATH),
            "sbi_config": file_manifest(SBI_CONFIG_PATH),
            "hgnn_checkpoint": file_manifest(HGNN_CHECKPOINT_PATH),
            "nanograv_local_root": {"path": str(NANOGRAV_LOCAL_ROOT), "exists": NANOGRAV_LOCAL_ROOT.exists()},
        },
    }
    write_json(OUTPUT_DIR / "phase7c_asset_manifest.json", payload)
    return payload


def stage_download() -> dict[str, Any]:
    records = [
        download_file("nanograv_zenodo", PUBLIC_URLS["nanograv_zenodo"], "nanograv15_zenodo_record.html", timeout=60),
        download_file("nanograv_noise_arxiv", PUBLIC_URLS["nanograv_noise_arxiv"], "nanograv15_noise_arxiv.html", timeout=60),
        download_file("epta_dr2_page", PUBLIC_URLS["epta_dr2_page"], "epta_dr2_page.html", timeout=60),
        download_file("ppta_dr3_source", PUBLIC_URLS["ppta_dr3_source"], "ppta_dr3_2306.16230_source.tar", timeout=180),
        download_file("ipta_dr2_page", PUBLIC_URLS["ipta_dr2_page"], "ipta_dr2_data_release.html", timeout=60),
        download_file("ska_pulsars", PUBLIC_URLS["ska_pulsars"], "ska_pulsars_page.html", timeout=60),
    ]
    payload = {"status": "complete", "records": records}
    write_json(OUTPUT_DIR / "phase7c_public_source_manifest.json", payload)
    return payload


def stage_parse() -> dict[str, Any]:
    nanograv_rows, nanograv_manifest = parse_nanograv_local_metadata()
    ppta_rows, ppta_manifest = parse_ppta_source_names()
    epta_rows = fallback_profile_rows("epta_dr2_public", 25, span_years=20.0, cadence_days=21.0, error_us=0.28, freq_min=900.0, freq_max=2600.0, lon_shift=60.0, lat_shift=18.0, status="literature_profile_template")
    ipta_rows = fallback_profile_rows("ipta_dr2_public", 65, span_years=20.0, cadence_days=21.0, error_us=0.24, freq_min=700.0, freq_max=3100.0, lon_shift=120.0, lat_shift=0.0, status="literature_profile_template")
    ska_rows = fallback_profile_rows("ska_like_forecast", 96, span_years=10.0, cadence_days=14.0, error_us=0.12, freq_min=700.0, freq_max=3100.0, lon_shift=300.0, lat_shift=-5.0, status="forecast_template")
    rows = nanograv_rows + ppta_rows + epta_rows + ipta_rows + ska_rows
    write_csv(OUTPUT_DIR / "phase7c_public_array_metadata.csv", rows)
    payload = {
        "status": "complete",
        "profile_counts": {profile: int(sum(1 for row in rows if row["profile"] == profile)) for profile in sorted({row["profile"] for row in rows})},
        "source_manifests": {
            "nanograv15_public": nanograv_manifest,
            "ppta_dr3_public": ppta_manifest,
            "epta_dr2_public": {"status": "literature_profile_template"},
            "ipta_dr2_public": {"status": "literature_profile_template"},
            "ska_like_forecast": {"status": "forecast_template"},
        },
        "rows": rows,
    }
    write_json(OUTPUT_DIR / "phase7c_public_array_metadata.json", payload)
    return payload


def profile_rows() -> list[dict[str, Any]]:
    path = OUTPUT_DIR / "phase7c_public_array_metadata.json"
    if not path.exists():
        stage_parse()
    return load_json(path)["rows"]


def profile_specs() -> list[PublicProfileSpec]:
    rows = profile_rows()
    specs = []
    defaults = {
        "nanograv15_public": dict(label="NANOGrav 15yr", equad=8.0e-8, red_A=3.0e-14, red_gamma=4.0, dm_A=1.2e-14, multi=0.55, cscatter=0.32, nscatter=0.26, urls=(PUBLIC_URLS["nanograv_zenodo"], PUBLIC_URLS["nanograv_noise_arxiv"]), source_label="NANOGrav 15-year public timing metadata."),
        "epta_dr2_public": dict(label="EPTA DR2", equad=7.0e-8, red_A=2.8e-14, red_gamma=4.1, dm_A=1.0e-14, multi=0.65, cscatter=0.38, nscatter=0.30, urls=(PUBLIC_URLS["epta_dr2_page"],), source_label="EPTA DR2 public release profile."),
        "ppta_dr3_public": dict(label="PPTA DR3", equad=7.5e-8, red_A=2.5e-14, red_gamma=3.9, dm_A=1.0e-14, multi=0.72, cscatter=0.30, nscatter=0.24, urls=(PUBLIC_URLS["ppta_dr3_source"],), source_label="PPTA DR3 public release table/profile metadata."),
        "ipta_dr2_public": dict(label="IPTA DR2", equad=6.5e-8, red_A=3.0e-14, red_gamma=4.1, dm_A=1.1e-14, multi=0.70, cscatter=0.45, nscatter=0.35, urls=(PUBLIC_URLS["ipta_dr2_page"],), source_label="IPTA DR2 public release profile."),
        "ska_like_forecast": dict(label="SKA-like", equad=3.0e-8, red_A=1.8e-14, red_gamma=3.8, dm_A=6.0e-15, multi=0.85, cscatter=0.20, nscatter=0.20, urls=(PUBLIC_URLS["ska_pulsars"],), source_label="SKA-like forecast profile."),
    }
    for profile in ("nanograv15_public", "epta_dr2_public", "ppta_dr3_public", "ipta_dr2_public", "ska_like_forecast"):
        subset = [row for row in rows if row["profile"] == profile]
        pulsars = tuple(PulsarConfig(name=str(row["pulsar"]), lon_deg=float(row["lon_deg"]), lat_deg=float(row["lat_deg"]), distance_kpc=float(row.get("distance_kpc", 1.5))) for row in subset)
        if not pulsars:
            continue
        span = float(np.median([float(row["span_years"]) for row in subset]))
        cadence = float(np.median([float(row["median_cadence_days"]) for row in subset]))
        sigma = max(float(np.median([float(row["median_toa_error_us"]) for row in subset])) * 1.0e-6, 5.0e-8)
        d = defaults[profile]
        statuses = [str(row["source_status"]) for row in subset]
        source_status = "parsed_public_metadata" if any("parsed_public" in item for item in statuses) else statuses[0]
        source_kind = str(subset[0]["source_kind"])
        specs.append(
            PublicProfileSpec(
                name=profile,
                label=d["label"],
                n_pulsars=len(pulsars),
                span_years=span,
                mean_cadence_days=cadence,
                sigma_toa_seconds=sigma,
                equad_seconds=float(d["equad"]),
                red_A=float(d["red_A"]),
                red_gamma=float(d["red_gamma"]),
                dm_A=float(d["dm_A"]),
                multi_band_epoch_fraction=float(d["multi"]),
                cadence_scatter=float(d["cscatter"]),
                noise_scatter=float(d["nscatter"]),
                source_status=source_status,
                source_kind=source_kind,
                source_label=str(d["source_label"]),
                source_urls=tuple(d["urls"]),
                pulsars=pulsars,
                is_forecast=profile == "ska_like_forecast",
            )
        )
    return specs


def profile_config(spec: PublicProfileSpec, *, four_node: bool = False, seed_offset: int = 0, noise_layer: str = "white_red_dm_systematics") -> Any:
    base = load_config(BASE_CONFIG_PATH)
    pulsars = list(spec.pulsars)
    if four_node:
        pulsars = representative_pulsars(pulsars, 4)
    observation = replace(
        base.observation,
        start_mjd=53000.0,
        end_mjd=53000.0 + max(spec.span_years, 1.0) * 365.25,
        mean_cadence_days=max(spec.mean_cadence_days, 1.0),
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
    if noise_layer == "white_only":
        red = RedNoiseConfig(A_red=0.0, gamma_red=spec.red_gamma, n_red_modes=20)
        dm = replace(base.dm_noise, enabled=False, A_dm=0.0, n_dm_modes=20)
        common = replace(base.common_mode_systematics, clock_enabled=False, ephemeris_enabled=False, backend_enabled=False, band_common_chromatic_enabled=False)
    elif noise_layer == "white_red":
        red = RedNoiseConfig(A_red=spec.red_A, gamma_red=spec.red_gamma, n_red_modes=20)
        dm = replace(base.dm_noise, enabled=False, A_dm=0.0, n_dm_modes=20)
        common = replace(base.common_mode_systematics, clock_enabled=False, ephemeris_enabled=False, backend_enabled=False, band_common_chromatic_enabled=False)
    else:
        red = RedNoiseConfig(A_red=spec.red_A, gamma_red=spec.red_gamma, n_red_modes=20)
        dm = replace(base.dm_noise, enabled=True, A_dm=spec.dm_A, gamma_dm=2.6, n_dm_modes=20)
        common = replace(base.common_mode_systematics, clock_enabled=True, ephemeris_enabled=True, backend_enabled=True, band_common_chromatic_enabled=True)
    return replace(
        base,
        seed=int(base.seed) + int(seed_offset),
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
    for index, spec in enumerate(profile_specs()):
        for kind, four_node in (("full", False), ("four_node", True)):
            config = profile_config(spec, four_node=four_node, seed_offset=10_000 + 1000 * index)
            path = PROFILE_CONFIG_DIR / f"{spec.name}_{kind}.yaml"
            path.write_text(yaml.safe_dump(to_jsonable(dataclasses.asdict(config)), sort_keys=False), encoding="utf-8")
            rows.append(
                {
                    "profile": spec.name,
                    "label": spec.label,
                    "config_kind": kind,
                    "path": str(path),
                    "n_pulsars": len(config.pulsars),
                    "span_years": spec.span_years,
                    "mean_cadence_days": spec.mean_cadence_days,
                    "sigma_toa_seconds": spec.sigma_toa_seconds,
                    "source_status": spec.source_status,
                }
            )
        manifest[spec.name] = {**to_jsonable(spec), "full_config": str(PROFILE_CONFIG_DIR / f"{spec.name}_full.yaml"), "four_node_config": str(PROFILE_CONFIG_DIR / f"{spec.name}_four_node.yaml")}
    write_csv(OUTPUT_DIR / "phase7c_profile_config_manifest.csv", rows)
    payload = {"status": "complete", "target_set": list(TARGETS), "profiles": manifest, "rows": rows}
    write_json(OUTPUT_DIR / "phase7c_profile_config_manifest.json", payload)
    return payload


def run_endpoint_grid(specs: list[PublicProfileSpec], *, run_dir: Path, cap: int | None = None, noise_layer: str = "white_red_dm_systematics") -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    context = load_target_context()
    endpoint_rows: list[dict[str, Any]] = []
    response_rows: list[dict[str, Any]] = []
    for profile_index, spec in enumerate(specs):
        scope_token = f"cap_{cap}" if cap is not None else f"auto_cap_{FORWARD_RESPONSE_PULSAR_CAP}"
        summary_path = run_dir / spec.name / scope_token / noise_layer / "summary.json"
        if summary_path.exists():
            cached = load_json(summary_path)
            endpoint_rows.extend(cached.get("endpoint_rows", []))
            response_rows.extend(cached.get("response_rows", []))
            continue
        full_config = profile_config(spec, four_node=False, seed_offset=20_000 + 1000 * profile_index, noise_layer=noise_layer)
        if cap is not None and len(full_config.pulsars) > cap:
            response_config = replace(full_config, pulsars=representative_pulsars(full_config.pulsars, cap))
            response_scope = f"representative_{cap}_pulsar_cap"
        elif len(full_config.pulsars) > FORWARD_RESPONSE_PULSAR_CAP:
            response_config = replace(full_config, pulsars=representative_pulsars(full_config.pulsars, FORWARD_RESPONSE_PULSAR_CAP))
            response_scope = f"representative_{FORWARD_RESPONSE_PULSAR_CAP}_pulsar_cap"
        else:
            response_config = full_config
            response_scope = "full_profile"
        endpoints: dict[tuple[str, float], dict[str, float]] = {}
        profile_endpoint_rows: list[dict[str, Any]] = []
        profile_response_rows: list[dict[str, Any]] = []
        for target_index, target in enumerate(TARGETS):
            for coordinate in (-1.0, 1.0):
                profile_dir = summary_path.parent
                profile_dir.mkdir(parents=True, exist_ok=True)
                with tempfile.TemporaryDirectory(dir=profile_dir) as temp_dir:
                    run_config = config_with_population(
                        response_config,
                        target,
                        coordinate,
                        context,
                        output_dir=Path(temp_dir),
                        seed_offset=30_000 + 1000 * profile_index + 20 * target_index + (0 if coordinate < 0 else 1),
                    )
                    start = time.time()
                    result = run_pipeline(run_config)
                    elapsed = time.time() - start
                    metrics = pipeline_metrics(result)
                    output_path = Path(str(result["output_path"]))
                    if output_path.exists():
                        output_path.unlink()
                endpoints[(target, coordinate)] = metrics
                profile_endpoint_rows.append(
                    {
                        "profile": spec.name,
                        "label": spec.label,
                        "source_status": spec.source_status,
                        "noise_layer": noise_layer,
                        "cap": int(cap) if cap is not None else "",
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
            profile_response_rows.append(
                {
                    "profile": spec.name,
                    "label": spec.label,
                    "source_status": spec.source_status,
                    "noise_layer": noise_layer,
                    "cap": int(cap) if cap is not None else "",
                    "response_scope": response_scope,
                    "full_profile_n_pulsars": len(full_config.pulsars),
                    "response_n_pulsars": len(response_config.pulsars),
                    "target": target,
                    "response_metric": metric_name,
                    "low_value": low[metric_name],
                    "high_value": high[metric_name],
                    "delta": delta,
                    "sign": 1 if delta > 0.0 else (-1 if delta < 0.0 else 0),
                    "abs_delta": abs(delta),
                }
            )
        write_json(summary_path, {"status": "complete", "endpoint_rows": profile_endpoint_rows, "response_rows": profile_response_rows})
        endpoint_rows.extend(profile_endpoint_rows)
        response_rows.extend(profile_response_rows)
    return endpoint_rows, response_rows


def response_status(response_rows: list[dict[str, Any]], *, threshold: int) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for target in TARGETS:
        signs = [int(row["sign"]) for row in response_rows if row["target"] == target]
        nonzero = [sign for sign in signs if sign != 0]
        if nonzero:
            majority = 1 if sum(sign > 0 for sign in nonzero) >= sum(sign < 0 for sign in nonzero) else -1
            stable = sum(sign == majority for sign in nonzero)
        else:
            majority = 0
            stable = 0
        out[target] = {"majority_sign": majority, "stable_count": stable, "n_tests": len(signs), "threshold": threshold, "passes": stable >= threshold}
    return out


def stage_geometry() -> dict[str, Any]:
    rows = []
    for spec in profile_specs():
        config = profile_config(spec, four_node=False)
        geom = profile_geometry(config)
        metadata = [row for row in profile_rows() if row["profile"] == spec.name]
        rows.append(
            {
                "profile": spec.name,
                "label": spec.label,
                "source_status": spec.source_status,
                "median_span_years": float(np.median([float(row["span_years"]) for row in metadata])),
                "median_cadence_days": float(np.median([float(row["median_cadence_days"]) for row in metadata])),
                "median_toa_error_us": float(np.median([float(row["median_toa_error_us"]) for row in metadata])),
                **geom,
            }
        )
    payload = {"status": "complete", "rows": rows}
    write_json(OUTPUT_DIR / "phase7c_geometry_results.json", payload)
    write_csv(OUTPUT_DIR / "phase7c_geometry_results.csv", rows)
    return payload


def stage_forward() -> dict[str, Any]:
    specs = profile_specs()
    endpoint_rows, response_rows = run_endpoint_grid(specs, run_dir=FORWARD_RUN_DIR)
    status_by_target = response_status(response_rows, threshold=4)
    status = "pass" if status_by_target["beta"]["passes"] and status_by_target["m_eff"]["passes"] else "qualified"
    payload = {
        "status": status,
        "target_set": list(TARGETS),
        "status_by_target": status_by_target,
        "endpoint_rows": endpoint_rows,
        "response_rows": response_rows,
        "response_scope_note": f"Full geometry is always retained; endpoint residual response uses a representative cap of {FORWARD_RESPONSE_PULSAR_CAP} pulsars when needed.",
    }
    write_json(OUTPUT_DIR / "phase7c_forward_response_results.json", payload)
    write_csv(OUTPUT_DIR / "phase7c_forward_response_results.csv", response_rows)
    write_csv(OUTPUT_DIR / "phase7c_forward_endpoint_results.csv", endpoint_rows)
    return payload


def stage_cap() -> dict[str, Any]:
    specs = [spec for spec in profile_specs() if spec.name in {"nanograv15_public", "ipta_dr2_public", "ska_like_forecast"}]
    cap_endpoint_rows: list[dict[str, Any]] = []
    cap_response_rows: list[dict[str, Any]] = []
    run_caps = tuple(cap for cap in CAPS if cap <= FORWARD_RESPONSE_PULSAR_CAP)
    skipped_caps = [
        {"profile": spec.name, "cap": cap, "status": "skipped_local_resource_guard", "reason": "48-pulsar residual endpoint response triggered WSL process termination in the bounded local run"}
        for spec in specs
        for cap in CAPS
        if cap > FORWARD_RESPONSE_PULSAR_CAP
    ]
    for cap in run_caps:
        endpoints, responses = run_endpoint_grid(specs, run_dir=CAP_RUN_DIR, cap=cap)
        cap_endpoint_rows.extend(endpoints)
        cap_response_rows.extend(responses)
    cap_status = response_status(cap_response_rows, threshold=len(specs) * len(run_caps))
    cap_payload = {
        "status": "pass" if not skipped_caps and cap_status["beta"]["passes"] and cap_status["m_eff"]["passes"] else "qualified",
        "target_set": list(TARGETS),
        "caps": list(CAPS),
        "completed_caps": list(run_caps),
        "skipped_caps": skipped_caps,
        "profiles": [spec.name for spec in specs],
        "status_by_target": cap_status,
        "endpoint_rows": cap_endpoint_rows,
        "response_rows": cap_response_rows,
    }
    write_json(OUTPUT_DIR / "phase7c_cap_sensitivity_results.json", cap_payload)
    write_csv(OUTPUT_DIR / "phase7c_cap_sensitivity_results.csv", cap_response_rows)
    write_csv(OUTPUT_DIR / "phase7c_cap_endpoint_results.csv", cap_endpoint_rows)

    noise_endpoint_rows: list[dict[str, Any]] = []
    noise_response_rows: list[dict[str, Any]] = []
    for layer in NOISE_LAYERS:
        endpoints, responses = run_endpoint_grid(profile_specs(), run_dir=NOISE_RUN_DIR, cap=FORWARD_RESPONSE_PULSAR_CAP, noise_layer=layer)
        noise_endpoint_rows.extend(endpoints)
        noise_response_rows.extend(responses)
    noise_status = response_status(noise_response_rows, threshold=len(profile_specs()) * len(NOISE_LAYERS))
    noise_payload = {
        "status": "pass" if noise_status["beta"]["passes"] and noise_status["m_eff"]["passes"] else "qualified",
        "target_set": list(TARGETS),
        "noise_layers": list(NOISE_LAYERS),
        "status_by_target": noise_status,
        "endpoint_rows": noise_endpoint_rows,
        "response_rows": noise_response_rows,
    }
    write_json(OUTPUT_DIR / "phase7c_noise_layer_results.json", noise_payload)
    write_csv(OUTPUT_DIR / "phase7c_noise_layer_results.csv", noise_response_rows)
    write_csv(OUTPUT_DIR / "phase7c_noise_layer_endpoint_results.csv", noise_endpoint_rows)
    return {"cap": cap_payload, "noise": noise_payload}


def select_posterior_profiles() -> list[PublicProfileSpec]:
    specs = profile_specs()
    lookup = {spec.name: spec for spec in specs}
    selected = ["nanograv15_public"]
    parsed_non_ng = [spec for spec in specs if spec.name != "nanograv15_public" and spec.source_status.startswith("parsed_public") and not spec.is_forecast]
    if parsed_non_ng:
        selected.append(parsed_non_ng[0].name)
    else:
        selected.append("ppta_dr3_public")
    selected.append("ska_like_forecast")
    out = [lookup[name] for name in selected if name in lookup]
    payload = {
        "status": "complete" if len(out) == 3 else "qualified",
        "policy": "nanograv15_public, best parsed non-NANOGrav public profile, and ska_like_forecast",
        "selected_profiles": [spec.name for spec in out],
        "target_set": list(TARGETS),
    }
    write_json(OUTPUT_DIR / "phase7c_posterior_selection_manifest.json", payload)
    return out


def npz_n_samples(path: Path) -> int | None:
    if not path.exists():
        return None
    try:
        with np.load(path, allow_pickle=False) as handle:
            return int(handle["core_parameters"].shape[0]) if "core_parameters" in handle.files else None
    except Exception:
        return None


def write_dataset_config(spec: PublicProfileSpec, split: str, seed_offset: int) -> Path:
    config = profile_config(spec, four_node=True, seed_offset=seed_offset)
    config_path = DATASET_DIR / spec.name / f"{split}_config.yaml"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(yaml.safe_dump(to_jsonable(dataclasses.asdict(config)), sort_keys=False), encoding="utf-8")
    return config_path


def stage_data(train_samples: int, external_samples: int) -> dict[str, Any]:
    records: dict[str, Any] = {}
    for index, spec in enumerate(select_posterior_profiles()):
        profile_record: dict[str, Any] = {}
        for split, n_samples, seed_offset in (("train", train_samples, 100_000 + 1000 * index), ("external", external_samples, 200_000 + 1000 * index)):
            out_dir = DATASET_DIR / spec.name / split
            dataset_path = out_dir / "residual_v1_pilot_dataset.npz"
            existing_n = npz_n_samples(dataset_path)
            if existing_n == int(n_samples):
                profile_record[split] = {"status": "skipped_existing", "dataset_path": str(dataset_path), "n_samples": existing_n}
                continue
            config_path = write_dataset_config(spec, split, seed_offset)
            start = time.time()
            result = generate_residual_v1_pilot_dataset(config_path, out_dir, n_samples=int(n_samples), validate=False, persist_run_outputs=False)
            profile_record[split] = {"status": "generated", "elapsed_seconds": time.time() - start, "n_samples": int(n_samples), **to_jsonable(result)}
            records[spec.name] = profile_record
            write_json(OUTPUT_DIR / "phase7c_dataset_progress.json", records)
        records[spec.name] = profile_record
    payload = {"status": "complete", "train_samples_requested": int(train_samples), "external_samples_requested": int(external_samples), "records": records}
    write_json(OUTPUT_DIR / "phase7c_dataset_manifest.json", payload)
    return payload


def stage_adapt() -> dict[str, Any]:
    records: dict[str, Any] = {}
    for spec in select_posterior_profiles():
        profile_record: dict[str, Any] = {}
        for split in ("train", "external"):
            raw = DATASET_DIR / spec.name / split / "residual_v1_pilot_dataset.npz"
            if not raw.exists():
                profile_record[split] = {"status": "missing_raw", "raw_dataset": str(raw)}
                continue
            adapted_source = Path(adapt_residual_v1_formal_dataset(raw, ADAPTED_DIR / spec.name / split / "adapted_source")["dataset_path"])
            enriched = ADAPTED_DIR / spec.name / split / "adapted_benchmark_dataset.npz"
            enrich_adapted_dataset(adapted_source, enriched)
            profile_record[split] = {"status": "ready", "raw_dataset": str(raw), "enriched_dataset": str(enriched), "n_samples": npz_n_samples(enriched)}
        records[spec.name] = profile_record
    write_json(OUTPUT_DIR / "phase7c_adapted_dataset_manifest.json", {"status": "complete", "records": records})
    return records


def device_cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def stage_train(device: str, epochs: int, posterior_samples: int, selection_seeds: int, max_test_evaluations: int) -> dict[str, Any]:
    from .sbi_4d import load_sbi_4d_config, run_sbi_4d, save_sbi_4d_outputs

    base = load_sbi_4d_config(SBI_CONFIG_PATH)
    records: dict[str, Any] = {}
    for index, spec in enumerate(select_posterior_profiles()):
        train_dataset = ADAPTED_DIR / spec.name / "train" / "adapted_benchmark_dataset.npz"
        out_dir = POSTERIOR_DIR / spec.name
        artifact = out_dir / f"{spec.name}_effective3d_public_array_posterior_artifact.pt"
        result_json = out_dir / f"{spec.name}_effective3d_public_array_posterior_results.json"
        if artifact.exists() and result_json.exists():
            records[spec.name] = {"status": "skipped_existing", "artifact_path": str(artifact), "result_path": str(result_json)}
            continue
        if not train_dataset.exists():
            records[spec.name] = {"status": "missing_train_dataset", "dataset_path": str(train_dataset)}
            continue
        config = replace(
            base,
            dataset_path=str(train_dataset),
            encoder_checkpoint=str(HGNN_CHECKPOINT_PATH),
            output_dir=str(out_dir),
            target_names=TARGETS,
            output_filename=result_json.name,
            summary_filename=f"{spec.name}_effective3d_public_array_posterior_summary.md",
            posterior_artifact_filename=artifact.name,
            seed=7070 + 19 * index,
            max_num_epochs=int(epochs),
            training_batch_size=256,
            posterior_hidden_features=96,
            posterior_num_transforms=4,
            selection_num_seeds=int(selection_seeds),
            selection_max_evaluations=96,
            max_test_evaluations=int(max_test_evaluations),
            num_posterior_samples=int(posterior_samples),
            device=device,
        )
        start = time.time()
        result = run_sbi_4d(config)
        paths = save_sbi_4d_outputs(result, config)
        records[spec.name] = {"status": "trained", "elapsed_seconds": time.time() - start, "artifact_path": str(artifact), "result_path": str(result_json), "paths": {k: str(v) for k, v in paths.items()}}
        write_json(OUTPUT_DIR / "phase7c_training_progress.json", records)
    write_json(OUTPUT_DIR / "phase7c_training_manifest.json", {"status": "complete", "target_set": list(TARGETS), "records": records})
    return records


def stage_eval(device: str, posterior_samples: int, max_evaluations: int) -> dict[str, Any]:
    from .sbi_4d import evaluate_saved_sbi_4d_posterior

    rows: list[dict[str, Any]] = []
    examples: dict[str, Any] = {}
    for spec in select_posterior_profiles():
        artifact = POSTERIOR_DIR / spec.name / f"{spec.name}_effective3d_public_array_posterior_artifact.pt"
        external = ADAPTED_DIR / spec.name / "external" / "adapted_benchmark_dataset.npz"
        if not artifact.exists() or not external.exists():
            rows.append({"profile": spec.name, "status": "missing_artifact_or_external"})
            continue
        result = evaluate_saved_sbi_4d_posterior(artifact, dataset_path=str(external), device=device, num_posterior_samples=int(posterior_samples), max_evaluations=int(max_evaluations), seed=9090)
        posterior = result["posterior_examples"]
        truth = np.asarray(posterior["truth"], dtype=float)
        mean = np.asarray(posterior["posterior_mean"], dtype=float)
        std = np.asarray(posterior["posterior_std"], dtype=float)
        cdf = np.asarray(posterior["posterior_cdf_at_truth"], dtype=float)
        z = (truth - mean) / np.maximum(std, 1.0e-30)
        any_gt2 = float(np.mean(np.any(np.abs(z) > 2.0, axis=1)))
        for target_index, target in enumerate(result["target_names"]):
            n = int(result["n_evaluated"])
            c90 = float(np.mean((cdf[:, target_index] >= 0.05) & (cdf[:, target_index] <= 0.95)))
            rows.append(
                {
                    "profile": spec.name,
                    "label": spec.label,
                    "status": "evaluated",
                    "target": target,
                    "n_evaluated": n,
                    "posterior_samples": int(posterior_samples),
                    "posterior_mean_mae": float(np.mean(np.abs(mean[:, target_index] - truth[:, target_index]))),
                    "posterior_std_mean": float(np.mean(std[:, target_index])),
                    "z_mean": float(np.mean(z[:, target_index])),
                    "z_std": float(np.std(z[:, target_index])),
                    "cdf_mean": float(np.mean(cdf[:, target_index])),
                    "C90": c90,
                    "C90_binomial_sigma": float(np.sqrt(max(c90 * (1.0 - c90), 0.0) / max(n, 1))),
                    "any_target_abs_z_gt2": any_gt2,
                }
            )
        examples[spec.name] = {"target_names": result["target_names"], "n_evaluated": int(result["n_evaluated"])}
    evaluated = sorted({row["profile"] for row in rows if row.get("status") == "evaluated"})
    strong_profiles: list[str] = []
    beta_meff_profiles: list[str] = []
    messages: list[str] = []
    for profile in evaluated:
        pr = [row for row in rows if row.get("profile") == profile and row.get("status") == "evaluated"]
        min_c90 = min(float(row["C90"]) for row in pr)
        beta_meff_min = min(float(row["C90"]) for row in pr if row["target"] in {"beta", "m_eff"})
        any_gt2 = max(float(row["any_target_abs_z_gt2"]) for row in pr)
        if min_c90 >= 0.85 and any_gt2 <= 0.15:
            strong_profiles.append(profile)
        if beta_meff_min >= 0.85 and any_gt2 <= 0.15:
            beta_meff_profiles.append(profile)
        messages.append(f"{profile}: min_C90={min_c90:.3f}, beta_m_eff_min_C90={beta_meff_min:.3f}, any>|z|2={any_gt2:.3f}")
    status = "strong_pass" if len(strong_profiles) == 3 else ("qualified_pass" if len(beta_meff_profiles) >= 2 else "needs_review")
    payload = {
        "status": status,
        "target_set": list(TARGETS),
        "target_names": list(TARGETS),
        "selected_profiles": [spec.name for spec in select_posterior_profiles()],
        "posterior_samples": int(posterior_samples),
        "max_evaluations": int(max_evaluations),
        "evaluated_profiles": evaluated,
        "strong_profiles": strong_profiles,
        "beta_m_eff_compatible_profiles": beta_meff_profiles,
        "decision_messages": messages,
        "rows": rows,
        "examples_by_profile": examples,
    }
    write_json(OUTPUT_DIR / "phase7c_posterior_eval_results.json", payload)
    write_csv(OUTPUT_DIR / "phase7c_posterior_eval_results.csv", rows)
    return payload


def stage_figures() -> dict[str, Any]:
    apply_style()
    manifests: dict[str, Any] = {}
    geom_path = OUTPUT_DIR / "phase7c_geometry_results.json"
    if geom_path.exists():
        rows = load_json(geom_path)["rows"]
        labels = [row["label"].replace(" ", "\n") for row in rows]
        x = np.arange(len(rows))
        fig, axes = plt.subplots(1, 3, figsize=(7.05, 2.35), constrained_layout=True)
        axes[0].bar(x, [row["n_pulsars"] for row in rows], color="#4C78A8")
        axes[0].set_ylabel("pulsars")
        axes[0].set_title("array scale")
        axes[1].bar(x, [row["n_pairs"] for row in rows], color="#72B7B2")
        axes[1].set_ylabel("pairs")
        axes[1].set_title("pair leverage")
        axes[2].bar(x, [row["median_toa_error_us"] for row in rows], color="#777777")
        axes[2].set_ylabel(r"median TOA error [$\mu$s]")
        axes[2].set_title("timing scale")
        for ax in axes:
            ax.set_xticks(x, labels)
            ax.grid(axis="y", alpha=0.5)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
        manifests["geometry"] = save_figure(fig, "figure_phase7c_public_array_geometry")
    forward_path = OUTPUT_DIR / "phase7c_forward_response_results.json"
    if forward_path.exists():
        rows = load_json(forward_path)["response_rows"]
        profiles = [spec.name for spec in profile_specs()]
        matrix = np.zeros((len(TARGETS), len(profiles)))
        for row in rows:
            matrix[TARGETS.index(row["target"]), profiles.index(row["profile"])] = float(row["delta"])
        for index in range(len(TARGETS)):
            scale = abs(matrix[index, 0]) if abs(matrix[index, 0]) > 0 else np.nanmax(np.abs(matrix[index]))
            if scale > 0:
                matrix[index] /= scale
        fig, ax = plt.subplots(figsize=(7.05, 2.4), constrained_layout=True)
        limit = max(1.0, float(np.nanmax(np.abs(matrix))))
        image = ax.imshow(matrix, aspect="auto", cmap="RdBu_r", vmin=-limit, vmax=limit)
        ax.set_yticks(np.arange(len(TARGETS)), [TARGET_LABELS[t] for t in TARGETS])
        ax.set_xticks(np.arange(len(profiles)), [p.replace("_public", "").replace("_forecast", "").replace("_", "\n") for p in profiles])
        ax.set_title("Coordinate response across PTA configurations")
        colorbar = fig.colorbar(image, ax=ax, fraction=0.03, pad=0.02)
        colorbar.set_label("response relative to NANOGrav")
        manifests["response"] = save_figure(fig, "figure_pta_configuration_responses")
    cap_path = OUTPUT_DIR / "phase7c_cap_sensitivity_results.json"
    noise_path = OUTPUT_DIR / "phase7c_noise_layer_results.json"
    if cap_path.exists() and noise_path.exists():
        cap_rows = load_json(cap_path)["response_rows"]
        noise_rows = load_json(noise_path)["response_rows"]
        fig, axes = plt.subplots(1, 2, figsize=(7.05, 2.55), constrained_layout=True)
        available_caps = sorted({int(row["cap"]) for row in cap_rows})
        for i, target in enumerate(TARGETS):
            cap_vals = [
                np.mean([abs(float(row["delta"])) for row in cap_rows if row["target"] == target and int(row["cap"]) == cap])
                for cap in available_caps
            ]
            cap_base = cap_vals[0] if cap_vals and cap_vals[0] > 0 else max(cap_vals) if cap_vals else 1.0
            cap_rel = [val / cap_base if cap_base > 0 else np.nan for val in cap_vals]
            axes[0].plot(available_caps, cap_rel, marker="o", color=TARGET_COLORS[target], label=TARGET_LABELS[target])
            vals2 = [
                np.mean([abs(float(row["delta"])) for row in noise_rows if row["target"] == target and row["noise_layer"] == layer])
                for layer in NOISE_LAYERS
            ]
            noise_base = vals2[0] if vals2 and vals2[0] > 0 else max(vals2) if vals2 else 1.0
            noise_rel = [val / noise_base if noise_base > 0 else np.nan for val in vals2]
            axes[1].plot(np.arange(len(NOISE_LAYERS)), noise_rel, marker="o", color=TARGET_COLORS[target])
        axes[0].set_title("Dependence on pulsar number")
        axes[0].set_xlabel("pulsars included")
        axes[0].set_ylabel("relative |response|")
        axes[1].set_title("Dependence on noise composition")
        axes[1].set_xticks(np.arange(len(NOISE_LAYERS)), [x.replace("_", "\n") for x in NOISE_LAYERS])
        axes[1].set_ylabel("relative |response|")
        axes[0].legend(loc="best")
        for ax in axes:
            ax.axhline(1.0, color="#777777", linestyle="--", linewidth=0.8)
            ax.grid(axis="y", alpha=0.5)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
        manifests["cap_noise"] = save_figure(fig, "figure_pta_response_dependence")
    eval_path = OUTPUT_DIR / "phase7c_posterior_eval_results.json"
    if eval_path.exists():
        rows = [row for row in load_json(eval_path)["rows"] if row.get("status") == "evaluated"]
        profiles = sorted({row["profile"] for row in rows})
        x = np.arange(len(profiles))
        width = 0.24
        fig, axes = plt.subplots(1, 2, figsize=(7.05, 2.55), constrained_layout=True)
        for i, target in enumerate(TARGETS):
            tr = {row["profile"]: row for row in rows if row["target"] == target}
            axes[0].bar(x + (i - 1) * width, [tr[p]["C90"] for p in profiles], width=width, color=TARGET_COLORS[target], label=TARGET_LABELS[target])
            axes[1].bar(x + (i - 1) * width, [tr[p]["z_std"] for p in profiles], width=width, color=TARGET_COLORS[target])
        axes[0].axhline(0.90, color="#777777", linestyle="--", linewidth=0.8)
        axes[1].axhline(1.0, color="#777777", linestyle="--", linewidth=0.8)
        axes[0].set_ylabel(r"$C_{90}$")
        axes[1].set_ylabel(r"$z$ score width")
        axes[0].set_title("public-array posterior coverage")
        axes[1].set_title("calibration scale")
        for ax in axes:
            ax.set_xticks(x, [p.replace("_public", "").replace("_forecast", "").replace("_", "\n") for p in profiles])
            ax.grid(axis="y", alpha=0.5)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
        axes[0].legend(loc="best")
        manifests["posterior"] = save_figure(fig, "figure_phase7c_public_array_posterior")
    write_json(OUTPUT_DIR / "phase7c_figure_manifest.json", manifests)
    return manifests


def stage_summary() -> dict[str, Any]:
    source = load_json(OUTPUT_DIR / "phase7c_public_array_metadata.json") if (OUTPUT_DIR / "phase7c_public_array_metadata.json").exists() else {}
    forward = load_json(OUTPUT_DIR / "phase7c_forward_response_results.json") if (OUTPUT_DIR / "phase7c_forward_response_results.json").exists() else {}
    cap = load_json(OUTPUT_DIR / "phase7c_cap_sensitivity_results.json") if (OUTPUT_DIR / "phase7c_cap_sensitivity_results.json").exists() else {}
    noise = load_json(OUTPUT_DIR / "phase7c_noise_layer_results.json") if (OUTPUT_DIR / "phase7c_noise_layer_results.json").exists() else {}
    posterior = load_json(OUTPUT_DIR / "phase7c_posterior_eval_results.json") if (OUTPUT_DIR / "phase7c_posterior_eval_results.json").exists() else {}
    manifests = source.get("source_manifests", {})
    parsed_public = [name for name, item in manifests.items() if str(item.get("status", "")).startswith("parsed_public")]
    non_ng_parsed = [name for name in parsed_public if name != "nanograv15_public"]
    source_status = "strong" if "nanograv15_public" in parsed_public and len(non_ng_parsed) >= 2 else ("qualified" if "nanograv15_public" in parsed_public and len(non_ng_parsed) >= 1 else "needs_review")
    forward_status = "strong" if forward.get("status") == "pass" and cap.get("status") == "pass" and noise.get("status") == "pass" else ("qualified" if forward.get("status") == "pass" else "needs_review")
    posterior_status = posterior.get("status", "pending")
    if source_status == "strong" and forward_status == "strong" and posterior_status == "strong_pass":
        status = "strong_pass"
    elif source_status in {"strong", "qualified"} and forward_status in {"strong", "qualified"} and posterior_status in {"strong_pass", "qualified_pass", "pending"}:
        status = "qualified_pass" if posterior_status != "pending" else "forward_pass_posterior_pending"
    else:
        status = "needs_review"
    rows = [
        {"component": "public_source_gate", "status": source_status, "key_result": f"parsed public profiles: {', '.join(parsed_public) or 'none'}", "manuscript_reading": "public metadata conditions the observation stress test"},
        {"component": "forward_cap_noise_gate", "status": forward_status, "key_result": f"forward={forward.get('status')}; cap={cap.get('status')}; noise={noise.get('status')}", "manuscript_reading": "public-array observation layer preserves the effective ordering" if forward_status != "needs_review" else "observation stress requires review"},
        {"component": "posterior_gate", "status": posterior_status, "key_result": "; ".join(posterior.get("decision_messages", [])), "manuscript_reading": "profile-conditioned posterior check supports the observation layer" if posterior_status == "strong_pass" else "posterior check is bounded or pending"},
    ]
    payload = {"status": status, "target_set": list(TARGETS), "rows": rows}
    write_json(OUTPUT_DIR / "phase7c_validation_table.json", payload)
    write_csv(OUTPUT_DIR / "phase7c_validation_table.csv", rows)
    summary = [
        "# Phase 7C realistic PTA observation upgrade",
        "",
        f"- status: {status}",
        f"- source gate: {source_status}",
        f"- forward/cap/noise gate: {forward_status}",
        f"- posterior gate: {posterior_status}",
        "- target set: beta, phi_eff, m_eff",
        "- interpretation: public-array metadata conditioned observation stress test for the effective-coordinate ordering.",
    ]
    (OUTPUT_DIR / "phase7c_realistic_pta_observation_upgrade_summary.md").write_text("\n".join(summary) + "\n", encoding="utf-8")
    return payload


def stage_wip() -> dict[str, Any]:
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 7C realistic PTA observation upgrade.")
    parser.add_argument("--stage", choices=("audit", "download", "parse", "profiles", "geometry", "forward", "cap", "data", "adapt", "train", "eval", "figures", "summary", "wip", "all"), default="audit")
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
    if args.stage in {"audit", "all"}:
        stage_audit()
    if args.stage in {"download", "all"}:
        stage_download()
    if args.stage in {"parse", "all"}:
        stage_parse()
    if args.stage in {"profiles", "all"}:
        write_profile_configs()
    if args.stage in {"geometry", "all"}:
        stage_geometry()
    if args.stage in {"forward", "all"}:
        stage_forward()
    if args.stage in {"cap", "all"}:
        stage_cap()
    if args.stage in {"data", "all"}:
        stage_data(train_samples=int(args.train_samples), external_samples=int(args.external_samples))
    if args.stage in {"adapt", "all"}:
        stage_adapt()
    if args.stage in {"train", "all"}:
        stage_train(device=str(args.device), epochs=int(args.epochs), posterior_samples=int(args.posterior_samples), selection_seeds=int(args.selection_seeds), max_test_evaluations=int(args.max_test_evaluations))
    if args.stage in {"eval", "all"}:
        stage_eval(device=str(args.device), posterior_samples=int(args.posterior_samples), max_evaluations=int(args.max_external_evaluations))
    if args.stage in {"figures", "all"}:
        stage_figures()
    if args.stage in {"summary", "all"}:
        stage_summary()
    if args.stage in {"wip", "all"}:
        stage_wip()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
