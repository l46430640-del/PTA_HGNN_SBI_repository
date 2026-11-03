from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import re
import shutil
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = ROOT / "outputs" / "phase6a_public_effective_application_0526"
REPORT_IMAGE_DIR = ROOT / "reports" / "image"
WIP_PATH = ROOT / "local_progress.md"

FREE_SPECTRUM_ZIP = (
    ROOT
    / "outputs"
    / "phase4a_public_pta_bridge_0526"
    / "public_sources"
    / "NANOGrav15yr_KDE-FreeSpectra_v1.0.0.zip"
)
PHASE4A_BRIDGE = ROOT / "outputs" / "phase4a_public_pta_bridge_0526" / "public_common_process_bridge_results.json"
PHASE4A_PROJECTION = ROOT / "outputs" / "phase4a_public_pta_bridge_0526" / "effective_direction_projection_results.json"
PHASE5A_VALIDATION = ROOT / "outputs" / "phase5a_data_gap_closure_0526" / "phase5a_validation_table.json"

TARGETS = ("beta", "phi_eff", "m_eff")
TARGET_LABELS = {
    "beta": r"$\beta$",
    "phi_eff": r"$\phi_{\rm eff}$",
    "m_eff": r"$m_{\rm eff}$",
}
TARGET_COLORS = {"beta": "#0072B2", "phi_eff": "#D55E00", "m_eff": "#009E73"}
PRIMARY_MODEL = "30f_fs{hd}_ceffyl"
BIN_CHOICES = (4, 8, 12)
AMPLITUDE_TREATMENTS = ("fixed", "marginalized")
THETA_GRID = np.linspace(-3.0, 3.0, 301)
THETA_GRID_2D = np.linspace(-3.0, 3.0, 61)
OFFSET_GRID = np.linspace(-4.0, 4.0, 161)
SLOPE_PER_GAMMA = -0.5


@dataclass(frozen=True)
class PublicKDEModel:
    name: str
    freqs_hz: np.ndarray
    grid: np.ndarray
    log_density: np.ndarray
    quantile_rows: list[dict[str, float]]


def to_jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, Path):
        return str(value)
    return value


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(to_jsonable(payload), indent=2, sort_keys=True), encoding="utf-8")


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys: list[str] = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in keys})


def file_manifest(path: Path) -> dict[str, Any]:
    record: dict[str, Any] = {"path": str(path), "exists": path.exists()}
    if not path.exists() or not path.is_file():
        return record
    stat = path.stat()
    record.update({"size_bytes": int(stat.st_size), "mtime_ns": int(stat.st_mtime_ns)})
    h = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    record["sha256"] = h.hexdigest()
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
            "xtick.labelsize": 6.2,
            "ytick.labelsize": 6.2,
            "legend.fontsize": 6.0,
            "axes.edgecolor": "#596170",
            "axes.labelcolor": "#151515",
            "xtick.color": "#596170",
            "ytick.color": "#596170",
            "text.color": "#151515",
            "axes.linewidth": 0.65,
            "xtick.major.width": 0.65,
            "ytick.major.width": 0.65,
            "grid.color": "#E8EBF0",
            "grid.linewidth": 0.45,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def logsumexp(values: np.ndarray, axis: int | None = None) -> np.ndarray:
    vmax = np.nanmax(values, axis=axis, keepdims=True)
    out = vmax + np.log(np.nansum(np.exp(values - vmax), axis=axis, keepdims=True))
    return np.squeeze(out, axis=axis)


def normalized_density(log_density: np.ndarray, grid: np.ndarray) -> np.ndarray:
    finite = np.isfinite(log_density)
    if not np.any(finite):
        return np.full_like(grid, np.nan, dtype=float)
    shifted = np.where(finite, log_density, -np.inf) - np.nanmax(log_density[finite])
    density = np.exp(shifted)
    norm = np.trapz(density, grid)
    if not np.isfinite(norm) or norm <= 0:
        return np.full_like(grid, np.nan, dtype=float)
    return density / norm


def density_quantiles(log_density: np.ndarray, grid: np.ndarray, probs: tuple[float, ...]) -> list[float]:
    density = normalized_density(log_density, grid)
    if np.any(~np.isfinite(density)):
        return [float("nan") for _ in probs]
    increments = 0.5 * (density[:-1] + density[1:]) * np.diff(grid)
    cdf = np.insert(np.cumsum(increments), 0, 0.0)
    cdf = cdf / cdf[-1]
    return [float(np.interp(prob, cdf, grid)) for prob in probs]


def smooth_log_density_rows(log_density: np.ndarray, window: int = 21) -> np.ndarray:
    if window <= 1:
        return np.asarray(log_density, dtype=float)
    kernel = np.ones(window, dtype=float) / float(window)
    rows = []
    for row in np.asarray(log_density, dtype=float):
        finite = np.isfinite(row)
        if not np.any(finite):
            rows.append(row)
            continue
        shifted = np.where(finite, row, -np.inf) - np.nanmax(row[finite])
        density = np.exp(shifted)
        smooth = np.convolve(density, kernel, mode="same")
        smooth = np.maximum(smooth, 1.0e-300)
        rows.append(np.log(smooth))
    return np.asarray(rows, dtype=float)


def load_public_models() -> dict[str, PublicKDEModel]:
    if not FREE_SPECTRUM_ZIP.exists():
        raise FileNotFoundError(FREE_SPECTRUM_ZIP)
    models: dict[str, PublicKDEModel] = {}
    with zipfile.ZipFile(FREE_SPECTRUM_ZIP) as archive:
        names = archive.namelist()
        model_names = sorted({name.split("/")[0] for name in names if name.endswith("density.npy")})
        for model in model_names:
            freqs = np.load(io.BytesIO(archive.read(f"{model}/freqs.npy")))
            grid = np.load(io.BytesIO(archive.read(f"{model}/log10rhogrid.npy")))
            density = np.load(io.BytesIO(archive.read(f"{model}/density.npy")))
            if density.ndim == 3:
                density = density[0]
            rows = []
            for index, row in enumerate(density):
                q05, q16, q50, q84, q95 = density_quantiles(np.asarray(row, dtype=float), grid, (0.05, 0.16, 0.5, 0.84, 0.95))
                rows.append(
                    {
                        "bin": int(index),
                        "frequency_hz": float(freqs[index]),
                        "log10rho_q05": q05,
                        "log10rho_q16": q16,
                        "log10rho_q50": q50,
                        "log10rho_q84": q84,
                        "log10rho_q95": q95,
                        "log10rho_mode": float(grid[int(np.nanargmax(row))]),
                    }
                )
            models[model] = PublicKDEModel(
                name=model,
                freqs_hz=np.asarray(freqs, dtype=float),
                grid=np.asarray(grid, dtype=float),
                log_density=smooth_log_density_rows(np.asarray(density, dtype=float), window=21),
                quantile_rows=rows,
            )
    return models


def bridge_vectors() -> dict[str, dict[str, float]]:
    payload = load_json(PHASE4A_PROJECTION)
    out: dict[str, dict[str, float]] = {}
    for row in payload["rows"]:
        target = row["target"]
        out[target] = {
            "d_log10_A": float(row["d_log10_A"]),
            "d_gamma_cp": float(row["d_gamma_cp"]),
            "d_log10rho_slope": SLOPE_PER_GAMMA * float(row["d_gamma_cp"]),
        }
    return out


def fit_public_median_line(model: PublicKDEModel, n_bins: int) -> dict[str, float]:
    rows = model.quantile_rows[:n_bins]
    freq = np.asarray([row["frequency_hz"] for row in rows], dtype=float)
    y = np.asarray([row["log10rho_q50"] for row in rows], dtype=float)
    x = np.log10(freq / np.exp(np.mean(np.log(freq))))
    slope, intercept = np.polyfit(x, y, deg=1)
    return {
        "n_bins": int(n_bins),
        "frequency_min_hz": float(np.min(freq)),
        "frequency_max_hz": float(np.max(freq)),
        "log10rho_intercept": float(intercept),
        "d_log10rho_d_log10f": float(slope),
        "x_ref_log10_hz": float(np.log10(np.exp(np.mean(np.log(freq))))),
    }


def evaluate_loglike(
    model: PublicKDEModel,
    n_bins: int,
    theta: dict[str, float],
    amplitude_treatment: str,
    vectors: dict[str, dict[str, float]],
) -> float:
    rows = model.quantile_rows[:n_bins]
    freqs = np.asarray([row["frequency_hz"] for row in rows], dtype=float)
    fit = fit_public_median_line(model, n_bins)
    x = np.log10(freqs) - fit["x_ref_log10_hz"]
    amp_shift = sum(float(theta.get(target, 0.0)) * vectors[target]["d_log10_A"] for target in TARGETS)
    slope_shift = sum(float(theta.get(target, 0.0)) * vectors[target]["d_log10rho_slope"] for target in TARGETS)
    base = fit["log10rho_intercept"] + fit["d_log10rho_d_log10f"] * x + amp_shift + slope_shift * x
    log_rows = []
    offsets = np.asarray([0.0], dtype=float) if amplitude_treatment == "fixed" else OFFSET_GRID
    for offset in offsets:
        log_prob = 0.0
        prediction = base + offset
        for index, pred in enumerate(prediction):
            row = model.log_density[index]
            if pred < model.grid[0] or pred > model.grid[-1]:
                log_prob += -1.0e6
            else:
                log_prob += float(np.interp(pred, model.grid, row))
        log_rows.append(log_prob)
    if amplitude_treatment == "fixed":
        return float(log_rows[0])
    return float(logsumexp(np.asarray(log_rows, dtype=float)) - math.log(len(offsets)))


def posterior_interval(grid: np.ndarray, loglike: np.ndarray) -> dict[str, float]:
    shifted = loglike - np.nanmax(loglike)
    weights = np.exp(shifted)
    weights = weights / np.nansum(weights)
    cdf = np.cumsum(weights)
    def q(prob: float) -> float:
        return float(np.interp(prob, cdf, grid))
    mode = float(grid[int(np.nanargmax(loglike))])
    zero_ll = float(np.interp(0.0, grid, loglike))
    max_ll = float(np.nanmax(loglike))
    uniform = np.full_like(weights, 1.0 / len(weights), dtype=float)
    kl = float(np.nansum(weights * np.log(np.maximum(weights, 1.0e-300) / uniform)))
    return {
        "mode": mode,
        "median": q(0.5),
        "q05": q(0.05),
        "q16": q(0.16),
        "q84": q(0.84),
        "q95": q(0.95),
        "ci68_width": q(0.84) - q(0.16),
        "ci90_width": q(0.95) - q(0.05),
        "max_minus_zero_loglike": max_ll - zero_ll,
        "kl_to_uniform_nats": kl,
        "peak_loglike": max_ll,
    }


def run_scans(models: dict[str, PublicKDEModel]) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    vectors = bridge_vectors()
    one_d_rows: list[dict[str, Any]] = []
    two_d_rows: list[dict[str, Any]] = []
    grid_payload: dict[str, np.ndarray] = {"theta_grid_1d": THETA_GRID, "theta_grid_2d": THETA_GRID_2D}
    model_order = [PRIMARY_MODEL] + [name for name in sorted(models) if name != PRIMARY_MODEL]
    for model_name in model_order:
        model = models[model_name]
        for n_bins in BIN_CHOICES:
            for treatment in AMPLITUDE_TREATMENTS:
                for target in TARGETS:
                    loglike = np.asarray(
                        [
                            evaluate_loglike(model, n_bins, {target: float(theta)}, treatment, vectors)
                            for theta in THETA_GRID
                        ],
                        dtype=float,
                    )
                    loglike -= np.nanmax(loglike)
                    stats = posterior_interval(THETA_GRID, loglike)
                    row = {
                        "model": model_name,
                        "n_bins": int(n_bins),
                        "amplitude_treatment": treatment,
                        "scan_type": "1d",
                        "target": target,
                        **stats,
                    }
                    one_d_rows.append(row)
                    key = safe_key(f"loglike_1d__{model_name}__{n_bins}__{treatment}__{target}")
                    grid_payload[key] = loglike
                if not (model_name == PRIMARY_MODEL and n_bins == 8 and treatment == "marginalized"):
                    continue
                for left, right in (("beta", "phi_eff"), ("beta", "m_eff"), ("phi_eff", "m_eff")):
                    values = np.empty((len(THETA_GRID_2D), len(THETA_GRID_2D)), dtype=float)
                    for i, a in enumerate(THETA_GRID_2D):
                        for j, b in enumerate(THETA_GRID_2D):
                            values[i, j] = evaluate_loglike(
                                model,
                                n_bins,
                                {left: float(a), right: float(b)},
                                treatment,
                                vectors,
                            )
                    values -= np.nanmax(values)
                    center = float(values[np.argmin(np.abs(THETA_GRID_2D)), np.argmin(np.abs(THETA_GRID_2D))])
                    max_index = np.unravel_index(int(np.nanargmax(values)), values.shape)
                    two_d_rows.append(
                        {
                            "model": model_name,
                            "n_bins": int(n_bins),
                            "amplitude_treatment": treatment,
                            "scan_type": "2d",
                            "plane": f"{left}-{right}",
                            "mode_left": float(THETA_GRID_2D[max_index[0]]),
                            "mode_right": float(THETA_GRID_2D[max_index[1]]),
                            "max_minus_zero_loglike": float(0.0 - center),
                        }
                    )
                    key = safe_key(f"loglike_2d__{model_name}__{n_bins}__{treatment}__{left}_{right}")
                    grid_payload[key] = values
    payload = {
        "status": "complete",
        "target_set": list(TARGETS),
        "bridge_vectors": vectors,
        "slope_mapping_convention": "d_log10rho/d_log10f shift = -0.5 d_gamma_cp; public log10rho amplitude is treated as an observational summary coordinate",
        "scan_grid": {
            "theta_min": float(THETA_GRID[0]),
            "theta_max": float(THETA_GRID[-1]),
            "n_theta_1d": int(len(THETA_GRID)),
            "n_theta_2d": int(len(THETA_GRID_2D)),
            "offset_min": float(OFFSET_GRID[0]),
            "offset_max": float(OFFSET_GRID[-1]),
            "n_offset": int(len(OFFSET_GRID)),
        },
        "one_d_rows": one_d_rows,
        "two_d_rows": two_d_rows,
    }
    return payload, grid_payload


def safe_key(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]+", "_", value)


def classify_result(scan_payload: dict[str, Any]) -> dict[str, Any]:
    rows = scan_payload["one_d_rows"]
    primary = [
        row
        for row in rows
        if row["model"] == PRIMARY_MODEL and row["n_bins"] == 8 and row["amplitude_treatment"] == "marginalized"
    ]
    robust: dict[str, dict[str, Any]] = {}
    for target in TARGETS:
        target_rows = [row for row in rows if row["target"] == target]
        nonflat = [
            row
            for row in target_rows
            if float(row["ci90_width"]) <= 3.0 or float(row["kl_to_uniform_nats"]) >= 0.10
        ]
        excludes_zero = [
            row
            for row in target_rows
            if float(row["q05"]) > 0.0 or float(row["q95"]) < 0.0 or float(row["max_minus_zero_loglike"]) >= 1.5
        ]
        robust[target] = {
            "n_cases": len(target_rows),
            "n_nonflat_cases": len(nonflat),
            "nonflat_fraction": len(nonflat) / max(len(target_rows), 1),
            "n_excludes_or_prefers_away_from_zero": len(excludes_zero),
            "away_from_zero_fraction": len(excludes_zero) / max(len(target_rows), 1),
        }
    beta_primary = next(row for row in primary if row["target"] == "beta")
    meff_primary = next(row for row in primary if row["target"] == "m_eff")
    primary_by_target = {row["target"]: row for row in primary}
    edge_safe = {
        target: (float(row["q05"]) > -2.75 and float(row["q95"]) < 2.75)
        for target, row in primary_by_target.items()
    }
    any_high_impact = any(
        item["nonflat_fraction"] >= 0.75
        and item["away_from_zero_fraction"] >= 0.50
        and edge_safe.get(target, False)
        for target, item in robust.items()
    )
    if any_high_impact:
        status = "high_impact_success"
        reading = "public free-spectrum summaries give a robust effective-coordinate preference away from the fiducial bridge"
    elif robust["beta"]["nonflat_fraction"] >= 0.50 and float(beta_primary["ci90_width"]) < 5.5:
        status = "regular_paper_fallback"
        reading = (
            "public summaries constrain amplitude/spectral combinations and show slope pressure in the beta/phi_eff bridge, "
            "but the strongest preferences are edge-sensitive and do not justify a standalone real-data effective-coordinate posterior claim"
        )
    else:
        status = "fail_safe_fallback"
        reading = "public-summary likelihood is too weak or too convention-dependent for a new data claim"
    if float(meff_primary["ci90_width"]) > 5.0:
        meff_reading = "m_eff remains weak in public free-spectrum-only likelihood, consistent with its finite-source/high-mass interpretation"
    else:
        meff_reading = "m_eff shows some public-spectrum sensitivity but still requires finite-source summaries for physical interpretation"
    return {
        "overall_status": status,
        "primary_case": {
            "model": PRIMARY_MODEL,
            "n_bins": 8,
            "amplitude_treatment": "marginalized",
            "rows": primary,
            "edge_safe_by_target": edge_safe,
        },
        "robustness_by_target": robust,
        "manuscript_reading": reading,
        "m_eff_reading": meff_reading,
        "decision_policy": (
            "high-impact only if a predeclared target is non-flat in >=75% of cases and prefers away from zero in >=50%; "
            "otherwise use regular-paper or fail-safe fallback"
        ),
    }


def write_asset_manifest(models: dict[str, PublicKDEModel]) -> dict[str, Any]:
    bridge = load_json(PHASE4A_BRIDGE) if PHASE4A_BRIDGE.exists() else {}
    available = []
    for name, model in models.items():
        available.append(
            {
                "model": name,
                "n_frequency_bins": int(len(model.freqs_hz)),
                "frequency_min_hz": float(np.min(model.freqs_hz)),
                "frequency_max_hz": float(np.max(model.freqs_hz)),
                "log10rho_grid_min": float(np.min(model.grid)),
                "log10rho_grid_max": float(np.max(model.grid)),
            }
        )
    payload = {
        "status": "complete",
        "created_unix": time.time(),
        "scope": "public free-spectrum summary application; not a full PTA timing likelihood and not a real-data posterior over beta, phi_eff, m_eff",
        "target_set": list(TARGETS),
        "inputs": {
            "free_spectrum_zip": file_manifest(FREE_SPECTRUM_ZIP),
            "phase4a_bridge": file_manifest(PHASE4A_BRIDGE),
            "phase4a_projection": file_manifest(PHASE4A_PROJECTION),
            "phase5a_validation": file_manifest(PHASE5A_VALIDATION),
        },
        "public_models": available,
        "phase4a_status": bridge.get("status", "unknown"),
        "optional_ceffyl_ptarcade_cross_check": "skipped; direct KDE-array evaluation used to avoid installing a full analysis stack for this bounded application",
    }
    write_json(OUTPUT_DIR / "phase6a_public_asset_manifest.json", payload)
    write_csv(OUTPUT_DIR / "public_kde_model_manifest.csv", available)
    return payload


def flatten_results(scan_payload: dict[str, Any], validation: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for row in scan_payload["one_d_rows"]:
        rows.append({"component": "one_d_scan", **row})
    for row in scan_payload["two_d_rows"]:
        rows.append({"component": "two_d_scan", **row})
    for target, item in validation["robustness_by_target"].items():
        rows.append({"component": "robustness_summary", "target": target, **item})
    return rows


def plot_phase6a(models: dict[str, PublicKDEModel], scan_payload: dict[str, Any], validation: dict[str, Any]) -> dict[str, Any]:
    apply_style()
    primary_model = models[PRIMARY_MODEL]
    rows = primary_model.quantile_rows[:8]
    freq = np.asarray([row["frequency_hz"] for row in rows], dtype=float)
    q16 = np.asarray([row["log10rho_q16"] for row in rows], dtype=float)
    q50 = np.asarray([row["log10rho_q50"] for row in rows], dtype=float)
    q84 = np.asarray([row["log10rho_q84"] for row in rows], dtype=float)
    fit = fit_public_median_line(primary_model, 8)
    x = np.log10(freq) - fit["x_ref_log10_hz"]
    line = fit["log10rho_intercept"] + fit["d_log10rho_d_log10f"] * x
    one_d = [
        row
        for row in scan_payload["one_d_rows"]
        if row["model"] == PRIMARY_MODEL and row["n_bins"] == 8 and row["amplitude_treatment"] == "marginalized"
    ]
    robustness = validation["robustness_by_target"]
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.35), constrained_layout=True)
    ax = axes[0]
    ax.fill_between(freq * 1.0e9, q16, q84, color="#0072B2", alpha=0.18, lw=0)
    ax.plot(freq * 1.0e9, q50, color="#0072B2", lw=1.1, marker="o", ms=2.4)
    ax.plot(freq * 1.0e9, line, color="#151515", lw=0.9, ls=(0, (3, 2)))
    ax.set_xscale("log")
    ax.set_xlabel(r"$f$ (nHz)")
    ax.set_ylabel(r"public $\log_{10}\rho$")
    ax.set_title("public free spectrum")
    ax.grid(True, axis="y")
    ax = axes[1]
    ypos = np.arange(len(TARGETS))[::-1]
    rows_by_target = {row["target"]: row for row in one_d}
    for y, target in zip(ypos, TARGETS):
        row = rows_by_target[target]
        color = TARGET_COLORS[target]
        ax.plot([row["q05"], row["q95"]], [y, y], color=color, lw=2.0, alpha=0.35)
        ax.plot([row["q16"], row["q84"]], [y, y], color=color, lw=4.0, solid_capstyle="round")
        ax.plot(row["mode"], y, marker="o", ms=3.5, color=color)
        if row["q05"] <= -2.99:
            ax.text(-3.05, y, r"$\leftarrow$", color=color, ha="right", va="center", fontsize=8)
        if row["q95"] >= 2.95:
            ax.text(3.05, y, r"$\rightarrow$", color=color, ha="left", va="center", fontsize=8)
    ax.axvline(0.0, color="#6B7280", lw=0.7)
    ax.set_xlim(-3.25, 3.25)
    ax.set_yticks(ypos, [TARGET_LABELS[target] for target in TARGETS])
    ax.set_xlabel("effective-coordinate displacement")
    ax.set_title("primary public scan")
    ax.grid(True, axis="x")
    ax = axes[2]
    xbar = np.arange(len(TARGETS))
    nonflat = [robustness[target]["nonflat_fraction"] for target in TARGETS]
    away = [robustness[target]["away_from_zero_fraction"] for target in TARGETS]
    width = 0.34
    ax.bar(xbar - width / 2, nonflat, width=width, color=[TARGET_COLORS[t] for t in TARGETS], alpha=0.80, label="non-flat")
    ax.bar(xbar + width / 2, away, width=width, color="#9BA3AF", label="away from zero")
    ax.axhline(0.75, color="#151515", lw=0.7, ls=(0, (3, 2)))
    ax.set_xticks(xbar, [TARGET_LABELS[t] for t in TARGETS])
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("robustness fraction")
    ax.set_title("decision diagnostics")
    ax.legend(loc="upper right", handlelength=1.2)
    ax.grid(True, axis="y")
    paths = []
    for suffix in ("pdf", "png"):
        path = OUTPUT_DIR / f"figure_phase6a_public_effective_application.{suffix}"
        fig.savefig(path, dpi=600 if suffix == "png" else None)
        paths.append(path)
        REPORT_IMAGE_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, REPORT_IMAGE_DIR / path.name)
    plt.close(fig)
    manifest = {"figure": "figure_phase6a_public_effective_application", "outputs": [file_manifest(path) for path in paths]}
    write_json(OUTPUT_DIR / "figure_phase6a_public_effective_application_manifest.json", manifest)
    return manifest


def update_wip(validation: dict[str, Any]) -> None:
    return None


def write_validation(scan_payload: dict[str, Any], validation: dict[str, Any]) -> dict[str, Any]:
    rows = [
        {
            "component": "public_kde_parse",
            "status": "pass",
            "key_result": "direct KDE arrays parsed from NANOGrav 15yr free-spectrum archive",
            "manuscript_use": "public-summary application only",
        },
        {
            "component": "effective_likelihood_scan",
            "status": validation["overall_status"],
            "key_result": validation["manuscript_reading"],
            "manuscript_use": "high-impact claim only if robust away-from-zero criterion is met",
        },
        {
            "component": "m_eff_public_spectrum",
            "status": "qualified",
            "key_result": validation["m_eff_reading"],
            "manuscript_use": "supports finite-source complementarity, not a public free-spectrum constraint on m_eff",
        },
    ]
    payload = {"overall_status": validation["overall_status"], "rows": rows, **validation}
    write_json(OUTPUT_DIR / "public_effective_application_validation.json", payload)
    write_csv(OUTPUT_DIR / "public_effective_application_validation.csv", rows)
    write_csv(OUTPUT_DIR / "public_effective_likelihood_results.csv", flatten_results(scan_payload, validation))
    write_json(OUTPUT_DIR / "public_effective_likelihood_results.json", scan_payload)
    return payload


def run_all() -> dict[str, Any]:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    models = load_public_models()
    manifest = write_asset_manifest(models)
    scan_payload, grid_payload = run_scans(models)
    np.savez_compressed(OUTPUT_DIR / "public_effective_scan_grid.npz", **grid_payload)
    validation = classify_result(scan_payload)
    validation_payload = write_validation(scan_payload, validation)
    figure = plot_phase6a(models, scan_payload, validation)
    update_wip(validation)
    summary = {
        "status": validation["overall_status"],
        "asset_manifest": str(OUTPUT_DIR / "phase6a_public_asset_manifest.json"),
        "likelihood_results": str(OUTPUT_DIR / "public_effective_likelihood_results.json"),
        "scan_grid": str(OUTPUT_DIR / "public_effective_scan_grid.npz"),
        "validation": str(OUTPUT_DIR / "public_effective_application_validation.json"),
        "figure": figure,
        "n_public_models": len(manifest["public_models"]),
    }
    write_json(OUTPUT_DIR / "phase6a_run_summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 6A public free-spectrum effective-coordinate application.")
    parser.add_argument("stage", nargs="?", default="all", choices=("all", "parse", "scan", "figures"))
    args = parser.parse_args()
    if args.stage == "parse":
        models = load_public_models()
        write_asset_manifest(models)
        print(json.dumps({"status": "parsed", "models": sorted(models)}, indent=2))
    elif args.stage == "scan":
        models = load_public_models()
        write_asset_manifest(models)
        scan_payload, grid_payload = run_scans(models)
        np.savez_compressed(OUTPUT_DIR / "public_effective_scan_grid.npz", **grid_payload)
        validation = classify_result(scan_payload)
        write_validation(scan_payload, validation)
        print(json.dumps(to_jsonable(validation), indent=2))
    elif args.stage == "figures":
        models = load_public_models()
        scan_payload = load_json(OUTPUT_DIR / "public_effective_likelihood_results.json")
        validation = load_json(OUTPUT_DIR / "public_effective_application_validation.json")
        plot_phase6a(models, scan_payload, validation)
    else:
        print(json.dumps(to_jsonable(run_all()), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
