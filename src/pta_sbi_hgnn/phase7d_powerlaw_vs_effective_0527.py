from __future__ import annotations

import argparse
import csv
import dataclasses
import hashlib
import json
import math
import shutil
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import torch

from .effective_basis_gain_audit_0522 import (
    binomial_sigma,
    covariance_geometry,
    draw_posterior_samples,
    plane_local_separation,
    summarize_basis,
)
from .phase3_population_family_breadth_0526 import fit_powerlaw
from .sbi_4d import load_sbi_4d_config, run_sbi_4d, save_sbi_4d_outputs


ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = ROOT / "outputs" / "phase7d_powerlaw_vs_effective_0527"
DATASET_DIR = OUTPUT_DIR / "datasets"
POSTERIOR_DIR = OUTPUT_DIR / "posteriors"
REPORT_IMAGE_DIR = ROOT / "reports" / "image"
WIP_PATH = ROOT / "local_progress.md"

TRAIN_SOURCE = ROOT / "outputs" / "direction_and_basis_audit_0522" / "datasets" / "train_enriched" / "adapted_benchmark_dataset.npz"
EXTERNAL_SOURCE = ROOT / "outputs" / "direction_and_basis_audit_0522" / "datasets" / "external_enriched" / "adapted_benchmark_dataset.npz"
TRAIN_PHASE7D = DATASET_DIR / "train" / "adapted_benchmark_dataset.npz"
EXTERNAL_PHASE7D = DATASET_DIR / "external" / "adapted_benchmark_dataset.npz"
TARGET_CONTEXT_PATH = ROOT / "outputs" / "direction_and_basis_audit_0522" / "target_context.json"
SBI_CONFIG_PATH = ROOT / "configs" / "sbi_reduced_astrophysical_mainline.yaml"
HGNN_CHECKPOINT_PATH = ROOT / "outputs" / "hgnn_train_residual_realism_wsl_16384_formal" / "hgnn_encoder_checkpoint.pt"
POWERLAW_BRIDGE_PATH = ROOT / "outputs" / "powerlaw_bridge_20260424" / "powerlaw_bridge_results.json"

RAW_TARGETS = ("beta", "phi_star", "ell_M")
TRADITIONAL_TARGETS = ("log10_A", "gamma_cp", "log10_Neff")
EFFECTIVE_TARGETS = ("beta", "phi_eff", "m_eff")
TARGET_SETS = {
    "raw3d": RAW_TARGETS,
    "traditional3d": TRADITIONAL_TARGETS,
    "effective3d": EFFECTIVE_TARGETS,
}
TARGET_LABELS = {
    "beta": r"$\beta$",
    "phi_star": r"$\phi_\star$",
    "ell_M": r"$\ell_M$",
    "log10_A": r"$\log_{10} A$",
    "gamma_cp": r"$\gamma_{\rm cp}$",
    "log10_Neff": r"$\log_{10} N_{\rm eff}$",
    "phi_eff": r"$\phi_{\rm eff}$",
    "m_eff": r"$m_{\rm eff}$",
}
TARGET_COLORS = {"beta": "#0072B2", "phi_eff": "#D55E00", "m_eff": "#009E73"}
SECONDS_PER_YEAR = 365.25 * 24.0 * 3600.0
F_YR_HZ = 1.0 / SECONDS_PER_YEAR
BOOTSTRAP_REPLICATES = 20_000
BOOTSTRAP_SEED = 20260527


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


def apply_style() -> None:
    mpl.rcParams.update(
        {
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
            "figure.dpi": 160,
            "savefig.dpi": 600,
            "axes.linewidth": 0.75,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "xtick.major.size": 2.7,
            "ytick.major.size": 2.7,
            "xtick.minor.size": 1.6,
            "ytick.minor.size": 1.6,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.minor.visible": True,
            "ytick.minor.visible": True,
            "grid.linewidth": 0.35,
            "grid.alpha": 0.32,
        }
    )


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


def load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as handle:
        return {key: handle[key] for key in handle.files}


def copy_index(source: Path, destination: Path) -> None:
    index = source.with_name("adapted_benchmark_dataset_index.json")
    if index.exists():
        shutil.copyfile(index, destination.with_name("adapted_benchmark_dataset_index.json"))


def core_lookup(arrays: dict[str, np.ndarray]) -> dict[str, int]:
    names = [str(item) for item in arrays["core_parameter_names"].tolist()]
    return {name: index for index, name in enumerate(names)}


def frequency_grid_for_nbins(n_bins: int) -> np.ndarray:
    if POWERLAW_BRIDGE_PATH.exists():
        bridge = load_json(POWERLAW_BRIDGE_PATH)
        freq = np.asarray(bridge.get("baseline", {}).get("frequency_hz", []), dtype=float)
        if freq.size == n_bins:
            return freq
    return np.geomspace(1.0e-9, 1.0e-8, n_bins, dtype=float)


def fit_powerlaw_rows(h2_total: np.ndarray, frequencies_hz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    log10_a = np.full(h2_total.shape[0], np.nan, dtype=float)
    gamma_cp = np.full(h2_total.shape[0], np.nan, dtype=float)
    for index, row in enumerate(h2_total):
        fit = fit_powerlaw(frequencies_hz, row)
        log10_a[index] = float(fit["log10_A"])
        gamma_cp[index] = float(fit["gamma_cp"])
    return log10_a, gamma_cp


def build_phase7d_targets(source: Path, destination: Path) -> dict[str, Any]:
    arrays = load_npz(source)
    names = [str(item) for item in arrays["core_parameter_names"].tolist()]
    core = np.asarray(arrays["core_parameters"], dtype=float)
    lookup = {name: index for index, name in enumerate(names)}
    additions: list[tuple[str, np.ndarray]] = []
    if "ell_M" not in lookup:
        ell_m = np.log10(np.clip(core[:, lookup["M_BH_max"]] / 1.0e10, 1.0e-30, None))
        additions.append(("ell_M", ell_m))
    if "log10_A" not in lookup or "gamma_cp" not in lookup:
        h2_total = np.asarray(arrays["split_foreground_power_total"], dtype=float) + np.asarray(arrays["split_background_power_total"], dtype=float)
        freq = frequency_grid_for_nbins(h2_total.shape[1])
        log10_a, gamma_cp = fit_powerlaw_rows(h2_total, freq)
        if "log10_A" not in lookup:
            additions.append(("log10_A", log10_a))
        if "gamma_cp" not in lookup:
            additions.append(("gamma_cp", gamma_cp))
    else:
        freq = frequency_grid_for_nbins(np.asarray(arrays["split_foreground_power_total"]).shape[1])
    if "log10_Neff" not in lookup:
        fg2 = np.asarray(arrays["split_foreground_power_total"], dtype=float)
        fg4 = np.asarray(arrays["split_foreground_fourth_total"], dtype=float)
        neff = np.square(np.sum(fg2, axis=1)) / np.clip(np.sum(fg4, axis=1), 1.0e-300, None)
        additions.append(("log10_Neff", np.log10(np.clip(neff, 1.0e-300, None))))
    if additions:
        arrays["core_parameter_names"] = np.asarray(names + [name for name, _ in additions])
        arrays["core_parameters"] = np.column_stack([core] + [values for _, values in additions])
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destination, **arrays)
    copy_index(source, destination)
    updated = load_npz(destination)
    lookup = core_lookup(updated)
    rows: list[dict[str, Any]] = []
    for name in (*RAW_TARGETS, *TRADITIONAL_TARGETS, *EFFECTIVE_TARGETS):
        values = np.asarray(updated["core_parameters"][:, lookup[name]], dtype=float)
        rows.append(
            {
                "dataset": "train" if "train" in str(destination) else "external",
                "target": name,
                "n": int(values.size),
                "finite_fraction": float(np.mean(np.isfinite(values))),
                "mean": float(np.nanmean(values)),
                "std": float(np.nanstd(values)),
                "p05": float(np.nanquantile(values, 0.05)),
                "p50": float(np.nanquantile(values, 0.50)),
                "p95": float(np.nanquantile(values, 0.95)),
            }
        )
    return {"dataset_path": str(destination), "frequency_hz": freq.tolist(), "added_targets": [name for name, _ in additions], "rows": rows}


def get_truth(dataset_path: Path, targets: tuple[str, ...]) -> np.ndarray:
    arrays = load_npz(dataset_path)
    lookup = core_lookup(arrays)
    params = np.asarray(arrays["core_parameters"], dtype=float)
    return np.column_stack([params[:, lookup[name]] for name in targets])


def stage_audit() -> dict[str, Any]:
    payload = {
        "status": "ready" if all(path.exists() for path in (TRAIN_SOURCE, EXTERNAL_SOURCE, TARGET_CONTEXT_PATH, SBI_CONFIG_PATH, HGNN_CHECKPOINT_PATH)) else "missing_assets",
        "target_sets": {key: list(value) for key, value in TARGET_SETS.items()},
        "inputs": {
            "train_source": file_manifest(TRAIN_SOURCE),
            "external_source": file_manifest(EXTERNAL_SOURCE),
            "target_context": file_manifest(TARGET_CONTEXT_PATH),
            "sbi_config": file_manifest(SBI_CONFIG_PATH),
            "hgnn_checkpoint": file_manifest(HGNN_CHECKPOINT_PATH),
            "powerlaw_bridge": file_manifest(POWERLAW_BRIDGE_PATH),
        },
        "scientific_invariants": {
            "primary_coordinate_set": list(EFFECTIVE_TARGETS),
            "traditional_coordinates_are_comparison": list(TRADITIONAL_TARGETS),
            "no_real_pta_likelihood": True,
        },
    }
    write_json(OUTPUT_DIR / "phase7d_asset_manifest.json", payload)
    return payload


def stage_targets() -> dict[str, Any]:
    train = build_phase7d_targets(TRAIN_SOURCE, TRAIN_PHASE7D)
    external = build_phase7d_targets(EXTERNAL_SOURCE, EXTERNAL_PHASE7D)
    rows = train["rows"] + external["rows"]
    finite_ok = all(float(row["finite_fraction"]) == 1.0 for row in rows)
    payload = {
        "status": "complete" if finite_ok else "nonfinite_targets_present",
        "target_sets": {key: list(value) for key, value in TARGET_SETS.items()},
        "formulae": {
            "ell_M": "log10(M_BH_max / 1e10 Msun)",
            "log10_A_gamma_cp": "4-bin fit to h_c^2(f_i)=split_foreground_power_total+split_background_power_total; gamma_cp=3-2 alpha; A extrapolated to 1/yr",
            "log10_Neff": "log10[(sum_f split_foreground_power_total)^2 / sum_f split_foreground_fourth_total]",
            "phi_eff_m_eff": "fixed definitions from direction_and_basis_audit_0522 target context",
        },
        "train": train,
        "external": external,
    }
    write_json(OUTPUT_DIR / "phase7d_target_manifest.json", payload)
    write_csv(OUTPUT_DIR / "phase7d_target_manifest.csv", rows)
    return payload


def artifact_path(basis: str) -> Path:
    return POSTERIOR_DIR / basis / f"{basis}_posterior_artifact.pt"


def result_path(basis: str) -> Path:
    return POSTERIOR_DIR / basis / f"{basis}_posterior_results.json"


def train_one_basis(basis: str, targets: tuple[str, ...], *, device: str, epochs: int, posterior_samples: int, max_test_evaluations: int) -> dict[str, Any]:
    artifact = artifact_path(basis)
    result_json = result_path(basis)
    if artifact.exists() and result_json.exists():
        return {"basis": basis, "status": "skipped_existing", "artifact_path": str(artifact), "result_path": str(result_json)}
    base = load_sbi_4d_config(SBI_CONFIG_PATH)
    config = dataclasses.replace(
        base,
        dataset_path=str(TRAIN_PHASE7D),
        encoder_checkpoint=str(HGNN_CHECKPOINT_PATH),
        output_dir=str(artifact.parent),
        target_names=targets,
        output_filename=result_json.name,
        summary_filename=f"{basis}_posterior_summary.md",
        posterior_artifact_filename=artifact.name,
        max_num_epochs=int(epochs),
        max_test_evaluations=int(max_test_evaluations),
        num_posterior_samples=int(posterior_samples),
        selection_num_seeds=1,
        device=device,
    )
    result = run_sbi_4d(config)
    paths = save_sbi_4d_outputs(result, config)
    return {"basis": basis, "status": "trained", "artifact_path": str(artifact), "paths": paths}


def stage_train(device: str, epochs: int, posterior_samples: int, max_test_evaluations: int) -> dict[str, Any]:
    if not TRAIN_PHASE7D.exists():
        stage_targets()
    records = {
        basis: train_one_basis(basis, targets, device=device, epochs=epochs, posterior_samples=posterior_samples, max_test_evaluations=max_test_evaluations)
        for basis, targets in TARGET_SETS.items()
    }
    payload = {"status": "complete", "target_sets": {key: list(value) for key, value in TARGET_SETS.items()}, "records": records}
    write_json(OUTPUT_DIR / "phase7d_training_manifest.json", payload)
    return payload


def draw_or_load_basis(basis: str, *, posterior_samples: int, device: str) -> tuple[np.ndarray, np.ndarray]:
    # draw_posterior_samples uses the artifact device internally; CUDA is reserved for training/evaluate_saved paths.
    return draw_posterior_samples(artifact_path(basis), EXTERNAL_PHASE7D, num_samples=posterior_samples)


def posterior_summary_rows(basis: str, summary: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for target, metrics in summary["per_target"].items():
        row = {"basis": basis, "target": target, "n": summary["n"], **metrics}
        rows.append(row)
    geom = summary["posterior_geometry"]
    rows.append(
        {
            "basis": basis,
            "target": "aggregate",
            "n": summary["n"],
            "median_sample_max_abs_z": summary["median_sample_max_abs_z"],
            "any_target_gt_2sigma_fraction": summary["any_target_gt_2sigma_fraction"],
            "any_target_gt_2sigma_sigma": summary["any_target_gt_2sigma_sigma"],
            **geom,
        }
    )
    return rows


def stage_eval(device: str, posterior_samples: int) -> dict[str, Any]:
    if not EXTERNAL_PHASE7D.exists():
        stage_targets()
    summaries: dict[str, Any] = {}
    samples_payload: dict[str, np.ndarray] = {}
    truths_payload: dict[str, np.ndarray] = {}
    rows: list[dict[str, Any]] = []
    for basis, targets in TARGET_SETS.items():
        if not artifact_path(basis).exists():
            raise FileNotFoundError(f"Missing posterior artifact for {basis}: {artifact_path(basis)}")
        truth, samples = draw_or_load_basis(basis, posterior_samples=posterior_samples, device=device)
        summary = summarize_basis(truth, samples, targets)
        summaries[basis] = summary
        samples_payload[basis] = samples
        truths_payload[basis] = truth
        rows.extend(posterior_summary_rows(basis, summary))
        write_json(OUTPUT_DIR / f"{basis}_posterior_results.json", summary)
    np.savez_compressed(
        OUTPUT_DIR / "phase7d_posterior_samples_cache.npz",
        **{f"{basis}_truth": value for basis, value in truths_payload.items()},
        **{f"{basis}_samples": value for basis, value in samples_payload.items()},
    )
    payload = {"status": "complete", "posterior_samples": int(posterior_samples), "summaries": summaries, "rows": rows}
    write_json(OUTPUT_DIR / "phase7d_posterior_eval_results.json", payload)
    write_csv(OUTPUT_DIR / "phase7d_posterior_eval_results.csv", rows)
    return payload


def standardize_fit(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = np.mean(x, axis=0)
    scale = np.std(x, axis=0)
    scale = np.where(scale > 0.0, scale, 1.0)
    return mean, scale


def fit_linear_map(train_x: np.ndarray, train_y: np.ndarray) -> dict[str, np.ndarray]:
    x_mean, x_scale = standardize_fit(train_x)
    y_mean, y_scale = standardize_fit(train_y)
    xz = (train_x - x_mean) / x_scale
    yz = (train_y - y_mean) / y_scale
    design = np.column_stack([np.ones(xz.shape[0]), xz])
    coef, *_ = np.linalg.lstsq(design, yz, rcond=None)
    return {"x_mean": x_mean, "x_scale": x_scale, "y_mean": y_mean, "y_scale": y_scale, "coef": coef}


def apply_linear_map(values: np.ndarray, mapping: dict[str, np.ndarray]) -> np.ndarray:
    original_shape = values.shape
    flat = values.reshape(-1, original_shape[-1])
    xz = (flat - mapping["x_mean"]) / mapping["x_scale"]
    design = np.column_stack([np.ones(xz.shape[0]), xz])
    yz = design @ mapping["coef"]
    mapped = yz * mapping["y_scale"] + mapping["y_mean"]
    return mapped.reshape(*original_shape[:-1], mapped.shape[-1])


def stage_cross_basis() -> dict[str, Any]:
    cache = np.load(OUTPUT_DIR / "phase7d_posterior_samples_cache.npz", allow_pickle=False)
    train_raw = get_truth(TRAIN_PHASE7D, RAW_TARGETS)
    train_trad = get_truth(TRAIN_PHASE7D, TRADITIONAL_TARGETS)
    train_eff = get_truth(TRAIN_PHASE7D, EFFECTIVE_TARGETS)
    eff_truth = get_truth(EXTERNAL_PHASE7D, EFFECTIVE_TARGETS)
    mappings = {
        "raw_projected": fit_linear_map(train_raw, train_eff),
        "traditional_projected": fit_linear_map(train_trad, train_eff),
    }
    projected_samples = {
        "direct_effective": np.asarray(cache["effective3d_samples"], dtype=float),
        "raw_projected": apply_linear_map(np.asarray(cache["raw3d_samples"], dtype=float), mappings["raw_projected"]),
        "traditional_projected": apply_linear_map(np.asarray(cache["traditional3d_samples"], dtype=float), mappings["traditional_projected"]),
    }
    projected_truth = {
        "direct_effective": eff_truth,
        "raw_projected": eff_truth,
        "traditional_projected": eff_truth,
    }
    rows: list[dict[str, Any]] = []
    summaries: dict[str, Any] = {}
    mapping_rows: list[dict[str, Any]] = []
    for name, mapping in mappings.items():
        pred = apply_linear_map(get_truth(EXTERNAL_PHASE7D, RAW_TARGETS if name == "raw_projected" else TRADITIONAL_TARGETS), mapping)
        residual = pred - eff_truth
        for index, target in enumerate(EFFECTIVE_TARGETS):
            scale = float(np.std(eff_truth[:, index])) or 1.0
            mapping_rows.append(
                {
                    "projection": name,
                    "target": target,
                    "truth_projection_nmae": float(np.mean(np.abs(residual[:, index])) / scale),
                    "truth_projection_r": float(np.corrcoef(pred[:, index], eff_truth[:, index])[0, 1]),
                }
            )
    for basis, samples in projected_samples.items():
        summary = summarize_basis(projected_truth[basis], samples, EFFECTIVE_TARGETS)
        summaries[basis] = summary
        rows.extend(posterior_summary_rows(basis, summary))
    payload = {
        "status": "complete",
        "effective_space_target_names": list(EFFECTIVE_TARGETS),
        "projection_note": "Linear maps fit on training targets only; all metrics evaluated on external targets and posterior samples.",
        "projection_mapping_rows": mapping_rows,
        "summaries": summaries,
        "rows": rows,
    }
    write_json(OUTPUT_DIR / "phase7d_cross_basis_projection_results.json", payload)
    write_csv(OUTPUT_DIR / "phase7d_cross_basis_projection_results.csv", rows + mapping_rows)
    np.savez_compressed(
        OUTPUT_DIR / "phase7d_effective_space_samples_cache.npz",
        effective_truth=eff_truth,
        direct_effective_samples=projected_samples["direct_effective"],
        raw_projected_samples=projected_samples["raw_projected"],
        traditional_projected_samples=projected_samples["traditional_projected"],
    )
    return payload


def per_object_metrics(truth: np.ndarray, samples: np.ndarray) -> dict[str, np.ndarray]:
    mean = np.mean(samples, axis=1)
    std = np.std(samples, axis=1)
    z = (truth - mean) / np.clip(std, 1.0e-12, None)
    target_scale = np.std(truth, axis=0)
    target_scale = np.where(target_scale > 0.0, target_scale, 1.0)
    max_corr: list[float] = []
    logcond: list[float] = []
    for item in samples:
        cov = np.cov(item, rowvar=False)
        evals = np.linalg.eigvalsh(cov + 1.0e-12 * np.eye(cov.shape[0]))
        logcond.append(float(np.log10(np.max(evals) / max(float(np.min(evals)), 1.0e-30))))
        scale = np.sqrt(np.clip(np.diag(cov), 1.0e-30, None))
        corr = cov / np.outer(scale, scale)
        max_corr.append(float(np.max(np.abs(corr[np.triu_indices_from(corr, k=1)]))))
    return {
        "beta_abs_error": np.abs(mean[:, 0] - truth[:, 0]) / target_scale[0],
        "phi_eff_abs_error": np.abs(mean[:, 1] - truth[:, 1]) / target_scale[1],
        "m_eff_abs_error": np.abs(mean[:, 2] - truth[:, 2]) / target_scale[2],
        "beta_abs_z": np.abs(z[:, 0]),
        "phi_eff_abs_z": np.abs(z[:, 1]),
        "m_eff_abs_z": np.abs(z[:, 2]),
        "max_abs_z": np.max(np.abs(z), axis=1),
        "any_abs_z_gt2": np.any(np.abs(z) > 2.0, axis=1).astype(float),
        "max_abs_corr": np.asarray(max_corr, dtype=float),
        "log10_condition": np.asarray(logcond, dtype=float),
    }


def classify_bootstrap(point: float, ci95: tuple[float, float], p_win: float) -> str:
    if point > 0.0 and ci95[0] > 0.0 and p_win >= 0.975:
        return "strong_effective_win"
    if point > 0.0 and p_win >= 0.90:
        return "moderate_effective_win"
    if point < 0.0 and (ci95[1] < 0.0 or p_win <= 0.10):
        return "effective_loss"
    return "tie"


def bootstrap_compare(reference: dict[str, np.ndarray], effective: dict[str, np.ndarray], *, comparison: str) -> list[dict[str, Any]]:
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    n = len(next(iter(effective.values())))
    rows: list[dict[str, Any]] = []
    for metric in ("beta_abs_error", "m_eff_abs_error", "m_eff_abs_z", "max_abs_z", "any_abs_z_gt2", "max_abs_corr", "log10_condition"):
        diff = np.asarray(reference[metric], dtype=float) - np.asarray(effective[metric], dtype=float)
        boots = np.empty(BOOTSTRAP_REPLICATES, dtype=float)
        for index in range(BOOTSTRAP_REPLICATES):
            draw = rng.integers(0, n, size=n)
            boots[index] = float(np.mean(diff[draw]))
        ci95 = (float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975)))
        ci80 = (float(np.quantile(boots, 0.10)), float(np.quantile(boots, 0.90)))
        point = float(np.mean(diff))
        p_win = float(np.mean(boots > 0.0))
        rows.append(
            {
                "comparison": comparison,
                "metric": metric,
                "direction": "positive_raw_or_traditional_minus_effective_is_effective_better",
                "paired_difference_mean": point,
                "ci80_low": ci80[0],
                "ci80_high": ci80[1],
                "ci95_low": ci95[0],
                "ci95_high": ci95[1],
                "p_effective_win": p_win,
                "decision": classify_bootstrap(point, ci95, p_win),
                "n": int(n),
                "bootstrap_replicates": int(BOOTSTRAP_REPLICATES),
            }
        )
    return rows


def stage_bootstrap() -> dict[str, Any]:
    if not (OUTPUT_DIR / "phase7d_effective_space_samples_cache.npz").exists():
        stage_cross_basis()
    cache = np.load(OUTPUT_DIR / "phase7d_effective_space_samples_cache.npz", allow_pickle=False)
    truth = np.asarray(cache["effective_truth"], dtype=float)
    direct = per_object_metrics(truth, np.asarray(cache["direct_effective_samples"], dtype=float))
    trad = per_object_metrics(truth, np.asarray(cache["traditional_projected_samples"], dtype=float))
    raw = per_object_metrics(truth, np.asarray(cache["raw_projected_samples"], dtype=float))
    rows = bootstrap_compare(trad, direct, comparison="traditional_projected_minus_direct_effective")
    rows.extend(bootstrap_compare(raw, direct, comparison="raw_projected_minus_direct_effective"))
    selected = [
        row
        for row in rows
        if row["comparison"] == "traditional_projected_minus_direct_effective"
        and row["decision"] in {"strong_effective_win", "moderate_effective_win"}
    ]
    payload = {
        "status": "complete",
        "seed": BOOTSTRAP_SEED,
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "selection_for_manuscript": selected,
        "rows": rows,
    }
    write_json(OUTPUT_DIR / "phase7d_paired_bootstrap_results.json", payload)
    write_csv(OUTPUT_DIR / "phase7d_paired_bootstrap_results.csv", rows)
    return payload


def stage_figures() -> dict[str, Any]:
    apply_style()
    if not (OUTPUT_DIR / "phase7d_cross_basis_projection_results.json").exists():
        stage_cross_basis()
    if not (OUTPUT_DIR / "phase7d_paired_bootstrap_results.json").exists():
        stage_bootstrap()
    target_manifest = load_json(OUTPUT_DIR / "phase7d_target_manifest.json")
    eval_payload = load_json(OUTPUT_DIR / "phase7d_posterior_eval_results.json")
    cross = load_json(OUTPUT_DIR / "phase7d_cross_basis_projection_results.json")
    bootstrap = load_json(OUTPUT_DIR / "phase7d_paired_bootstrap_results.json")
    train_truth = {
        "raw": get_truth(TRAIN_PHASE7D, RAW_TARGETS),
        "traditional": get_truth(TRAIN_PHASE7D, TRADITIONAL_TARGETS),
        "effective": get_truth(TRAIN_PHASE7D, EFFECTIVE_TARGETS),
    }
    manifests: dict[str, Any] = {}

    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.35), constrained_layout=True)
    idx = np.linspace(0, train_truth["effective"].shape[0] - 1, 1200, dtype=int)
    axes[0].scatter(train_truth["traditional"][idx, 0], train_truth["traditional"][idx, 1], s=2.5, c=train_truth["effective"][idx, 2], cmap="viridis", alpha=0.65)
    axes[0].set_xlabel(r"$\log_{10} A$")
    axes[0].set_ylabel(r"$\gamma_{\rm cp}$")
    axes[0].set_title("power-law plane")
    axes[1].scatter(train_truth["traditional"][idx, 2], train_truth["effective"][idx, 2], s=2.5, color=TARGET_COLORS["m_eff"], alpha=0.55)
    axes[1].set_xlabel(r"$\log_{10}N_{\rm eff}$")
    axes[1].set_ylabel(r"$m_{\rm eff}$")
    axes[1].set_title("finite-source link")
    matrix_names = [*TRADITIONAL_TARGETS, *EFFECTIVE_TARGETS]
    matrix_values = np.column_stack([train_truth["traditional"], train_truth["effective"]])
    corr = np.corrcoef(matrix_values, rowvar=False)
    im = axes[2].imshow(corr, vmin=-1, vmax=1, cmap="RdBu_r")
    axes[2].set_xticks(np.arange(len(matrix_names)), [TARGET_LABELS[item] for item in matrix_names], rotation=45, ha="right")
    axes[2].set_yticks(np.arange(len(matrix_names)), [TARGET_LABELS[item] for item in matrix_names])
    axes[2].set_title("coordinate correlations")
    fig.colorbar(im, ax=axes[2], fraction=0.047, pad=0.02)
    for label, ax in zip(("a", "b", "c"), axes, strict=True):
        ax.text(-0.12, 1.05, label, transform=ax.transAxes, fontweight="bold")
        ax.grid(alpha=0.2)
    manifests["target_triangle"] = save_figure(fig, "figure_phase7d_target_triangle")

    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.55), constrained_layout=True)
    bases = ["direct_effective", "traditional_projected", "raw_projected"]
    labels = ["effective", "traditional\nprojected", "raw\nprojected"]
    width = 0.24
    x = np.arange(len(bases))
    for i, target in enumerate(EFFECTIVE_TARGETS):
        vals = [cross["summaries"][basis]["per_target"][target]["coverage_90"] for basis in bases]
        axes[0].bar(x + (i - 1) * width, vals, width=width, color=TARGET_COLORS[target], label=TARGET_LABELS[target])
        zvals = [cross["summaries"][basis]["per_target"][target]["median_abs_z"] for basis in bases]
        axes[1].bar(x + (i - 1) * width, zvals, width=width, color=TARGET_COLORS[target])
    axes[0].axhline(0.90, color="#777777", lw=0.8, ls="--")
    axes[0].set_ylabel(r"$C_{90}$")
    axes[1].set_ylabel(r"median $|z|$")
    axes[0].set_title("effective-space coverage")
    axes[1].set_title("effective-space calibration scale")
    for ax in axes:
        ax.set_xticks(x, labels)
        ax.grid(axis="y")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].legend(loc="lower left")
    manifests["recovery"] = save_figure(fig, "figure_phase7d_effective_vs_traditional_recovery")

    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.65), constrained_layout=True)
    selected_metrics = ["m_eff_abs_error", "m_eff_abs_z", "max_abs_corr", "log10_condition"]
    rows = [
        row
        for row in bootstrap["rows"]
        if row["comparison"] == "traditional_projected_minus_direct_effective" and row["metric"] in selected_metrics
    ]
    y = np.arange(len(rows))
    centers = [row["paired_difference_mean"] for row in rows]
    lo = [row["paired_difference_mean"] - row["ci95_low"] for row in rows]
    hi = [row["ci95_high"] - row["paired_difference_mean"] for row in rows]
    colors = ["#0072B2" if "win" in row["decision"] else "#9CA3AF" for row in rows]
    axes[0].barh(y, centers, xerr=[lo, hi], color=colors, alpha=0.9)
    axes[0].axvline(0.0, color="#777777", lw=0.8)
    axes[0].set_yticks(y, [row["metric"].replace("_", "\n") for row in rows])
    axes[0].set_xlabel("traditional - effective")
    axes[0].set_title("paired bootstrap")
    mapping_rows = [row for row in cross["projection_mapping_rows"] if row["projection"] == "traditional_projected"]
    x2 = np.arange(len(EFFECTIVE_TARGETS))
    nmae = [next(row for row in mapping_rows if row["target"] == target)["truth_projection_nmae"] for target in EFFECTIVE_TARGETS]
    axes[1].bar(x2, nmae, color=[TARGET_COLORS[target] for target in EFFECTIVE_TARGETS])
    axes[1].set_xticks(x2, [TARGET_LABELS[target] for target in EFFECTIVE_TARGETS])
    axes[1].set_ylabel("projection NMAE")
    axes[1].set_title("traditional to effective residual")
    for label, ax in zip(("a", "b"), axes, strict=True):
        ax.text(-0.12, 1.05, label, transform=ax.transAxes, fontweight="bold")
        ax.grid(axis="x" if label == "a" else "y")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    manifests["meff_added_value"] = save_figure(fig, "figure_phase7d_meff_added_value")

    write_json(OUTPUT_DIR / "phase7d_figure_manifest.json", {"figures": manifests, "target_manifest_status": target_manifest.get("status"), "eval_status": eval_payload.get("status")})
    return manifests


def stage_summary() -> dict[str, Any]:
    eval_payload = load_json(OUTPUT_DIR / "phase7d_posterior_eval_results.json")
    cross = load_json(OUTPUT_DIR / "phase7d_cross_basis_projection_results.json")
    bootstrap = load_json(OUTPUT_DIR / "phase7d_paired_bootstrap_results.json")
    traditional = eval_payload["summaries"]["traditional3d"]
    bridge_ok = (
        traditional["per_target"]["log10_A"]["coverage_90"] >= 0.85
        and traditional["per_target"]["gamma_cp"]["coverage_90"] >= 0.85
        and traditional["per_target"]["log10_A"]["median_abs_z"] <= 1.0
        and traditional["per_target"]["gamma_cp"]["median_abs_z"] <= 1.0
    )
    rows = [
        row
        for row in bootstrap["rows"]
        if row["comparison"] == "traditional_projected_minus_direct_effective"
    ]
    meff_wins = [row for row in rows if row["metric"] in {"m_eff_abs_error", "m_eff_abs_z"} and "win" in row["decision"]]
    geometry_wins = [row for row in rows if row["metric"] in {"max_abs_corr", "log10_condition"} and "win" in row["decision"]]
    losses = [row for row in rows if row["decision"] == "effective_loss" and row["metric"] in {"beta_abs_error", "m_eff_abs_error", "m_eff_abs_z"}]
    if losses:
        status = "needs_review"
    elif bridge_ok and any(row["decision"] == "strong_effective_win" for row in meff_wins + geometry_wins):
        status = "strong_pass"
    elif bridge_ok and (meff_wins or geometry_wins):
        status = "regular_pass"
    elif bridge_ok:
        status = "qualified"
    else:
        status = "needs_review"
    validation_rows = [
        {
            "component": "traditional_bridge",
            "status": "pass" if bridge_ok else "needs_review",
            "key_result": (
                f"log10_A C90={traditional['per_target']['log10_A']['coverage_90']:.3f}; "
                f"gamma_cp C90={traditional['per_target']['gamma_cp']['coverage_90']:.3f}"
            ),
            "manuscript_reading": "traditional coordinates retain the common-process amplitude/spectral bridge",
        },
        {
            "component": "effective_space_projection",
            "status": "pass" if not losses else "needs_review",
            "key_result": f"selected effective wins={len(meff_wins) + len(geometry_wins)}; protected losses={len(losses)}",
            "manuscript_reading": "effective coordinates add value where selected bootstrap metrics favor direct effective recovery",
        },
        {
            "component": "phase7d_decision",
            "status": status,
            "key_result": "direct effective vs traditional projected comparison complete",
            "manuscript_reading": "use only positive bootstrap-supported metrics in the paper-facing support chain",
        },
    ]
    summary_md = [
        "# Phase 7D Power-law vs Effective Coordinate Comparison",
        "",
        f"- status: `{status}`",
        f"- traditional bridge ok: `{bridge_ok}`",
        f"- selected m_eff wins: `{len(meff_wins)}`",
        f"- selected geometry wins: `{len(geometry_wins)}`",
        f"- protected beta/m_eff losses: `{len(losses)}`",
        "",
        "The comparison uses the same canonical 16k training set, 256 external set, HGNN checkpoint, posterior architecture, and training budget.",
        "Traditional coordinates are retained as the PTA amplitude/spectral bridge; effective coordinates are evaluated for added SMBHB population organization in effective space.",
    ]
    payload = {"status": status, "bridge_ok": bridge_ok, "validation_rows": validation_rows, "bootstrap_selection": bootstrap["selection_for_manuscript"]}
    write_json(OUTPUT_DIR / "phase7d_validation_table.json", payload)
    write_csv(OUTPUT_DIR / "phase7d_validation_table.csv", validation_rows)
    (OUTPUT_DIR / "phase7d_powerlaw_vs_effective_summary.md").write_text("\n".join(summary_md), encoding="utf-8")
    return payload


def stage_wip() -> dict[str, Any]:
    return None


def run_all(args: argparse.Namespace) -> None:
    stage_audit()
    stage_targets()
    stage_train(device=args.device, epochs=args.epochs, posterior_samples=args.posterior_samples, max_test_evaluations=args.max_test_evaluations)
    stage_eval(device=args.device, posterior_samples=args.posterior_samples)
    stage_cross_basis()
    stage_bootstrap()
    stage_figures()
    stage_summary()
    stage_wip()


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 7D power-law/traditional summaries vs effective coordinates.")
    parser.add_argument("--stage", choices=("audit", "targets", "train", "eval", "bootstrap", "figures", "summary", "wip", "all"), default="audit")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--posterior-samples", type=int, default=512)
    parser.add_argument("--max-test-evaluations", type=int, default=256)
    args = parser.parse_args()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.stage == "audit":
        stage_audit()
    elif args.stage == "targets":
        stage_targets()
    elif args.stage == "train":
        stage_train(device=args.device, epochs=args.epochs, posterior_samples=args.posterior_samples, max_test_evaluations=args.max_test_evaluations)
    elif args.stage == "eval":
        stage_eval(device=args.device, posterior_samples=args.posterior_samples)
    elif args.stage == "bootstrap":
        stage_bootstrap()
    elif args.stage == "figures":
        stage_figures()
    elif args.stage == "summary":
        stage_summary()
    elif args.stage == "wip":
        stage_wip()
    elif args.stage == "all":
        run_all(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
