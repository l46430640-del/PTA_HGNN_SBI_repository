from __future__ import annotations

import csv
import hashlib
import json
import math
import shutil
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
from .effective_manifold_robustness import (
    build_higher_resolution_config,
    evaluate_effective_response_scans,
    summarize_grid_resolution_response,
)
from .grid import build_grids
from .lss_field import generate_lss_field
from .modulation import apply_lss_modulation
from .parameter_response_figure import m_eff_track_points
from .population_model import compute_population_terms
from .splitter import split_foreground_background


ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = ROOT / "outputs" / "phase1_benchmark_validation_0522"
REPORT_IMAGE_DIR = ROOT / "reports" / "image"

TRAIN_DATASET_PATH = ROOT / "outputs" / "residual_v1_realism_wsl_16384" / "residual_v1_pilot_dataset_merged.npz"
EXTERNAL_DATASET_PATH = ROOT / "outputs" / "residual_v1_realism_wsl_test_256" / "residual_v1_pilot_dataset.npz"
DIRECT_EFFECTIVE_ARTIFACT_PATH = (
    ROOT
    / "outputs"
    / "direction_and_basis_audit_0522"
    / "effective3d_direct"
    / "effective3d_direct_posterior_artifact.pt"
)
DIRECT_EFFECTIVE_RESULTS_PATH = (
    ROOT / "outputs" / "direction_and_basis_audit_0522" / "effective3d_direct" / "effective3d_posterior_results.json"
)
TARGET_CONTEXT_PATH = ROOT / "outputs" / "direction_and_basis_audit_0522" / "target_context.json"
ADAPTED_TRAIN_PATH = (
    ROOT / "outputs" / "direction_and_basis_audit_0522" / "datasets" / "train_enriched" / "adapted_benchmark_dataset.npz"
)
ADAPTED_EXTERNAL_PATH = (
    ROOT / "outputs" / "direction_and_basis_audit_0522" / "datasets" / "external_enriched" / "adapted_benchmark_dataset.npz"
)
CONFIG_PATH = ROOT / "configs" / "prototype_realism_minimal.yaml"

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


@dataclass(frozen=True)
class TargetContext:
    beta_mean: float
    beta_std: float
    phi_mean: float
    phi_std: float
    logm_mean: float
    logm_std: float
    phi_eff_phi_weight: float
    phi_eff_beta_weight: float
    m_eff_phi_weight: float
    m_eff_logm_weight: float


def to_jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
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
        copied[suffix] = str(target)
    return {"output_pdf": str(paths["pdf"]), "output_png": str(paths["png"]), **{f"report_{k}": v for k, v in copied.items()}}


def sha256_manifest(path: Path) -> dict[str, Any]:
    exists = path.exists()
    item: dict[str, Any] = {"path": str(path), "exists": exists}
    if not exists:
        return item
    stat = path.stat()
    item.update({"size_bytes": int(stat.st_size), "mtime_ns": int(stat.st_mtime_ns)})
    if stat.st_size <= 128 * 1024 * 1024:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        item.update({"hash_mode": "full_sha256", "sha256": digest})
        return item
    h = hashlib.sha256()
    with path.open("rb") as handle:
        head = handle.read(8 * 1024 * 1024)
        handle.seek(max(stat.st_size - 8 * 1024 * 1024, 0))
        tail = handle.read(8 * 1024 * 1024)
    h.update(head)
    h.update(tail)
    item.update({"hash_mode": "head_tail_8MiB_sha256", "sha256": h.hexdigest()})
    return item


def load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as handle:
        return {key: handle[key] for key in handle.files}


def load_target_context(path: Path = TARGET_CONTEXT_PATH) -> TargetContext:
    payload = load_json(path)
    return TargetContext(
        beta_mean=float(payload["beta_mean"]),
        beta_std=float(payload["beta_std"]),
        phi_mean=float(payload["phi_star_mean"]),
        phi_std=float(payload["phi_star_std"]),
        logm_mean=float(payload["ell_M_mean"]),
        logm_std=float(payload["ell_M_std"]),
        phi_eff_phi_weight=float(payload["phi_eff_weights"]["phi_star"]),
        phi_eff_beta_weight=float(payload["phi_eff_weights"]["beta"]),
        m_eff_phi_weight=float(payload["m_eff_weights"]["phi_star"]),
        m_eff_logm_weight=float(payload["m_eff_weights"]["ell_M"]),
    )


def effective_targets_from_core(core: np.ndarray, names: np.ndarray, context: TargetContext) -> np.ndarray:
    lookup = {str(name): i for i, name in enumerate(names.tolist())}
    beta = core[:, lookup["beta"]]
    phi = core[:, lookup["phi_star"]]
    ell_m = np.log10(np.clip(core[:, lookup["M_BH_max"]] / MASS_PIVOT_MSUN, 1.0e-30, None))
    z_beta = (beta - context.beta_mean) / context.beta_std
    z_phi = (phi - context.phi_mean) / context.phi_std
    z_logm = (ell_m - context.logm_mean) / context.logm_std
    phi_eff = context.phi_eff_phi_weight * z_phi + context.phi_eff_beta_weight * z_beta
    m_eff = context.m_eff_phi_weight * z_phi + context.m_eff_logm_weight * z_logm
    return np.column_stack([beta, phi_eff, m_eff])


def make_asset_manifest() -> dict[str, Any]:
    assets = {
        "training_residual_dataset": TRAIN_DATASET_PATH,
        "external_residual_dataset": EXTERNAL_DATASET_PATH,
        "direct_effective_posterior_artifact": DIRECT_EFFECTIVE_ARTIFACT_PATH,
        "direct_effective_posterior_results": DIRECT_EFFECTIVE_RESULTS_PATH,
        "target_context": TARGET_CONTEXT_PATH,
        "adapted_train_summary_dataset": ADAPTED_TRAIN_PATH,
        "adapted_external_summary_dataset": ADAPTED_EXTERNAL_PATH,
        "base_config": CONFIG_PATH,
    }
    manifest = {name: sha256_manifest(path) for name, path in assets.items()}
    with np.load(TRAIN_DATASET_PATH, allow_pickle=False) as train, np.load(EXTERNAL_DATASET_PATH, allow_pickle=False) as ext:
        manifest["dataset_shapes"] = {
            "training_core_parameters": list(train["core_parameters"].shape),
            "external_core_parameters": list(ext["core_parameters"].shape),
            "external_pulsars": int(ext["pulsar_names"].shape[0]) if "pulsar_names" in ext.files else None,
            "external_sky_pixels": int(ext["sky_dirs"].shape[0]) if "sky_dirs" in ext.files else None,
        }
    posterior = load_json(DIRECT_EFFECTIVE_RESULTS_PATH)
    manifest["posterior_target_names"] = list(posterior["target_names"])
    manifest["target_set_passes_gate"] = list(posterior["target_names"]) == list(TARGETS)
    return {"status": "complete", "assets": manifest}


def normal_cdf(x: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.vectorize(math.erf)(x / math.sqrt(2.0)))


def posterior_calibration() -> dict[str, Any]:
    payload = load_json(DIRECT_EFFECTIVE_RESULTS_PATH)
    examples = payload["posterior_examples"]
    truth = np.asarray(examples["truth"], dtype=float)
    mean = np.asarray(examples["posterior_mean"], dtype=float)
    std = np.asarray(examples["posterior_std"], dtype=float)
    cdf = np.asarray(examples["posterior_cdf_at_truth"], dtype=float)
    z = (truth - mean) / np.maximum(std, 1.0e-30)
    nominals = [0.50, 0.68, 0.80, 0.90, 0.95]
    rows: list[dict[str, Any]] = []
    csv_rows: list[dict[str, Any]] = []
    pass_90_flags: list[bool] = []
    for index, target in enumerate(TARGETS):
        curve = []
        for nominal in nominals:
            lo = (1.0 - nominal) / 2.0
            hi = (1.0 + nominal) / 2.0
            empirical = float(np.mean((cdf[:, index] >= lo) & (cdf[:, index] <= hi)))
            sigma_nominal = math.sqrt(nominal * (1.0 - nominal) / truth.shape[0])
            sigma_empirical = math.sqrt(max(empirical * (1.0 - empirical), 0.0) / truth.shape[0])
            within_2sigma = abs(empirical - nominal) <= 2.0 * sigma_nominal
            if nominal == 0.90:
                pass_90_flags.append(within_2sigma)
            curve_row = {
                "nominal": nominal,
                "empirical": empirical,
                "binomial_sigma": sigma_empirical,
                "sigma_to_nominal": sigma_nominal,
                "within_2sigma_to_nominal": bool(within_2sigma),
            }
            curve.append(curve_row)
            csv_rows.append({"target": target, **curve_row})
        sorted_cdf = np.sort(cdf[:, index])
        expected = (np.arange(sorted_cdf.size) + 0.5) / sorted_cdf.size
        rows.append(
            {
                "target": target,
                "n": int(truth.shape[0]),
                "cdf_mean": float(np.mean(cdf[:, index])),
                "cdf_std": float(np.std(cdf[:, index])),
                "cdf_ks_uniform": float(np.max(np.abs(sorted_cdf - expected))),
                "z_mean": float(np.mean(z[:, index])),
                "z_std": float(np.std(z[:, index])),
                "fraction_abs_z_gt_2": float(np.mean(np.abs(z[:, index]) > 2.0)),
                "truth_std": float(np.std(truth[:, index])),
                "median_posterior_width": float(np.median(std[:, index])),
                "contraction_truth_std_over_median_width": float(
                    np.std(truth[:, index]) / max(float(np.median(std[:, index])), 1.0e-30)
                ),
                "coverage_curve": curve,
                "cdf_values": cdf[:, index],
                "z_values": z[:, index],
            }
        )
    status = "pass" if all(pass_90_flags) else "qualified"
    return {
        "status": status,
        "status_rule": "pass if all three targets have empirical 90% central coverage within 2 binomial sigma of 0.90",
        "n": int(truth.shape[0]),
        "target_names": TARGETS,
        "source_file": str(DIRECT_EFFECTIVE_RESULTS_PATH),
        "rows": rows,
        "csv_rows": csv_rows,
    }


def write_calibration_csv(result: dict[str, Any]) -> None:
    path = OUTPUT_DIR / "posterior_calibration_results.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "target",
                "nominal",
                "empirical",
                "binomial_sigma",
                "sigma_to_nominal",
                "within_2sigma_to_nominal",
            ],
        )
        writer.writeheader()
        writer.writerows(result["csv_rows"])


def summary_handles(arrays: dict[str, np.ndarray]) -> tuple[np.ndarray, list[str]]:
    fg_h2 = np.asarray(arrays["split_foreground_power_total"], dtype=float)
    bg_h2 = np.asarray(arrays["split_background_power_total"], dtype=float)
    fg_h4 = np.asarray(arrays["split_foreground_fourth_total"], dtype=float)
    total_h2_freq = fg_h2 + bg_h2
    total_h2 = np.sum(total_h2_freq, axis=1)
    total_h4 = np.sum(fg_h4, axis=1)
    cross = np.asarray(arrays["total_cross_power_pairs"], dtype=float)
    angular = np.asarray(arrays["angular_pair_features"], dtype=float).reshape(total_h2.shape[0], -1)
    contrast = np.asarray(arrays["anisotropy_contrast_per_frequency"], dtype=float)
    residual_rms = np.asarray(arrays["total_residual_rms_per_pulsar"], dtype=float)
    handles = np.column_stack(
        [
            np.log10(np.maximum(total_h2, 1.0e-300)),
            np.log10(np.maximum(total_h4, 1.0e-300)),
            np.log10(np.maximum(total_h2**2 / np.maximum(total_h4, 1.0e-300), 1.0e-300)),
            np.sum(fg_h2, axis=1) / np.maximum(total_h2, 1.0e-300),
            total_h2_freq[:, -1] / np.maximum(total_h2, 1.0e-300),
            np.mean(cross, axis=1),
            np.sqrt(np.mean(np.square(cross), axis=1)),
            np.mean(contrast, axis=1),
            np.sqrt(np.mean(np.square(angular), axis=1)),
            np.mean(residual_rms, axis=1),
        ]
    )
    labels = [
        "log10_total_H2",
        "log10_foreground_H4",
        "log10_Neff_proxy",
        "foreground_power_fraction",
        "high_frequency_power_fraction",
        "cross_power_mean",
        "cross_power_rms",
        "anisotropy_contrast_mean",
        "angular_pair_rms",
        "residual_rms_mean",
    ]
    return handles, labels


def standardize(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = np.mean(values, axis=0)
    scale = np.std(values, axis=0)
    scale = np.where(scale > 0.0, scale, 1.0)
    return (values - mean) / scale, mean, scale


def design_matrix(theta: np.ndarray, mean: np.ndarray, scale: np.ndarray) -> np.ndarray:
    z = (theta - mean) / scale
    return np.column_stack([np.ones(z.shape[0]), z])


def fit_ridge_linear(theta: np.ndarray, summaries: np.ndarray, ridge: float = 1.0e-3) -> dict[str, np.ndarray]:
    x_mean = np.mean(theta, axis=0)
    x_scale = np.std(theta, axis=0)
    x_scale = np.where(x_scale > 0.0, x_scale, 1.0)
    y_z, y_mean, y_scale = standardize(summaries)
    x = design_matrix(theta, x_mean, x_scale)
    penalty = np.eye(x.shape[1]) * ridge
    penalty[0, 0] = 0.0
    weights = np.linalg.solve(x.T @ x + penalty, x.T @ y_z)
    residual = y_z - x @ weights
    residual_std = np.std(residual, axis=0)
    residual_std = np.where(residual_std > 1.0e-6, residual_std, 1.0e-6)
    return {
        "x_mean": x_mean,
        "x_scale": x_scale,
        "y_mean": y_mean,
        "y_scale": y_scale,
        "weights": weights,
        "residual_std": residual_std,
    }


def predict_summary_z(theta: np.ndarray, model: dict[str, np.ndarray]) -> np.ndarray:
    return design_matrix(theta, model["x_mean"], model["x_scale"]) @ model["weights"]


def summary_predictive_check() -> dict[str, Any]:
    context = load_target_context()
    train = load_npz(ADAPTED_TRAIN_PATH)
    external = load_npz(ADAPTED_EXTERNAL_PATH)
    train_theta = effective_targets_from_core(train["core_parameters"], train["core_parameter_names"], context)
    train_summary, labels = summary_handles(train)
    external_summary, _ = summary_handles(external)
    model = fit_ridge_linear(train_theta, train_summary)
    posterior = load_json(DIRECT_EFFECTIVE_RESULTS_PATH)["posterior_examples"]
    mean = np.asarray(posterior["posterior_mean"], dtype=float)
    std = np.asarray(posterior["posterior_std"], dtype=float)
    rng = np.random.default_rng(20260522)
    n_draws = 512
    draws = rng.normal(loc=mean[:, None, :], scale=np.maximum(std[:, None, :], 1.0e-12), size=(mean.shape[0], n_draws, mean.shape[1]))
    flat_draws = draws.reshape(-1, mean.shape[1])
    pred_z = predict_summary_z(flat_draws, model).reshape(mean.shape[0], n_draws, -1)
    pred_mean = np.mean(pred_z, axis=1)
    pred_std = np.sqrt(np.var(pred_z, axis=1) + model["residual_std"][None, :] ** 2)
    obs_z = (external_summary - model["y_mean"]) / model["y_scale"]
    residual_z = (obs_z - pred_mean) / np.maximum(pred_std, 1.0e-6)
    rows = []
    for i, label in enumerate(labels):
        rows.append(
            {
                "summary": label,
                "median_abs_z": float(np.median(np.abs(residual_z[:, i]))),
                "mean_abs_z": float(np.mean(np.abs(residual_z[:, i]))),
                "fraction_abs_z_lt1": float(np.mean(np.abs(residual_z[:, i]) < 1.0)),
                "fraction_abs_z_lt2": float(np.mean(np.abs(residual_z[:, i]) < 2.0)),
                "cdf_ks_uniform": float(
                    np.max(
                        np.abs(
                            np.sort(normal_cdf(residual_z[:, i]))
                            - (np.arange(residual_z.shape[0]) + 0.5) / residual_z.shape[0]
                        )
                    )
                ),
            }
        )
    per_sample_radius = np.sqrt(np.mean(residual_z**2, axis=1))
    median_abs_z = float(np.median(np.abs(residual_z)))
    fraction_abs_z_lt2 = float(np.mean(np.abs(residual_z) < 2.0))
    status = "pass" if median_abs_z <= 1.5 and fraction_abs_z_lt2 >= 0.80 else "qualified"
    return {
        "status": status,
        "diagnostic_kind": "linear_summary_space_check",
        "status_rule": "pass if global median |z| <= 1.5 and global fraction |z|<2 >= 0.80",
        "n": int(mean.shape[0]),
        "n_draws_per_object": int(n_draws),
        "summary_labels": labels,
        "global_median_abs_z": median_abs_z,
        "global_fraction_abs_z_lt2": fraction_abs_z_lt2,
        "median_sample_mahalanobis_radius": float(np.median(per_sample_radius)),
        "p84_sample_mahalanobis_radius": float(np.quantile(per_sample_radius, 0.84)),
        "rows": rows,
        "source_files": {
            "train": str(ADAPTED_TRAIN_PATH),
            "external": str(ADAPTED_EXTERNAL_PATH),
            "posterior": str(DIRECT_EFFECTIVE_RESULTS_PATH),
        },
    }


def write_summary_predictive_csv(result: dict[str, Any]) -> None:
    path = OUTPUT_DIR / "summary_predictive_check_results.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(result["rows"][0].keys()))
        writer.writeheader()
        writer.writerows(result["rows"])


def config_with_population(config: Any, **updates: float) -> Any:
    population = PopulationConfig(**{**config.population.__dict__, **updates})
    return replace(config, population=population)


def config_with_split(config: Any, **updates: float) -> Any:
    return replace(config, split=replace(config.split, **updates))


def median_population_config(config: Any) -> Any:
    arrays = load_npz(ADAPTED_EXTERNAL_PATH)
    names = [str(item) for item in arrays["core_parameter_names"].tolist()]
    lookup = {name: i for i, name in enumerate(names)}
    core = np.asarray(arrays["core_parameters"], dtype=float)
    updates = {
        name: float(np.median(core[:, lookup[name]]))
        for name in ("phi_star", "M_BH_max", "beta", "gamma", "b_BH", "epsilon0")
        if name in lookup
    }
    return config_with_population(config, **updates)


def split_metrics(config: Any) -> dict[str, float]:
    cosmology = build_cosmology_backend(config.cosmology)
    grids = build_grids(config)
    rng = np.random.default_rng(int(config.seed))
    lss = generate_lss_field(config, grids, rng, cosmology)
    population = compute_population_terms(config, grids, cosmology)
    local_expected = apply_lss_modulation(population.expected_counts_iso, lss.delta, config.population.b_BH)
    split = split_foreground_background(
        local_expected,
        population.source_power,
        population.source_power_squared,
        config.split.foreground_threshold,
        config.split.effective_source_count_threshold,
        config.split.background_power_retention_threshold,
    )
    total_h2 = float(np.sum(split.diagnostics["second_contribution_total_map"]))
    total_h4 = float(np.sum(split.diagnostics["fourth_contribution_total_map"]))
    background_h2 = float(np.sum(split.background_power_total))
    background_h4 = float(np.sum(split.background_fourth_moment_map))
    foreground_h2 = max(total_h2 - background_h2, 0.0)
    foreground_h4 = max(total_h4 - background_h4, 0.0)
    return {
        "total_H2": total_h2,
        "total_H4": total_h4,
        "total_Neff": total_h2**2 / max(total_h4, 1.0e-300),
        "background_H2": background_h2,
        "background_H4": background_h4,
        "background_Neff": background_h2**2 / max(background_h4, 1.0e-300),
        "foreground_H2_fraction": foreground_h2 / max(total_h2, 1.0e-300),
        "foreground_H4_fraction": foreground_h4 / max(total_h4, 1.0e-300),
        "background_power_fraction_min": float(np.min(split.diagnostics["background_power_fraction_total"])),
        "background_dominant_fraction_max": float(np.max(split.diagnostics["frequency_background_dominant_fraction"])),
        "foreground_cell_count_total": float(np.sum(split.diagnostics["foreground_cell_count"])),
    }


def mask_sensitivity() -> dict[str, Any]:
    base = median_population_config(load_config(CONFIG_PATH))
    context = load_target_context()
    variants = [
        ("baseline", {}),
        ("foreground_threshold_half", {"foreground_threshold": base.split.foreground_threshold * 0.5}),
        ("foreground_threshold_double", {"foreground_threshold": base.split.foreground_threshold * 2.0}),
        ("neff_threshold_low", {"effective_source_count_threshold": 1.0}),
        ("neff_threshold_high", {"effective_source_count_threshold": 4.0}),
        ("retention_low", {"background_power_retention_threshold": 0.15}),
        ("retention_high", {"background_power_retention_threshold": 0.35}),
    ]
    rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    stable_flags: list[bool] = []
    points = m_eff_track_points(
        baseline_phi_star=base.population.phi_star,
        baseline_m_bh_max=base.population.M_BH_max,
        context=context,
        delta_values=np.asarray([-1.0, 0.0, 1.0], dtype=float),
    )
    for variant, updates in variants:
        cfg = config_with_split(base, **updates)
        variant_rows: list[dict[str, Any]] = []
        for point in points:
            candidate = config_with_population(cfg, phi_star=float(point["phi_star"]), M_BH_max=float(point["M_BH_max"]))
            metrics = split_metrics(candidate)
            row = {
                "variant": variant,
                "delta_m_eff": float(point["delta_m_eff"]),
                "foreground_threshold": float(candidate.split.foreground_threshold),
                "effective_source_count_threshold": float(candidate.split.effective_source_count_threshold),
                "background_power_retention_threshold": float(candidate.split.background_power_retention_threshold),
                **metrics,
            }
            rows.append(row)
            variant_rows.append(row)
        low = min(variant_rows, key=lambda item: item["delta_m_eff"])
        high = max(variant_rows, key=lambda item: item["delta_m_eff"])
        h4_ratio = high["total_H4"] / max(low["total_H4"], 1.0e-300)
        neff_ratio = high["total_Neff"] / max(low["total_Neff"], 1.0e-300)
        fg_h4_shift = high["foreground_H4_fraction"] - low["foreground_H4_fraction"]
        stable = h4_ratio > 1.0 and neff_ratio < 1.0
        stable_flags.append(stable)
        summary_rows.append(
            {
                "variant": variant,
                "high_over_low_total_H4": h4_ratio,
                "high_over_low_total_Neff": neff_ratio,
                "foreground_H4_fraction_shift": fg_h4_shift,
                "passes_meff_finite_source_sign": bool(stable),
            }
        )
    return {
        "status": "pass" if all(stable_flags) else "qualified",
        "status_rule": "pass if every split-threshold variant keeps high-m_eff total H4 larger and total Neff smaller than low-m_eff",
        "rows": rows,
        "summary_rows": summary_rows,
        "source_config": str(CONFIG_PATH),
    }


def write_mask_sensitivity_csv(result: dict[str, Any]) -> None:
    for name, rows in (("mask_sensitivity_results.csv", result["rows"]), ("mask_sensitivity_summary.csv", result["summary_rows"])):
        path = OUTPUT_DIR / name
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)


def grid_convergence() -> dict[str, Any]:
    base = load_config(CONFIG_PATH)
    reference = evaluate_effective_response_scans(base, ext_dataset_path=EXTERNAL_DATASET_PATH)
    high_resolution = evaluate_effective_response_scans(build_higher_resolution_config(base), ext_dataset_path=EXTERNAL_DATASET_PATH)
    summary = summarize_grid_resolution_response(reference, high_resolution)
    rows = []
    for target, item in summary["comparisons"].items():
        ref_delta = float(item["reference_endpoint_ratio"]["delta"])
        high_delta = float(item["higher_resolution_endpoint_ratio"]["delta"])
        rows.append(
            {
                "target": target,
                "metric": item["metric"],
                "reference_delta": ref_delta,
                "higher_resolution_delta": high_delta,
                "relative_delta_difference": abs(high_delta - ref_delta) / max(abs(ref_delta), 1.0e-30),
                "passes_sign_stability": bool(item["passes_sign_stability"]),
            }
        )
    return {
        "status": "pass" if summary["passes_acceptance"] else "qualified",
        "status_rule": summary["acceptance_rule"],
        "reference_grid": summary["reference_grid"],
        "higher_resolution_grid": summary["higher_resolution_grid"],
        "rows": rows,
        "full_summary": summary,
    }


def write_grid_convergence_csv(result: dict[str, Any]) -> None:
    path = OUTPUT_DIR / "grid_convergence_results.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(result["rows"][0].keys()))
        writer.writeheader()
        writer.writerows(result["rows"])


def validation_table(calibration: dict[str, Any], predictive: dict[str, Any], mask: dict[str, Any], grid: dict[str, Any]) -> dict[str, Any]:
    rows = [
        {
            "component": "posterior_calibration",
            "status": calibration["status"],
            "criterion": calibration["status_rule"],
            "key_result": "; ".join(
                f"{row['target']} C90={next(item for item in row['coverage_curve'] if item['nominal'] == 0.9)['empirical']:.3f}"
                for row in calibration["rows"]
            ),
        },
        {
            "component": "summary_predictive_check",
            "status": predictive["status"],
            "criterion": predictive["status_rule"],
            "key_result": f"median |z|={predictive['global_median_abs_z']:.3f}, fraction |z|<2={predictive['global_fraction_abs_z_lt2']:.3f}",
        },
        {
            "component": "mask_sensitivity",
            "status": mask["status"],
            "criterion": mask["status_rule"],
            "key_result": "all split variants preserve high-m_eff H4/Neff ordering"
            if mask["status"] == "pass"
            else "one or more split variants requires qualification",
        },
        {
            "component": "grid_convergence",
            "status": grid["status"],
            "criterion": grid["status_rule"],
            "key_result": "response signs stable under targeted higher-resolution grid"
            if grid["status"] == "pass"
            else "one or more response signs requires qualification",
        },
    ]
    if any(row["status"] == "fail" for row in rows):
        overall = "fail"
    elif any(row["status"] == "qualified" for row in rows):
        overall = "qualified"
    else:
        overall = "pass"
    return {
        "status": overall,
        "status_reading": "Phase 1A supports benchmark-level validation with explicit qualifications."
        if overall == "qualified"
        else "Phase 1A passes all benchmark validation checks.",
        "rows": rows,
    }


def write_validation_table_csv(result: dict[str, Any]) -> None:
    path = OUTPUT_DIR / "phase1_validation_table.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(result["rows"][0].keys()))
        writer.writeheader()
        writer.writerows(result["rows"])


def plot_calibration(result: dict[str, Any]) -> dict[str, str]:
    fig, axes = plt.subplots(1, 3, figsize=(7.05, 2.35), constrained_layout=True)
    for row in result["rows"]:
        target = row["target"]
        color = TARGET_COLORS[target]
        cdf = np.asarray(row["cdf_values"], dtype=float)
        axes[0].hist(cdf, bins=np.linspace(0.0, 1.0, 11), histtype="step", linewidth=1.2, color=color, label=TARGET_LABELS[target])
        curve = row["coverage_curve"]
        axes[1].errorbar(
            [item["nominal"] for item in curve],
            [item["empirical"] for item in curve],
            yerr=[item["binomial_sigma"] for item in curve],
            marker="o",
            linewidth=1.0,
            markersize=3.0,
            color=color,
        )
    axes[0].set_title("CDF at truth")
    axes[0].set_xlabel("posterior CDF")
    axes[0].set_ylabel("count")
    axes[1].plot([0.45, 0.98], [0.45, 0.98], color="#999999", linestyle="--", linewidth=0.9)
    axes[1].set_title("coverage vs nominal")
    axes[1].set_xlabel("nominal")
    axes[1].set_ylabel("empirical")
    z_std = [row["z_std"] for row in result["rows"]]
    contraction = [row["contraction_truth_std_over_median_width"] for row in result["rows"]]
    x = np.arange(len(TARGETS))
    axes[2].bar(x - 0.17, z_std, width=0.34, color=[TARGET_COLORS[t] for t in TARGETS], alpha=0.82, label=r"$\sigma_z$")
    axes[2].bar(x + 0.17, np.asarray(contraction) / np.max(contraction), width=0.34, color="#7A7F87", alpha=0.72, label="scaled contraction")
    axes[2].axhline(1.0, color="#999999", linestyle="--", linewidth=0.8)
    axes[2].set_xticks(x, [TARGET_LABELS[t] for t in TARGETS])
    axes[2].set_title("z scale and contraction")
    axes[2].legend(loc="upper right")
    for label, ax in zip(("a", "b", "c"), axes, strict=True):
        ax.text(-0.13, 1.06, label, transform=ax.transAxes, fontweight="bold", fontsize=8.4)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, alpha=0.6)
    axes[0].legend(loc="upper center", bbox_to_anchor=(1.7, 1.29), ncol=3)
    return save_figure(fig, "figure_phase1_posterior_calibration")


def plot_summary_predictive(result: dict[str, Any]) -> dict[str, str]:
    rows = result["rows"]
    label_map = {
        "log10_total_H2": r"$\log_{10}H^{(2)}$",
        "log10_foreground_H4": r"$\log_{10}H^{(4)}_{\rm fg}$",
        "log10_Neff_proxy": r"$\log_{10}N_{\rm eff}$",
        "foreground_power_fraction": "fg power frac.",
        "high_frequency_power_fraction": "high-f frac.",
        "cross_power_mean": "cross mean",
        "cross_power_rms": "cross rms",
        "anisotropy_contrast_mean": "anis. contrast",
        "angular_pair_rms": "angular rms",
        "residual_rms_mean": "residual rms",
    }
    labels = [label_map.get(row["summary"], row["summary"]) for row in rows]
    y = np.arange(len(rows))
    fig, axes = plt.subplots(1, 2, figsize=(7.05, 3.2), constrained_layout=True)
    axes[0].barh(y, [row["median_abs_z"] for row in rows], color="#4C78A8")
    axes[0].axvline(1.0, color="#999999", linestyle="--", linewidth=0.8)
    axes[0].axvline(2.0, color="#999999", linestyle=":", linewidth=0.8)
    axes[0].set_yticks(y, labels)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("median |z|")
    axes[0].set_title("summary residual scale")
    axes[1].barh(y, [row["fraction_abs_z_lt2"] for row in rows], color="#59A14F")
    axes[1].axvline(0.80, color="#999999", linestyle="--", linewidth=0.8)
    axes[1].set_yticks(y, [])
    axes[1].invert_yaxis()
    axes[1].set_xlim(0.0, 1.05)
    axes[1].set_xlabel("fraction |z| < 2")
    axes[1].set_title("linear predictive coverage")
    for label, ax in zip(("a", "b"), axes, strict=True):
        ax.text(-0.10, 1.06, label, transform=ax.transAxes, fontweight="bold", fontsize=8.4)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="x", alpha=0.6)
    return save_figure(fig, "figure_phase1_summary_predictive_check")


def plot_mask_grid(mask: dict[str, Any], grid: dict[str, Any]) -> dict[str, str]:
    mask_rows = mask["summary_rows"]
    names = [row["variant"].replace("_", "\n") for row in mask_rows]
    x = np.arange(len(mask_rows))
    fig, axes = plt.subplots(1, 2, figsize=(7.05, 2.55), constrained_layout=True)
    axes[0].bar(x - 0.18, [row["high_over_low_total_H4"] for row in mask_rows], width=0.36, color="#D55E00", label=r"$H^{(4)}$ high/low")
    axes[0].bar(x + 0.18, [row["high_over_low_total_Neff"] for row in mask_rows], width=0.36, color="#009E73", label=r"$N_{\rm eff}$ high/low")
    axes[0].axhline(1.0, color="#999999", linestyle="--", linewidth=0.8)
    axes[0].set_xticks(x, names, rotation=45, ha="right")
    axes[0].set_yscale("log")
    axes[0].set_title(r"split sensitivity along $m_{\rm eff}$")
    axes[0].legend(loc="lower left")
    grid_rows = grid["rows"]
    gx = np.arange(len(grid_rows))
    axes[1].bar(gx - 0.18, [row["reference_delta"] for row in grid_rows], width=0.36, color="#8A9099", label="reference")
    axes[1].bar(gx + 0.18, [row["higher_resolution_delta"] for row in grid_rows], width=0.36, color="#0072B2", label="higher resolution")
    axes[1].axhline(0.0, color="#999999", linewidth=0.8)
    axes[1].set_xticks(gx, [row["target"].replace("_", "\n") for row in grid_rows])
    axes[1].set_ylabel("endpoint delta")
    axes[1].set_title("grid response signs")
    axes[1].legend(loc="best")
    for label, ax in zip(("a", "b"), axes, strict=True):
        ax.text(-0.10, 1.06, label, transform=ax.transAxes, fontweight="bold", fontsize=8.4)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", alpha=0.6)
    return save_figure(fig, "figure_phase1_mask_grid_sensitivity")


def main() -> None:
    apply_style()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = make_asset_manifest()
    if not manifest["assets"]["target_set_passes_gate"]:
        raise RuntimeError("Direct effective posterior target names do not match beta, phi_eff, m_eff.")
    write_json(OUTPUT_DIR / "phase1_asset_manifest.json", manifest)

    calibration = posterior_calibration()
    write_json(OUTPUT_DIR / "posterior_calibration_results.json", calibration)
    write_calibration_csv(calibration)

    predictive = summary_predictive_check()
    write_json(OUTPUT_DIR / "summary_predictive_check_results.json", predictive)
    write_summary_predictive_csv(predictive)

    mask = mask_sensitivity()
    write_json(OUTPUT_DIR / "mask_sensitivity_results.json", mask)
    write_mask_sensitivity_csv(mask)

    grid = grid_convergence()
    write_json(OUTPUT_DIR / "grid_convergence_results.json", grid)
    write_grid_convergence_csv(grid)

    table = validation_table(calibration, predictive, mask, grid)
    write_json(OUTPUT_DIR / "phase1_validation_table.json", table)
    write_validation_table_csv(table)

    figures = {
        "posterior_calibration": plot_calibration(calibration),
        "summary_predictive": plot_summary_predictive(predictive),
        "mask_grid": plot_mask_grid(mask, grid),
    }
    write_json(OUTPUT_DIR / "phase1_figure_manifest.json", figures)


if __name__ == "__main__":
    main()
