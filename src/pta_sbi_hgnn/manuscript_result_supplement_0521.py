from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from statistics import NormalDist
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = ROOT / "outputs" / "manuscript_result_supplement_0521"
REPORT_IMAGE_DIR = ROOT / "reports" / "image"

ADAPTED_DATASET_PATH = ROOT / "adapted_dataset" / "adapted_benchmark_dataset.npz"
TRAINING_DATASET_PATH = ROOT / "outputs" / "residual_v1_realism_wsl_16384" / "residual_v1_pilot_dataset_merged.npz"
REDUCED_POSTERIOR_ARTIFACT_PATH = ROOT / "outputs" / "sbi_reduced_astrophysical_mainline" / "sbi_reduced_posterior_artifact.pt"
EXTERNAL_256_DATASET_PATH = ROOT / "outputs" / "residual_v1_realism_wsl_test_256" / "residual_v1_pilot_dataset.npz"
EXTERNAL_POSTERIOR_RESULT_PATH = ROOT / "outputs" / "sbi_reduced_external_test_wsl_256_mainline" / "external_test_results.json"

RECOVERY_RESULTS_PATH = ROOT / "outputs" / "reduced_recovered_vs_truth_phi_eff_20260423" / "reduced_recovered_vs_truth_results.json"
RAW_EFFECTIVE_RESULTS_PATH = ROOT / "outputs" / "raw_vs_effective_degeneracy_20260424" / "raw_vs_effective_degeneracy_results.json"

MASS_PIVOT_MSUN = 1.0e10
PHI_EFF_PHI_WEIGHT = 1.0 / np.sqrt(2.0)
PHI_EFF_BETA_WEIGHT = -1.0 / np.sqrt(2.0)
M_EFF_PHI_WEIGHT = 0.181
M_EFF_LOGM_WEIGHT = 0.983

TARGETS = ("beta", "phi_eff", "m_eff")
TARGET_LABELS = {
    "beta": r"$\beta$",
    "phi_eff": r"$\phi_{\rm eff}$",
    "m_eff": r"$m_{\rm eff}$",
}
TARGET_COLORS = {
    "beta": "#0072B2",
    "phi_eff": "#D55E00",
    "m_eff": "#009E73",
}
INK = "#171717"
MUTED = "#555F6D"
GRID = "#E7EAF0"


@dataclass(frozen=True)
class AdaptedData:
    arrays: dict[str, np.ndarray]
    names: tuple[str, ...]
    core: np.ndarray
    lookup: dict[str, int]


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
            "font.size": 7.5,
            "axes.titlesize": 8.2,
            "axes.labelsize": 7.6,
            "xtick.labelsize": 6.7,
            "ytick.labelsize": 6.7,
            "legend.fontsize": 6.7,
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
            "grid.color": GRID,
            "grid.linewidth": 0.45,
            "grid.alpha": 1.0,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(to_jsonable(payload), indent=2, ensure_ascii=False), encoding="utf-8")


def to_jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    return value


def save_figure(fig: plt.Figure, stem: str, *, copy_to_reports: bool = False) -> dict[str, str]:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    paths = {
        "pdf": OUTPUT_DIR / f"{stem}.pdf",
        "png": OUTPUT_DIR / f"{stem}.png",
    }
    fig.savefig(paths["pdf"], bbox_inches="tight", facecolor="white")
    fig.savefig(paths["png"], bbox_inches="tight", facecolor="white", dpi=600)
    plt.close(fig)
    if copy_to_reports:
        REPORT_IMAGE_DIR.mkdir(parents=True, exist_ok=True)
        for suffix, source in paths.items():
            target = REPORT_IMAGE_DIR / f"{stem}.{suffix}"
            target.write_bytes(source.read_bytes())
    return {key: str(path) for key, path in paths.items()}


def load_adapted_dataset(path: Path = ADAPTED_DATASET_PATH) -> AdaptedData:
    with np.load(path, allow_pickle=False) as handle:
        arrays = {key: handle[key] for key in handle.files}
    names = tuple(str(item) for item in arrays["core_parameter_names"].tolist())
    core = np.asarray(arrays["core_parameters"], dtype=float)
    return AdaptedData(arrays=arrays, names=names, core=core, lookup={name: i for i, name in enumerate(names)})


def standardize(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = np.mean(values, axis=0)
    scale = np.std(values, axis=0)
    scale = np.where(scale > 0.0, scale, 1.0)
    return (values - mean) / scale, mean, scale


def effective_targets(data: AdaptedData) -> np.ndarray:
    beta = data.core[:, data.lookup["beta"]]
    phi = data.core[:, data.lookup["phi_star"]]
    logm = np.log10(np.clip(data.core[:, data.lookup["M_BH_max"]] / MASS_PIVOT_MSUN, 1.0e-30, None))
    z_beta = (beta - np.mean(beta)) / max(float(np.std(beta)), 1.0e-12)
    z_phi = (phi - np.mean(phi)) / max(float(np.std(phi)), 1.0e-12)
    z_logm = (logm - np.mean(logm)) / max(float(np.std(logm)), 1.0e-12)
    phi_eff = PHI_EFF_PHI_WEIGHT * z_phi + PHI_EFF_BETA_WEIGHT * z_beta
    m_eff = M_EFF_PHI_WEIGHT * z_phi + M_EFF_LOGM_WEIGHT * z_logm
    return np.column_stack([beta, phi_eff, m_eff])


def raw3d_targets(data: AdaptedData) -> np.ndarray:
    beta = data.core[:, data.lookup["beta"]]
    phi = data.core[:, data.lookup["phi_star"]]
    logm = np.log10(np.clip(data.core[:, data.lookup["M_BH_max"]] / MASS_PIVOT_MSUN, 1.0e-30, None))
    return np.column_stack([beta, phi, logm])


def flatten_fields(data: AdaptedData, fields: tuple[str, ...]) -> np.ndarray:
    blocks: list[np.ndarray] = []
    for field in fields:
        if field not in data.arrays:
            continue
        block = np.asarray(data.arrays[field], dtype=float)
        if block.shape[0] != data.core.shape[0]:
            continue
        blocks.append(block.reshape(block.shape[0], -1))
    if not blocks:
        raise ValueError(f"No usable fields in {fields}")
    return np.concatenate(blocks, axis=1)


def split_indices(n: int, *, seed: int = 2026, train_fraction: float = 0.7) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    order = rng.permutation(np.arange(n))
    n_train = int(np.floor(train_fraction * n))
    train = np.sort(order[:n_train])
    test = np.sort(order[n_train:])
    return train, test


def fit_predict_linear(features: np.ndarray, targets: np.ndarray, train: np.ndarray, test: np.ndarray) -> np.ndarray:
    xz, x_mean, x_scale = standardize(features[train])
    yz, y_mean, y_scale = standardize(targets[train])
    weights, *_ = np.linalg.lstsq(xz, yz, rcond=None)
    x_test = (features[test] - x_mean) / x_scale
    return x_test @ weights * y_scale + y_mean


def safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    if np.std(a) <= 0.0 or np.std(b) <= 0.0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def matrix_condition_number(values: np.ndarray) -> float:
    matrix = np.asarray(values, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] < 2:
        return float("nan")
    z, _, _ = standardize(matrix)
    cov = np.cov(z, rowvar=False)
    eigvals = np.clip(np.linalg.eigvalsh(cov), 1.0e-30, None)
    return float(np.max(eigvals) / np.min(eigvals))


def max_abs_corr(values: np.ndarray, names: tuple[str, ...]) -> dict[str, Any]:
    matrix = np.asarray(values, dtype=float)
    corr = np.corrcoef(matrix, rowvar=False)
    best_pair = ""
    best_value = 0.0
    pairs: dict[str, float] = {}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            key = f"{names[i]}__{names[j]}"
            value = float(corr[i, j])
            pairs[key] = value
            if abs(value) > abs(best_value):
                best_pair = key
                best_value = value
    return {"pairwise_corr": pairs, "max_abs_corr_pair": best_pair, "max_abs_corr": abs(float(best_value))}


def target_metrics(truth: np.ndarray, pred: np.ndarray, names: tuple[str, ...]) -> dict[str, Any]:
    residual = pred - truth
    truth_std = np.std(truth, axis=0)
    truth_std = np.where(truth_std > 0.0, truth_std, 1.0)
    per_target: dict[str, Any] = {}
    for i, name in enumerate(names):
        mae = float(np.mean(np.abs(residual[:, i])))
        rmse = float(np.sqrt(np.mean(residual[:, i] ** 2)))
        per_target[name] = {
            "pearson_r": safe_corr(truth[:, i], pred[:, i]),
            "mae": mae,
            "rmse": rmse,
            "nmae": float(mae / truth_std[i]),
            "normalized_rmse": float(rmse / truth_std[i]),
        }
    corr_summary = max_abs_corr(residual, names)
    return {
        "per_target": per_target,
        "mean_nmae": float(np.mean([item["nmae"] for item in per_target.values()])),
        "error_covariance_condition_number": matrix_condition_number(residual),
        "prediction_covariance_condition_number": matrix_condition_number(pred),
        **corr_summary,
    }


def asset_audit() -> dict[str, Any]:
    assets = {
        "configured_training_dataset_16k": {
            "path": TRAINING_DATASET_PATH,
            "role": "Needed for posterior-level summary ablation or retraining.",
            "recovery_action": "Restore or regenerate before posterior rerun.",
        },
        "reduced_posterior_artifact": {
            "path": REDUCED_POSTERIOR_ARTIFACT_PATH,
            "role": "Needed for posterior resampling, equal-dimension posterior comparison, and posterior-level ablation.",
            "recovery_action": "Restore from previous run or rerun reduced posterior training after dataset is available.",
        },
        "external_256_dataset": {
            "path": EXTERNAL_256_DATASET_PATH,
            "role": "Needed for external posterior evaluation and raw/effective posterior diagnostics.",
            "recovery_action": "Restore or regenerate external PTA-like dataset.",
        },
        "external_posterior_result": {
            "path": EXTERNAL_POSTERIOR_RESULT_PATH,
            "role": "Needed as source-of-truth for external posterior diagnostics.",
            "recovery_action": "Regenerate after posterior artifact and external dataset are available.",
        },
        "adapted_256_summary_dataset": {
            "path": ADAPTED_DATASET_PATH,
            "role": "Available lightweight source for summary-family, finite-source, HD-template, and angular diagnostics.",
            "recovery_action": "Already usable if present.",
        },
        "reduced_recovery_json": {
            "path": RECOVERY_RESULTS_PATH,
            "role": "Available source for effective posterior calibration diagnostics.",
            "recovery_action": "Already usable if present.",
        },
        "raw_vs_effective_json": {
            "path": RAW_EFFECTIVE_RESULTS_PATH,
            "role": "Available source for existing raw-4D versus effective-3D posterior diagnostic.",
            "recovery_action": "Already usable if present.",
        },
    }
    records = {}
    for name, info in assets.items():
        path = Path(info["path"])
        records[name] = {
            "path": str(path),
            "exists": path.exists(),
            "size_bytes": int(path.stat().st_size) if path.exists() else None,
            "role": info["role"],
            "recovery_action": info["recovery_action"],
        }
    heavy_ready = all(
        records[key]["exists"]
        for key in (
            "configured_training_dataset_16k",
            "reduced_posterior_artifact",
            "external_256_dataset",
            "external_posterior_result",
        )
    )
    return {
        "posterior_level_rerun_ready": heavy_ready,
        "posterior_level_rerun_status": "ready" if heavy_ready else "blocked_by_missing_assets",
        "policy": "Do not fabricate posterior-level rerun results when heavy assets are missing.",
        "assets": records,
    }


FEATURE_SETS: dict[str, tuple[str, ...]] = {
    "full": (
        "total_cross_power_pairs",
        "split_foreground_power_total",
        "split_background_power_total",
        "split_foreground_fourth_total",
        "anisotropy_contrast_per_frequency",
        "foreground_bridge_physical_summary",
        "angular_pair_features",
        "angular_mode_features",
        "angular_physics_features",
        "total_residual_rms_per_pulsar",
        "cadence_summary",
    ),
    "no_spectral_frequency": (
        "total_cross_power_pairs",
        "foreground_bridge_physical_summary",
        "angular_pair_features",
        "angular_physics_features",
        "total_residual_rms_per_pulsar",
        "cadence_summary",
    ),
    "no_bright_tail_fourth": (
        "total_cross_power_pairs",
        "split_foreground_power_total",
        "split_background_power_total",
        "anisotropy_contrast_per_frequency",
        "angular_pair_features",
        "angular_mode_features",
        "angular_physics_features",
        "total_residual_rms_per_pulsar",
        "cadence_summary",
    ),
    "no_angular_pair": (
        "split_foreground_power_total",
        "split_background_power_total",
        "split_foreground_fourth_total",
        "foreground_bridge_physical_summary",
        "total_residual_rms_per_pulsar",
        "cadence_summary",
    ),
    "amplitude_second_moment_only": (
        "split_foreground_power_total",
        "split_background_power_total",
        "total_residual_rms_per_pulsar",
    ),
}


def raw3d_vs_effective3d(data: AdaptedData) -> dict[str, Any]:
    train, test = split_indices(data.core.shape[0])
    features = flatten_fields(data, FEATURE_SETS["full"])
    raw_names = ("beta", "phi_star", "ell_M")
    effective_names = TARGETS
    raw_truth_all = raw3d_targets(data)
    eff_truth_all = effective_targets(data)
    raw_pred = fit_predict_linear(features, raw_truth_all, train, test)
    eff_pred = fit_predict_linear(features, eff_truth_all, train, test)
    raw_truth = raw_truth_all[test]
    eff_truth = eff_truth_all[test]
    existing = load_json(RAW_EFFECTIVE_RESULTS_PATH) if RAW_EFFECTIVE_RESULTS_PATH.exists() else {}
    result = {
        "status": "linear_equal-dimension_proxy_complete; posterior_equal-dimension_requires_missing_artifacts",
        "comparison_type": "same adapted 256-sample summary matrix and same split; linear standardized least-squares proxy",
        "n_total": int(data.core.shape[0]),
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        "feature_count": int(features.shape[1]),
        "raw_3d": {
            "target_names": raw_names,
            "metrics": target_metrics(raw_truth, raw_pred, raw_names),
        },
        "effective_3d": {
            "target_names": effective_names,
            "metrics": target_metrics(eff_truth, eff_pred, effective_names),
        },
        "posterior_metrics": {
            "available": False,
            "blocked_reason": "Reduced posterior artifact, raw posterior artifact, and external posterior result are not present in this workspace.",
        },
        "existing_raw4d_effective3d_posterior_diagnostic": existing.get("systematic", {}),
        "source_files": {
            "adapted_dataset": str(ADAPTED_DATASET_PATH),
            "raw_vs_effective_existing_json": str(RAW_EFFECTIVE_RESULTS_PATH),
        },
    }
    return result


def write_raw3d_csv(path: Path, result: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["basis", "target", "pearson_r", "nmae", "rmse", "coverage_90", "posterior_width"])
        for basis in ("raw_3d", "effective_3d"):
            metrics = result[basis]["metrics"]["per_target"]
            for target, payload in metrics.items():
                writer.writerow([basis, target, payload["pearson_r"], payload["nmae"], payload["rmse"], "", ""])


def summary_ablation(data: AdaptedData) -> dict[str, Any]:
    targets = effective_targets(data)
    train, test = split_indices(data.core.shape[0])
    rows: list[dict[str, Any]] = []
    per_setting: dict[str, Any] = {}
    full_nmae: dict[str, float] | None = None
    for setting, fields in FEATURE_SETS.items():
        features = flatten_fields(data, fields)
        pred = fit_predict_linear(features, targets, train, test)
        truth = targets[test]
        metrics = target_metrics(truth, pred, TARGETS)
        if setting == "full":
            full_nmae = {target: metrics["per_target"][target]["nmae"] for target in TARGETS}
        per_setting[setting] = {
            "fields": fields,
            "feature_count": int(features.shape[1]),
            "metrics": metrics,
        }
    if full_nmae is None:
        raise RuntimeError("Full setting was not evaluated.")
    for setting, payload in per_setting.items():
        for target in TARGETS:
            nmae = float(payload["metrics"]["per_target"][target]["nmae"])
            rows.append(
                {
                    "setting": setting,
                    "target": target,
                    "nmae": nmae,
                    "delta_nmae_vs_full": nmae - full_nmae[target],
                    "pearson_r": payload["metrics"]["per_target"][target]["pearson_r"],
                    "feature_count": payload["feature_count"],
                    "coverage_90": None,
                    "posterior_width": None,
                }
            )
    strongest = {}
    for target in TARGETS:
        target_rows = [row for row in rows if row["target"] == target and row["setting"] != "full"]
        strongest[target] = max(target_rows, key=lambda item: item["delta_nmae_vs_full"])
    return {
        "status": "linear_summary_projection_ablation_complete; posterior_ablation_requires_missing_heavy_assets",
        "n_total": int(data.core.shape[0]),
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        "target_names": TARGETS,
        "rows": rows,
        "settings": per_setting,
        "strongest_degradation_by_target": strongest,
        "posterior_metrics_available": False,
        "source_file": str(ADAPTED_DATASET_PATH),
    }


def write_ablation_csv(path: Path, result: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "setting",
                "target",
                "nmae",
                "delta_nmae_vs_full",
                "pearson_r",
                "feature_count",
                "coverage_90",
                "posterior_width",
            ],
        )
        writer.writeheader()
        for row in result["rows"]:
            writer.writerow(row)


def posterior_calibration() -> dict[str, Any]:
    payload = load_json(RECOVERY_RESULTS_PATH)
    external = payload["external"]
    truth = np.asarray(external["truth"], dtype=float)
    std = np.asarray(external["posterior_std"], dtype=float)
    z = np.asarray(external["z_score"], dtype=float)
    cdf = np.asarray(external["cdf_at_truth"], dtype=float)
    nominals = np.asarray([0.5, 0.68, 0.9, 0.95], dtype=float)
    normal = NormalDist()
    rows: list[dict[str, Any]] = []
    for i, target in enumerate(TARGETS):
        target_rows = []
        for nominal in nominals:
            threshold = normal.inv_cdf((1.0 + float(nominal)) / 2.0)
            empirical = float(np.mean(np.abs(z[:, i]) <= threshold))
            target_rows.append({"nominal": float(nominal), "empirical": empirical, "delta": empirical - float(nominal)})
        rows.append(
            {
                "target": target,
                "cdf_mean": float(np.mean(cdf[:, i])),
                "cdf_std": float(np.std(cdf[:, i])),
                "cdf_ks_uniform": float(np.max(np.abs(np.sort(cdf[:, i]) - (np.arange(cdf.shape[0]) + 0.5) / cdf.shape[0]))),
                "z_mean": float(np.mean(z[:, i])),
                "z_std": float(np.std(z[:, i])),
                "fraction_abs_z_gt_2": float(np.mean(np.abs(z[:, i]) > 2.0)),
                "truth_std": float(np.std(truth[:, i])),
                "median_posterior_width": float(np.median(std[:, i])),
                "contraction_truth_std_over_median_width": float(np.std(truth[:, i]) / max(np.median(std[:, i]), 1.0e-12)),
                "coverage_curve": target_rows,
            }
        )
    return {
        "status": "complete_from_existing_effective_external_posterior_summary",
        "n": int(truth.shape[0]),
        "target_names": TARGETS,
        "rows": rows,
        "source_file": str(RECOVERY_RESULTS_PATH),
    }


def finite_source_meff_attribution(data: AdaptedData) -> dict[str, Any]:
    eff = effective_targets(data)
    m_eff = eff[:, 2]
    q1, q2 = np.quantile(m_eff, [1.0 / 3.0, 2.0 / 3.0])
    groups = {
        "low_m_eff": m_eff <= q1,
        "mid_m_eff": (m_eff > q1) & (m_eff <= q2),
        "high_m_eff": m_eff > q2,
    }
    fg_h2 = np.sum(np.asarray(data.arrays["split_foreground_power_total"], dtype=float), axis=1)
    bg_h2 = np.sum(np.asarray(data.arrays["split_background_power_total"], dtype=float), axis=1)
    h2 = fg_h2 + bg_h2
    h4 = np.sum(np.asarray(data.arrays["split_foreground_fourth_total"], dtype=float), axis=1)
    participation = h4 / np.maximum(h2**2, 1.0e-300)
    fg_fraction = fg_h2 / np.maximum(h2, 1.0e-300)
    metrics = {
        "H2_total": h2,
        "H4_foreground": h4,
        "finite_source_participation": participation,
        "foreground_power_fraction": fg_fraction,
    }
    rows = []
    for group, mask in groups.items():
        for metric, values in metrics.items():
            rows.append(
                {
                    "group": group,
                    "metric": metric,
                    "n": int(np.sum(mask)),
                    "median": float(np.median(values[mask])),
                    "mean": float(np.mean(values[mask])),
                }
            )
    return {
        "status": "complete_from_adapted_summary_dataset",
        "mass_bin_contributions_available": False,
        "mass_bin_blocked_reason": "The adapted dataset contains integrated moment summaries but no saved per-mass-bin H2/H4 contribution tensor.",
        "m_eff_quantiles": {"q33": float(q1), "q67": float(q2)},
        "rows": rows,
        "source_file": str(ADAPTED_DATASET_PATH),
    }


def hd_response_check(data: AdaptedData) -> dict[str, Any]:
    pairs = np.asarray(data.arrays["total_cross_power_pairs"], dtype=float)
    hd = np.asarray(data.arrays["hd_template_pairs"], dtype=float)
    denom = float(np.sum(hd**2))
    amplitudes = pairs @ hd / max(denom, 1.0e-300)
    model = amplitudes[:, None] * hd[None, :]
    residual = pairs - model
    residual_fraction = np.sqrt(np.mean(residual**2, axis=1)) / np.maximum(np.sqrt(np.mean(model**2, axis=1)), 1.0e-300)
    correlations = np.array([safe_corr(pairs[i], hd) for i in range(pairs.shape[0])], dtype=float)
    sample_ids = tuple(str(item) for item in data.arrays["sample_ids"].tolist())
    isotropic_indices = [i for i, item in enumerate(sample_ids) if "hd" in item.lower() or "isotropic" in item.lower()]
    return {
        "status": "template_projection_complete; isotropic_reference_sample_missing",
        "isotropic_reference_available": bool(isotropic_indices),
        "isotropic_reference_indices": isotropic_indices,
        "n": int(pairs.shape[0]),
        "median_template_correlation": float(np.nanmedian(correlations)),
        "median_rms_fractional_residual": float(np.nanmedian(residual_fraction)),
        "p16_rms_fractional_residual": float(np.nanquantile(residual_fraction, 0.16)),
        "p84_rms_fractional_residual": float(np.nanquantile(residual_fraction, 0.84)),
        "fitted_amplitude_median": float(np.median(amplitudes)),
        "hd_template_pairs": hd.tolist(),
        "median_pair_signal": np.median(pairs, axis=0).tolist(),
        "source_file": str(ADAPTED_DATASET_PATH),
    }


def angular_frontier_bbh(data: AdaptedData, hd_result: dict[str, Any]) -> dict[str, Any]:
    b = data.core[:, data.lookup["b_BH"]]
    pairs = np.asarray(data.arrays["total_cross_power_pairs"], dtype=float)
    hd = np.asarray(data.arrays["hd_template_pairs"], dtype=float)
    amp = pairs @ hd / max(float(np.sum(hd**2)), 1.0e-300)
    residual = pairs - amp[:, None] * hd[None, :]
    metrics = {
        "mean_anisotropy_contrast": np.mean(np.asarray(data.arrays["anisotropy_contrast_per_frequency"], dtype=float), axis=1),
        "anisotropy_frequency_slope": np.asarray(data.arrays["anisotropy_contrast_per_frequency"], dtype=float)[:, -1]
        - np.asarray(data.arrays["anisotropy_contrast_per_frequency"], dtype=float)[:, 0],
        "angular_pair_feature_rms": np.sqrt(np.mean(np.asarray(data.arrays["angular_pair_features"], dtype=float).reshape(len(b), -1) ** 2, axis=1)),
        "angular_mode_feature_rms": np.sqrt(np.mean(np.asarray(data.arrays["angular_mode_features"], dtype=float).reshape(len(b), -1) ** 2, axis=1)),
        "hd_residual_pair_rms": np.sqrt(np.mean(residual**2, axis=1)),
    }
    q1, q2 = np.quantile(b, [1.0 / 3.0, 2.0 / 3.0])
    groups = {"low_b_BH": b <= q1, "mid_b_BH": (b > q1) & (b <= q2), "high_b_BH": b > q2}
    rows = []
    for metric, values in metrics.items():
        rows.append(
            {
                "metric": metric,
                "pearson_r_with_b_BH": safe_corr(b, values),
                "low_median": float(np.median(values[groups["low_b_BH"]])),
                "mid_median": float(np.median(values[groups["mid_b_BH"]])),
                "high_median": float(np.median(values[groups["high_b_BH"]])),
            }
        )
    return {
        "status": "summary_level_angular_frontier_diagnostic_complete",
        "target_role": "b_BH remains an angular frontier coordinate, not a headline posterior target.",
        "b_BH_quantiles": {"q33": float(q1), "q67": float(q2)},
        "rows": rows,
        "source_file": str(ADAPTED_DATASET_PATH),
        "hd_projection_source": hd_result["status"],
    }


def plot_ablation_matrix(result: dict[str, Any], *, stem: str = "figureS_summary_ablation_matrix", copy: bool = False) -> dict[str, str]:
    settings = list(FEATURE_SETS.keys())
    values = np.zeros((len(TARGETS), len(settings)), dtype=float)
    lookup = {(row["target"], row["setting"]): row for row in result["rows"]}
    for i, target in enumerate(TARGETS):
        for j, setting in enumerate(settings):
            values[i, j] = float(lookup[(target, setting)]["delta_nmae_vs_full"])
    vmax = max(0.05, float(np.max(np.abs(values[:, 1:]))))
    fig, ax = plt.subplots(figsize=(6.9, 2.45), constrained_layout=True)
    im = ax.imshow(values, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    ax.set_xticks(np.arange(len(settings)), [s.replace("_", "\n") for s in settings])
    ax.set_yticks(np.arange(len(TARGETS)), [TARGET_LABELS[t] for t in TARGETS])
    ax.set_title("Linear summary-family ablation")
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            ax.text(j, i, f"{values[i, j]:+.2f}", ha="center", va="center", fontsize=6.4)
    cbar = fig.colorbar(im, ax=ax, shrink=0.82)
    cbar.set_label(r"$\Delta$NMAE relative to full")
    return save_figure(fig, stem, copy_to_reports=copy)


def plot_raw3d_vs_effective3d(
    result: dict[str, Any],
    *,
    stem: str = "figureS_raw3d_vs_effective3d_proxy",
    copy: bool = True,
) -> dict[str, str]:
    raw_targets = tuple(result["raw_3d"]["target_names"])
    eff_targets = tuple(result["effective_3d"]["target_names"])
    raw_metrics = result["raw_3d"]["metrics"]
    eff_metrics = result["effective_3d"]["metrics"]
    fig, axes = plt.subplots(1, 2, figsize=(7.05, 2.55), constrained_layout=True)

    raw_nmae = [raw_metrics["per_target"][name]["nmae"] for name in raw_targets]
    eff_nmae = [eff_metrics["per_target"][name]["nmae"] for name in eff_targets]
    x = np.arange(3)
    width = 0.35
    axes[0].bar(x - width / 2, raw_nmae, width=width, color="#8A9099", label="raw 3D")
    axes[0].bar(x + width / 2, eff_nmae, width=width, color="#009E73", label="effective 3D")
    axes[0].set_xticks(x, [r"$\beta$", r"$\phi_\star/\phi_{\rm eff}$", r"$\ell_M/m_{\rm eff}$"])
    axes[0].set_ylabel("NMAE")
    axes[0].set_title("Equal-dimension point recovery")
    axes[0].legend(loc="upper left")

    summary_names = ("mean NMAE", "max |corr|", "cond. no.")
    raw_summary = [
        raw_metrics["mean_nmae"],
        raw_metrics["max_abs_corr"],
        raw_metrics["error_covariance_condition_number"],
    ]
    eff_summary = [
        eff_metrics["mean_nmae"],
        eff_metrics["max_abs_corr"],
        eff_metrics["error_covariance_condition_number"],
    ]
    y = np.arange(len(summary_names))
    axes[1].barh(y + width / 2, raw_summary, height=width, color="#8A9099", label="raw 3D")
    axes[1].barh(y - width / 2, eff_summary, height=width, color="#009E73", label="effective 3D")
    axes[1].set_yticks(y, summary_names)
    axes[1].set_xscale("log")
    axes[1].set_title("Geometry of residuals")
    axes[1].set_xlabel("diagnostic value")

    for label, ax in zip(("a", "b"), axes, strict=True):
        ax.text(-0.12, 1.04, label, transform=ax.transAxes, fontweight="bold", fontsize=8.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, alpha=0.55)
    return save_figure(fig, stem, copy_to_reports=copy)


def plot_posterior_calibration(result: dict[str, Any], *, stem: str = "figureS_posterior_calibration", copy: bool = False) -> dict[str, str]:
    fig, axes = plt.subplots(1, 3, figsize=(7.05, 2.35), constrained_layout=True)
    rows = result["rows"]
    for row in rows:
        target = row["target"]
        payload = load_json(RECOVERY_RESULTS_PATH)["external"]
        cdf = np.asarray(payload["cdf_at_truth"], dtype=float)[:, TARGETS.index(target)]
        axes[0].hist(cdf, bins=np.linspace(0, 1, 11), histtype="step", linewidth=1.2, color=TARGET_COLORS[target], label=TARGET_LABELS[target])
        curve = row["coverage_curve"]
        axes[1].plot([item["nominal"] for item in curve], [item["empirical"] for item in curve], marker="o", color=TARGET_COLORS[target], label=TARGET_LABELS[target])
    axes[0].set_title("CDF at truth")
    axes[0].set_xlabel("posterior CDF")
    axes[0].set_ylabel("count")
    axes[1].plot([0, 1], [0, 1], color="#999999", linestyle="--", linewidth=0.9)
    axes[1].set_title("Gaussianized coverage")
    axes[1].set_xlabel("nominal")
    axes[1].set_ylabel("empirical")
    contractions = [row["contraction_truth_std_over_median_width"] for row in rows]
    axes[2].bar(np.arange(len(TARGETS)), contractions, color=[TARGET_COLORS[t] for t in TARGETS])
    axes[2].set_xticks(np.arange(len(TARGETS)), [TARGET_LABELS[t] for t in TARGETS])
    axes[2].set_ylabel("truth std / median width")
    axes[2].set_title("Posterior contraction")
    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, alpha=0.7)
    axes[0].legend(loc="upper center", bbox_to_anchor=(1.65, 1.28), ncol=3)
    return save_figure(fig, stem, copy_to_reports=copy)


def plot_hd_check(data: AdaptedData, result: dict[str, Any], *, stem: str = "figureS_hd_response_check", copy: bool = False) -> dict[str, str]:
    pairs = np.asarray(data.arrays["total_cross_power_pairs"], dtype=float)
    hd = np.asarray(data.arrays["hd_template_pairs"], dtype=float)
    median_pair = np.median(pairs, axis=0)
    amp = float(np.sum(median_pair * hd) / max(np.sum(hd**2), 1.0e-300))
    model = amp * hd
    residual_fraction = np.sqrt(np.mean((pairs - (pairs @ hd / max(np.sum(hd**2), 1.0e-300))[:, None] * hd[None, :]) ** 2, axis=1)) / np.maximum(
        np.sqrt(np.mean(((pairs @ hd / max(np.sum(hd**2), 1.0e-300))[:, None] * hd[None, :]) ** 2, axis=1)),
        1.0e-300,
    )
    fig, axes = plt.subplots(1, 2, figsize=(6.75, 2.4), constrained_layout=True)
    axes[0].scatter(hd, median_pair, s=32, color="#0072B2", edgecolor="white", linewidth=0.4)
    order = np.argsort(hd)
    axes[0].plot(hd[order], model[order], color="#171717", linewidth=1.0)
    axes[0].set_xlabel("HD template pair value")
    axes[0].set_ylabel("median pair summary")
    axes[0].set_title("Template projection")
    axes[1].hist(residual_fraction, bins=18, color="#56B4E9", edgecolor="white", linewidth=0.4)
    axes[1].axvline(result["median_rms_fractional_residual"], color="#171717", linewidth=1.0)
    axes[1].set_xlabel("RMS residual / fitted template")
    axes[1].set_ylabel("samples")
    axes[1].set_title("Residual distribution")
    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, alpha=0.7)
    return save_figure(fig, stem, copy_to_reports=copy)


def plot_overview(
    ablation_result: dict[str, Any],
    finite_result: dict[str, Any],
    angular_result: dict[str, Any],
    *,
    stem: str = "figureS_result_supplement_diagnostics",
    copy: bool = True,
) -> dict[str, str]:
    fig, axes = plt.subplots(1, 3, figsize=(7.15, 2.65), constrained_layout=True)
    settings = list(FEATURE_SETS.keys())
    values = np.zeros((len(TARGETS), len(settings)), dtype=float)
    lookup = {(row["target"], row["setting"]): row for row in ablation_result["rows"]}
    for i, target in enumerate(TARGETS):
        for j, setting in enumerate(settings):
            values[i, j] = float(lookup[(target, setting)]["delta_nmae_vs_full"])
    vmax = max(0.05, float(np.max(np.abs(values[:, 1:]))))
    im = axes[0].imshow(values, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    axes[0].set_xticks(np.arange(len(settings)), ["full", "no\nspec.", "no\nbright", "no\nangular", "amp.\nonly"])
    axes[0].set_yticks(np.arange(len(TARGETS)), [TARGET_LABELS[t] for t in TARGETS])
    axes[0].set_title("Summary ablation")
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            axes[0].text(j, i, f"{values[i, j]:+.2f}", ha="center", va="center", fontsize=5.8)
    fig.colorbar(im, ax=axes[0], shrink=0.68, label=r"$\Delta$NMAE")

    finite_rows = finite_result["rows"]
    metrics = ("H2_total", "H4_foreground", "finite_source_participation", "foreground_power_fraction")
    labels = (r"$H^{(2)}$", r"$H^{(4)}$", "particip.", "fg. frac.")
    groups = ("low_m_eff", "mid_m_eff", "high_m_eff")
    x = np.arange(len(metrics))
    width = 0.23
    for gi, group in enumerate(groups):
        group_values = []
        for metric in metrics:
            mid = next(row for row in finite_rows if row["group"] == "mid_m_eff" and row["metric"] == metric)["median"]
            value = next(row for row in finite_rows if row["group"] == group and row["metric"] == metric)["median"]
            group_values.append(np.log10(max(value, 1.0e-300) / max(mid, 1.0e-300)))
        axes[1].bar(x + (gi - 1) * width, group_values, width=width, label=group.replace("_m_eff", ""), color=["#9ECAE1", "#969696", "#009E73"][gi])
    axes[1].axhline(0.0, color="#777777", linewidth=0.7)
    axes[1].set_xticks(x, labels)
    axes[1].set_ylabel(r"$\log_{10}$ ratio to mid")
    axes[1].set_title(r"$m_{\rm eff}$ moment attribution")
    axes[1].legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.26))

    angular_rows = angular_result["rows"]
    metric_names = [row["metric"] for row in angular_rows]
    corr_values = [row["pearson_r_with_b_BH"] for row in angular_rows]
    y = np.arange(len(metric_names))
    axes[2].barh(y, corr_values, color="#CC79A7")
    axes[2].axvline(0.0, color="#777777", linewidth=0.7)
    axes[2].set_yticks(y, [name.replace("_", "\n") for name in metric_names])
    axes[2].set_xlabel(r"corr. with $b_{\rm BH}$")
    axes[2].set_title("Angular frontier")
    axes[2].set_xlim(-1.0, 1.0)

    for label, ax in zip(("a", "b", "c"), axes, strict=True):
        ax.text(-0.12, 1.04, label, transform=ax.transAxes, fontweight="bold", fontsize=8.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, alpha=0.55)
    return save_figure(fig, stem, copy_to_reports=copy)


def plot_calibration_response_overview(
    calibration_result: dict[str, Any],
    data: AdaptedData,
    hd_result: dict[str, Any],
    *,
    stem: str = "figureS_calibration_response_checks",
    copy: bool = True,
) -> dict[str, str]:
    fig, axes = plt.subplots(1, 3, figsize=(7.15, 2.55), constrained_layout=True)
    payload = load_json(RECOVERY_RESULTS_PATH)["external"]
    cdf_all = np.asarray(payload["cdf_at_truth"], dtype=float)
    for i, target in enumerate(TARGETS):
        axes[0].hist(
            cdf_all[:, i],
            bins=np.linspace(0, 1, 9),
            histtype="step",
            linewidth=1.15,
            color=TARGET_COLORS[target],
            label=TARGET_LABELS[target],
        )
    axes[0].set_title("Posterior CDF at truth")
    axes[0].set_xlabel("CDF")
    axes[0].set_ylabel("count")

    for row in calibration_result["rows"]:
        target = row["target"]
        curve = row["coverage_curve"]
        axes[1].plot(
            [item["nominal"] for item in curve],
            [item["empirical"] for item in curve],
            marker="o",
            color=TARGET_COLORS[target],
            label=TARGET_LABELS[target],
        )
    axes[1].plot([0, 1], [0, 1], linestyle="--", color="#8A9099", linewidth=0.8)
    axes[1].set_title("Coverage curve")
    axes[1].set_xlabel("nominal")
    axes[1].set_ylabel("empirical")

    pairs = np.asarray(data.arrays["total_cross_power_pairs"], dtype=float)
    hd = np.asarray(data.arrays["hd_template_pairs"], dtype=float)
    median_pair = np.median(pairs, axis=0)
    amp = float(np.sum(median_pair * hd) / max(np.sum(hd**2), 1.0e-300))
    model = amp * hd
    axes[2].scatter(hd, median_pair, s=30, color="#0072B2", edgecolor="white", linewidth=0.4)
    order = np.argsort(hd)
    axes[2].plot(hd[order], model[order], color="#171717", linewidth=1.0)
    axes[2].set_title("HD-template projection")
    axes[2].set_xlabel("template")
    axes[2].set_ylabel("median pair summary")

    for label, ax in zip(("a", "b", "c"), axes, strict=True):
        ax.text(-0.12, 1.04, label, transform=ax.transAxes, fontweight="bold", fontsize=8.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, alpha=0.55)
    axes[0].legend(loc="upper center", bbox_to_anchor=(1.65, 1.28), ncol=3)
    return save_figure(fig, stem, copy_to_reports=copy)


def main() -> None:
    apply_style()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    audit = asset_audit()
    write_json(OUTPUT_DIR / "asset_audit.json", audit)

    data = load_adapted_dataset()

    raw_eff = raw3d_vs_effective3d(data)
    write_json(OUTPUT_DIR / "raw3d_vs_effective3d_results.json", raw_eff)
    write_raw3d_csv(OUTPUT_DIR / "raw3d_vs_effective3d_results.csv", raw_eff)
    raw_eff_paths = plot_raw3d_vs_effective3d(raw_eff)

    ablation = summary_ablation(data)
    write_json(OUTPUT_DIR / "summary_ablation_results.json", ablation)
    write_ablation_csv(OUTPUT_DIR / "summary_ablation_results.csv", ablation)
    plot_ablation_matrix(ablation)

    calibration = posterior_calibration()
    write_json(OUTPUT_DIR / "posterior_calibration_results.json", calibration)
    calibration_paths = plot_posterior_calibration(calibration, copy=True)

    finite = finite_source_meff_attribution(data)
    write_json(OUTPUT_DIR / "finite_source_meff_attribution_results.json", finite)

    hd = hd_response_check(data)
    write_json(OUTPUT_DIR / "hd_response_check_results.json", hd)
    plot_hd_check(data, hd)

    angular = angular_frontier_bbh(data, hd)
    write_json(OUTPUT_DIR / "angular_frontier_bbh_results.json", angular)

    overview_paths = plot_overview(ablation, finite, angular)
    calibration_overview_paths = plot_calibration_response_overview(calibration, data, hd)

    manifest = {
        "output_dir": str(OUTPUT_DIR),
        "reports_image_dir": str(REPORT_IMAGE_DIR),
        "asset_audit": str(OUTPUT_DIR / "asset_audit.json"),
        "posterior_level_rerun_ready": audit["posterior_level_rerun_ready"],
        "posterior_level_rerun_status": audit["posterior_level_rerun_status"],
        "generated_results": [
            "raw3d_vs_effective3d_results.json",
            "summary_ablation_results.json",
            "posterior_calibration_results.json",
            "finite_source_meff_attribution_results.json",
            "hd_response_check_results.json",
            "angular_frontier_bbh_results.json",
        ],
        "manuscript_figures": {
            "raw3d_vs_effective3d_proxy": raw_eff_paths,
            "posterior_calibration": calibration_paths,
            "result_supplement_diagnostics": overview_paths,
            "calibration_response_checks": calibration_overview_paths,
        },
        "scientific_boundaries": {
            "target_set": "beta + phi_eff + m_eff",
            "raw_coordinates_role": "comparison / attribution / angular frontier only",
            "posterior_rerun": "not executed unless asset audit is ready",
        },
    }
    write_json(OUTPUT_DIR / "manifest.json", manifest)
    print(json.dumps(to_jsonable(manifest), ensure_ascii=False))


if __name__ == "__main__":
    main()
