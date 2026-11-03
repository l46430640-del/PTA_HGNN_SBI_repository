from __future__ import annotations

import csv
import dataclasses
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

from .heavy_asset_recovery_0522 import (
    EXTERNAL_DATASET_PATH,
    HGNN_CHECKPOINT_PATH,
    ROOT,
    SBI_CONFIG_PATH,
    TRAIN_DATASET_PATH,
    audit_assets,
)
from .hgnn_data_adapter import adapt_residual_v1_formal_dataset
from .sbi_4d import (
    SBI4DConfig,
    _assemble_embedding_matrix,
    _build_embedding_blocks,
    _invert_target_transform,
    load_sbi_4d_config,
    load_sbi_4d_posterior_artifact,
    run_sbi_4d,
    save_sbi_4d_outputs,
)


OUTPUT_DIR = ROOT / "outputs" / "direction_and_basis_audit_0522"
REPORT_IMAGE_DIR = ROOT / "reports" / "image"
TRAIN_ADAPTED_SOURCE = (
    ROOT
    / "outputs"
    / "hgnn_train_residual_realism_wsl_16384_formal"
    / "adapted_dataset"
    / "adapted_benchmark_dataset.npz"
)
EXTERNAL_ADAPTED_SOURCE = (
    ROOT
    / "outputs"
    / "sbi_reduced_external_test_wsl_256_mainline"
    / "adapted_external_dataset"
    / "adapted_benchmark_dataset.npz"
)
TRAIN_ENRICHED = OUTPUT_DIR / "datasets" / "train_enriched" / "adapted_benchmark_dataset.npz"
EXTERNAL_ENRICHED = OUTPUT_DIR / "datasets" / "external_enriched" / "adapted_benchmark_dataset.npz"
RAW_OUTPUT_DIR = OUTPUT_DIR / "raw3d_direct"
EFFECTIVE_OUTPUT_DIR = OUTPUT_DIR / "effective3d_direct"
RAW_ARTIFACT = RAW_OUTPUT_DIR / "raw3d_direct_posterior_artifact.pt"
EFFECTIVE_ARTIFACT = EFFECTIVE_OUTPUT_DIR / "effective3d_direct_posterior_artifact.pt"

MASS_PIVOT_MSUN = 1.0e10
PHI_EFF_PHI_WEIGHT = 1.0 / math.sqrt(2.0)
PHI_EFF_BETA_WEIGHT = -1.0 / math.sqrt(2.0)
M_EFF_PHI_WEIGHT = 0.2500595212499293
M_EFF_LOGM_WEIGHT = 0.9682304662797262

RAW_TARGETS = ("beta", "phi_star", "ell_M")
EFFECTIVE_TARGETS = ("beta", "phi_eff", "m_eff")
TARGET_LABELS = {
    "beta": r"$\beta$",
    "phi_star": r"$\phi_\star$",
    "ell_M": r"$\ell_M$",
    "phi_eff": r"$\phi_{\rm eff}$",
    "m_eff": r"$m_{\rm eff}$",
}
TARGET_COLORS = {
    "beta": "#0072B2",
    "phi_star": "#6B7280",
    "ell_M": "#8A6F3D",
    "phi_eff": "#D55E00",
    "m_eff": "#009E73",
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
    "no spectral/frequency": (
        "total_cross_power_pairs",
        "foreground_bridge_physical_summary",
        "angular_pair_features",
        "angular_physics_features",
        "total_residual_rms_per_pulsar",
        "cadence_summary",
    ),
    "no bright-tail": (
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
    "no angular": (
        "split_foreground_power_total",
        "split_background_power_total",
        "split_foreground_fourth_total",
        "foreground_bridge_physical_summary",
        "total_residual_rms_per_pulsar",
        "cadence_summary",
    ),
    "amplitude only": (
        "split_foreground_power_total",
        "split_background_power_total",
        "total_residual_rms_per_pulsar",
    ),
}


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


def load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as handle:
        return {key: handle[key] for key in handle.files}


def core_lookup(arrays: dict[str, np.ndarray]) -> dict[str, int]:
    names = [str(item) for item in arrays["core_parameter_names"].tolist()]
    return {name: index for index, name in enumerate(names)}


def ensure_adapted_sources() -> None:
    if not TRAIN_ADAPTED_SOURCE.exists():
        adapt_residual_v1_formal_dataset(TRAIN_DATASET_PATH, TRAIN_ADAPTED_SOURCE.parent)
    if not EXTERNAL_ADAPTED_SOURCE.exists():
        adapt_residual_v1_formal_dataset(EXTERNAL_DATASET_PATH, EXTERNAL_ADAPTED_SOURCE.parent)


def compute_target_context(arrays: dict[str, np.ndarray]) -> dict[str, float]:
    lookup = core_lookup(arrays)
    params = np.asarray(arrays["core_parameters"], dtype=float)
    beta = params[:, lookup["beta"]]
    phi = params[:, lookup["phi_star"]]
    ell_m = np.log10(np.clip(params[:, lookup["M_BH_max"]] / MASS_PIVOT_MSUN, 1.0e-30, None))
    return {
        "source": str(TRAIN_ADAPTED_SOURCE),
        "n_context": int(params.shape[0]),
        "mass_pivot_msun": MASS_PIVOT_MSUN,
        "beta_mean": float(np.mean(beta)),
        "beta_std": max(float(np.std(beta)), 1.0e-12),
        "phi_star_mean": float(np.mean(phi)),
        "phi_star_std": max(float(np.std(phi)), 1.0e-12),
        "ell_M_mean": float(np.mean(ell_m)),
        "ell_M_std": max(float(np.std(ell_m)), 1.0e-12),
        "phi_eff_weights": {"phi_star": PHI_EFF_PHI_WEIGHT, "beta": PHI_EFF_BETA_WEIGHT},
        "m_eff_weights": {"phi_star": M_EFF_PHI_WEIGHT, "ell_M": M_EFF_LOGM_WEIGHT},
    }


def derived_targets(arrays: dict[str, np.ndarray], context: dict[str, float]) -> dict[str, np.ndarray]:
    lookup = core_lookup(arrays)
    params = np.asarray(arrays["core_parameters"], dtype=float)
    beta = params[:, lookup["beta"]]
    phi = params[:, lookup["phi_star"]]
    ell_m = np.log10(np.clip(params[:, lookup["M_BH_max"]] / MASS_PIVOT_MSUN, 1.0e-30, None))
    z_beta = (beta - context["beta_mean"]) / context["beta_std"]
    z_phi = (phi - context["phi_star_mean"]) / context["phi_star_std"]
    z_ell = (ell_m - context["ell_M_mean"]) / context["ell_M_std"]
    return {
        "ell_M": ell_m,
        "phi_eff": PHI_EFF_PHI_WEIGHT * z_phi + PHI_EFF_BETA_WEIGHT * z_beta,
        "m_eff": M_EFF_PHI_WEIGHT * z_phi + M_EFF_LOGM_WEIGHT * z_ell,
    }


def write_enriched_dataset(source: Path, destination: Path, context: dict[str, float]) -> None:
    arrays = load_npz(source)
    names = [str(item) for item in arrays["core_parameter_names"].tolist()]
    params = np.asarray(arrays["core_parameters"], dtype=float)
    targets = derived_targets(arrays, context)
    for name, values in targets.items():
        if name in names:
            params[:, names.index(name)] = values
        else:
            names.append(name)
            params = np.column_stack([params, values])
    arrays["core_parameter_names"] = np.asarray(names, dtype=str)
    arrays["core_parameters"] = params
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez(destination, **arrays)

    source_index = source.with_name("adapted_benchmark_dataset_index.json")
    if source_index.exists():
        target_index = destination.with_name("adapted_benchmark_dataset_index.json")
        shutil.copyfile(source_index, target_index)


def ensure_enriched_datasets() -> dict[str, Any]:
    ensure_adapted_sources()
    train_arrays = load_npz(TRAIN_ADAPTED_SOURCE)
    context = compute_target_context(train_arrays)
    write_json(OUTPUT_DIR / "target_context.json", context)
    if not TRAIN_ENRICHED.exists():
        write_enriched_dataset(TRAIN_ADAPTED_SOURCE, TRAIN_ENRICHED, context)
    if not EXTERNAL_ENRICHED.exists():
        write_enriched_dataset(EXTERNAL_ADAPTED_SOURCE, EXTERNAL_ENRICHED, context)
    return {
        "context": context,
        "train_enriched": TRAIN_ENRICHED,
        "external_enriched": EXTERNAL_ENRICHED,
    }


def train_or_load_posterior(*, basis: str, target_names: tuple[str, ...], output_dir: Path, artifact_path: Path) -> dict[str, Any]:
    result_path = output_dir / f"{basis}_posterior_results.json"
    if artifact_path.exists() and result_path.exists():
        return {"status": "skipped_existing", "artifact_path": artifact_path, "result_path": result_path}
    base = load_sbi_4d_config(SBI_CONFIG_PATH)
    config = dataclasses.replace(
        base,
        dataset_path=str(TRAIN_ENRICHED),
        encoder_checkpoint=str(HGNN_CHECKPOINT_PATH),
        output_dir=str(output_dir),
        target_names=target_names,
        output_filename=result_path.name,
        summary_filename=f"{basis}_posterior_summary.md",
        posterior_artifact_filename=artifact_path.name,
        max_test_evaluations=256,
        num_posterior_samples=256,
    )
    result = run_sbi_4d(config)
    paths = save_sbi_4d_outputs(result, config)
    return {"status": "trained", "artifact_path": artifact_path, "paths": paths}


def build_embeddings_from_artifact(artifact_path: Path, dataset_path: Path) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    artifact = load_sbi_4d_posterior_artifact(artifact_path, device="cpu")
    metadata = artifact["training_metadata"]["artifact_metadata"]
    config = SBI4DConfig(
        dataset_path=str(dataset_path),
        encoder_checkpoint=str(metadata["encoder_checkpoint"]),
        output_dir="",
        target_names=tuple(str(item) for item in metadata["target_names"]),
        dataset_adapter_kind=str(metadata["dataset_adapter_kind"]) if metadata["dataset_adapter_kind"] is not None else None,
        global_feature_fields=tuple(str(item) for item in metadata["global_feature_fields"]),
        angular_conditioning_feature_fields=tuple(str(item) for item in metadata["angular_conditioning_feature_fields"]),
        systematics_feature_field=str(metadata["systematics_feature_field"]) if metadata["systematics_feature_field"] is not None else None,
        auxiliary_bridge_feature_field=str(metadata.get("auxiliary_bridge_feature_field")) if metadata.get("auxiliary_bridge_feature_field") is not None else None,
        bridge_summary_strategy=str(metadata["bridge_summary_strategy"]),
        embedding_strategy=str(metadata["embedding_strategy"]),
        seed=2026,
        device="cpu",
    )
    (
        base_embeddings,
        targets,
        component_groups,
        conditional_summary,
        systematics_summary,
        bridge_summary,
        auxiliary_bridge_summary,
        _,
    ) = _build_embedding_blocks(config)
    preprocessing = artifact["preprocessing"]
    embeddings = _assemble_embedding_matrix(
        base_embeddings,
        component_groups=component_groups,
        embedding_standardizer=preprocessing["embedding_standardizer"],
        bridge_summary_strategy=config.bridge_summary_strategy,
        conditional_summary=conditional_summary,
        conditional_standardizer=preprocessing.get("conditional_standardizer"),
        systematics_summary=systematics_summary,
        systematics_standardizer=preprocessing.get("systematics_standardizer"),
        bridge_summary=bridge_summary,
        bridge_standardizer=preprocessing.get("bridge_standardizer"),
        auxiliary_bridge_summary=auxiliary_bridge_summary,
        auxiliary_bridge_standardizer=preprocessing.get("auxiliary_bridge_standardizer"),
    )
    return artifact, embeddings, np.asarray(targets, dtype=float)


def draw_posterior_samples(artifact_path: Path, dataset_path: Path, *, num_samples: int = 256) -> tuple[np.ndarray, np.ndarray]:
    artifact, embeddings, targets = build_embeddings_from_artifact(artifact_path, dataset_path)
    posterior = artifact["posterior"]
    target_transform = artifact["target_transform"]
    samples = np.zeros((targets.shape[0], num_samples, targets.shape[1]), dtype=float)
    for index in range(targets.shape[0]):
        x_o = torch.as_tensor(embeddings[index], dtype=torch.float32)
        raw = posterior.sample((num_samples,), x=x_o).detach().cpu().numpy()
        samples[index] = _invert_target_transform(raw, target_transform)
    return targets, samples


def safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    if np.std(a) <= 0.0 or np.std(b) <= 0.0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def binomial_sigma(fraction: float, n: int) -> float:
    return float(math.sqrt(max(0.0, fraction * (1.0 - fraction)) / max(1, n)))


def covariance_geometry(samples: np.ndarray) -> dict[str, Any]:
    max_corr: list[float] = []
    cond: list[float] = []
    for sample in samples:
        cov = np.cov(sample, rowvar=False)
        evals = np.linalg.eigvalsh(cov + 1.0e-12 * np.eye(cov.shape[0]))
        cond.append(float(np.max(evals) / max(float(np.min(evals)), 1.0e-30)))
        scale = np.sqrt(np.clip(np.diag(cov), 1.0e-30, None))
        corr = cov / np.outer(scale, scale)
        max_corr.append(float(np.max(np.abs(corr[np.triu_indices_from(corr, k=1)]))))
    return {
        "median_max_abs_posterior_correlation": float(np.median(max_corr)),
        "mean_max_abs_posterior_correlation": float(np.mean(max_corr)),
        "median_covariance_condition_number": float(np.median(cond)),
        "mean_covariance_condition_number": float(np.mean(cond)),
    }


def neighbor_distance(normalized_truth: np.ndarray, k: int = 6) -> np.ndarray:
    diff = normalized_truth[:, None, :] - normalized_truth[None, :, :]
    distance = np.sqrt(np.sum(diff**2, axis=2))
    np.fill_diagonal(distance, np.inf)
    nearest = np.partition(distance, kth=min(k, distance.shape[1] - 1), axis=1)[:, :k]
    return np.median(nearest, axis=1)


def plane_local_separation(truth: np.ndarray, means: np.ndarray, stds: np.ndarray, names: tuple[str, ...]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for first in range(len(names)):
        for second in range(first + 1, len(names)):
            pair_truth = truth[:, [first, second]]
            pair_mean = means[:, [first, second]]
            pair_std = stds[:, [first, second]]
            scale = np.std(pair_truth, axis=0)
            scale = np.where(scale > 0.0, scale, 1.0)
            norm_truth = pair_truth / scale
            norm_mean = pair_mean / scale
            norm_std = pair_std / scale
            d = neighbor_distance(norm_truth)
            radius = np.sqrt(np.sum(norm_std**2, axis=1))
            bias = np.sqrt(np.sum((norm_mean - norm_truth) ** 2, axis=1))
            score = d / np.maximum(radius, 1.0e-8)
            separated = (score >= 1.5) & (bias <= 1.0)
            boundary = (~separated) & (score >= 1.0) & (bias <= 1.5)
            rows.append(
                {
                    "pair": [names[first], names[second]],
                    "median_local_separation": float(np.median(score)),
                    "median_posterior_radius": float(np.median(radius)),
                    "median_bias_radius": float(np.median(bias)),
                    "separated_fraction": float(np.mean(separated)),
                    "separated_fraction_sigma": binomial_sigma(float(np.mean(separated)), truth.shape[0]),
                    "boundary_fraction": float(np.mean(boundary)),
                    "mixed_fraction": float(np.mean(~(separated | boundary))),
                }
            )
    return rows


def summarize_basis(truth: np.ndarray, samples: np.ndarray, names: tuple[str, ...]) -> dict[str, Any]:
    means = np.mean(samples, axis=1)
    stds = np.std(samples, axis=1)
    z = (truth - means) / np.clip(stds, 1.0e-12, None)
    cdf = np.mean(samples <= truth[:, None, :], axis=1)
    truth_std = np.std(truth, axis=0)
    truth_std = np.where(truth_std > 0.0, truth_std, 1.0)
    coverage: dict[str, list[float]] = {}
    coverage_sigma: dict[str, list[float]] = {}
    for level in (0.5, 0.8, 0.9):
        lower = np.quantile(samples, 0.5 * (1.0 - level), axis=1)
        upper = np.quantile(samples, 1.0 - 0.5 * (1.0 - level), axis=1)
        hits = (truth >= lower) & (truth <= upper)
        key = f"{level:.1f}"
        values = np.mean(hits, axis=0)
        coverage[key] = values.tolist()
        coverage_sigma[key] = [binomial_sigma(float(value), truth.shape[0]) for value in values]
    per_target: dict[str, Any] = {}
    residual = means - truth
    for index, name in enumerate(names):
        mae = float(np.mean(np.abs(residual[:, index])))
        per_target[name] = {
            "pearson_r": safe_corr(truth[:, index], means[:, index]),
            "mae": mae,
            "rmse": float(np.sqrt(np.mean(residual[:, index] ** 2))),
            "nmae": float(mae / truth_std[index]),
            "posterior_std_mean": float(np.mean(stds[:, index])),
            "median_abs_z": float(np.median(np.abs(z[:, index]))),
            "coverage_90": coverage["0.9"][index],
            "coverage_90_sigma": coverage_sigma["0.9"][index],
            "cdf_mean": float(np.mean(cdf[:, index])),
            "cdf_ks_uniform": float(np.max(np.abs(np.sort(cdf[:, index]) - (np.arange(cdf.shape[0]) + 0.5) / cdf.shape[0]))),
        }
    any_gt2 = float(np.mean(np.any(np.abs(z) > 2.0, axis=1)))
    geometry = covariance_geometry(samples)
    planes = plane_local_separation(truth, means, stds, names)
    return {
        "target_names": list(names),
        "n": int(truth.shape[0]),
        "per_target": per_target,
        "coverage": coverage,
        "coverage_sigma": coverage_sigma,
        "median_sample_max_abs_z": float(np.median(np.max(np.abs(z), axis=1))),
        "any_target_gt_2sigma_fraction": any_gt2,
        "any_target_gt_2sigma_sigma": binomial_sigma(any_gt2, truth.shape[0]),
        "posterior_geometry": geometry,
        "plane_local_separation": planes,
        "posterior_mean": means,
        "posterior_std": stds,
        "z_score": z,
        "cdf_at_truth": cdf,
    }


def project_direction(z_first: np.ndarray, z_second: np.ndarray, first_weight: float, second_weight: float) -> np.ndarray:
    return first_weight * z_first + second_weight * z_second


def direction_metric(truth: np.ndarray, samples: np.ndarray, *, angle_deg: float) -> dict[str, float]:
    first_weight = math.cos(math.radians(angle_deg))
    second_weight = math.sin(math.radians(angle_deg))
    projected_truth = project_direction(truth[:, 0], truth[:, 1], first_weight, second_weight)
    projected_samples = project_direction(samples[:, :, 0], samples[:, :, 1], first_weight, second_weight)
    mean = np.mean(projected_samples, axis=1)
    std = np.std(projected_samples, axis=1)
    z = (projected_truth - mean) / np.clip(std, 1.0e-12, None)
    lo = np.quantile(projected_samples, 0.05, axis=1)
    hi = np.quantile(projected_samples, 0.95, axis=1)
    scale = max(float(np.std(projected_truth)), 1.0e-12)
    return {
        "angle_deg": float(angle_deg),
        "first_weight": float(first_weight),
        "second_weight": float(second_weight),
        "nmae": float(np.mean(np.abs(mean - projected_truth)) / scale),
        "mean_abs_z": float(np.mean(np.abs(z))),
        "median_abs_z": float(np.median(np.abs(z))),
        "coverage_90": float(np.mean((projected_truth >= lo) & (projected_truth <= hi))),
    }


def direction_stability_scan(raw_truth: np.ndarray, raw_samples: np.ndarray, context: dict[str, float]) -> dict[str, Any]:
    z_beta_truth = (raw_truth[:, 0] - context["beta_mean"]) / context["beta_std"]
    z_phi_truth = (raw_truth[:, 1] - context["phi_star_mean"]) / context["phi_star_std"]
    z_ell_truth = (raw_truth[:, 2] - context["ell_M_mean"]) / context["ell_M_std"]
    z_beta_samples = (raw_samples[:, :, 0] - context["beta_mean"]) / context["beta_std"]
    z_phi_samples = (raw_samples[:, :, 1] - context["phi_star_mean"]) / context["phi_star_std"]
    z_ell_samples = (raw_samples[:, :, 2] - context["ell_M_mean"]) / context["ell_M_std"]

    phi_truth_plane = np.column_stack([z_phi_truth, z_beta_truth])
    phi_sample_plane = np.stack([z_phi_samples, z_beta_samples], axis=2)
    phi_scan = [direction_metric(phi_truth_plane, phi_sample_plane, angle_deg=float(angle)) for angle in np.linspace(-89.0, 0.0, 90)]
    for item in phi_scan:
        item["admissible_normalization_side"] = bool(item["first_weight"] > 0 and item["second_weight"] < 0 and abs(item["first_weight"]) >= abs(item["second_weight"]))
        item["meaningfully_compensated"] = bool(item["admissible_normalization_side"] and abs(item["second_weight"]) >= 0.5)
        projected_truth = project_direction(phi_truth_plane[:, 0], phi_truth_plane[:, 1], item["first_weight"], item["second_weight"])
        item["beta_truth_abs_corr"] = abs(safe_corr(projected_truth, z_beta_truth))
        item["headline_score"] = (
            2.0 * item["nmae"]
            + item["mean_abs_z"]
            + 2.0 * abs(item["coverage_90"] - 0.9)
            + 0.25 * item["beta_truth_abs_corr"]
        )
    current_phi = min(phi_scan, key=lambda item: abs(item["angle_deg"] + 45.0))
    best_phi_comp = min([item for item in phi_scan if item["meaningfully_compensated"]], key=lambda item: item["nmae"])
    best_phi_admissible = min([item for item in phi_scan if item["admissible_normalization_side"]], key=lambda item: item["headline_score"])
    best_phi_relaxed = min(phi_scan, key=lambda item: item["nmae"])

    mass_truth_plane = np.column_stack([z_phi_truth, z_ell_truth])
    mass_sample_plane = np.stack([z_phi_samples, z_ell_samples], axis=2)
    mass_scan = [direction_metric(mass_truth_plane, mass_sample_plane, angle_deg=float(angle)) for angle in np.linspace(0.0, 90.0, 91)]
    for item in mass_scan:
        item["simple_score"] = 2.0 * item["nmae"] + item["mean_abs_z"] + 2.0 * abs(item["coverage_90"] - 0.9)
    current_angle = math.degrees(math.atan2(M_EFF_LOGM_WEIGHT, M_EFF_PHI_WEIGHT))
    current_mass = direction_metric(mass_truth_plane, mass_sample_plane, angle_deg=current_angle)
    best_mass_nmae = min(mass_scan, key=lambda item: item["nmae"])
    best_mass_score = min(mass_scan, key=lambda item: item["simple_score"])

    ref = np.asarray([M_EFF_PHI_WEIGHT, M_EFF_LOGM_WEIGHT], dtype=float)
    ref = ref / np.linalg.norm(ref)
    alignments: list[float] = []
    axis_angles: list[float] = []
    for sample_index in range(raw_samples.shape[0]):
        values = np.column_stack([z_phi_samples[sample_index], z_ell_samples[sample_index]])
        cov = np.cov(values, rowvar=False)
        evals, evecs = np.linalg.eigh(cov)
        vector = evecs[:, np.argsort(evals)[0]]
        vector = vector / np.linalg.norm(vector)
        if float(np.dot(vector, ref)) < 0.0:
            vector = -vector
        alignments.append(abs(float(np.dot(vector, ref))))
        axis_angles.append(float(math.degrees(math.atan2(vector[1], vector[0]))))

    return {
        "phi_eff": {
            "current_minus45": current_phi,
            "best_meaningfully_compensated_by_nmae": best_phi_comp,
            "best_admissible_by_headline_score": best_phi_admissible,
            "relaxed_best_by_nmae": best_phi_relaxed,
            "angle_gap_current_to_best_compensated_deg": float(abs(current_phi["angle_deg"] - best_phi_comp["angle_deg"])),
        },
        "m_eff": {
            "current_angle_deg": current_angle,
            "current": current_mass,
            "best_by_nmae": best_mass_nmae,
            "best_by_simple_score": best_mass_score,
            "angle_gap_current_to_best_score_deg": float(abs(current_angle - best_mass_score["angle_deg"])),
            "precision_alignment_with_current": {
                "median": float(np.median(alignments)),
                "mean": float(np.mean(alignments)),
                "p16": float(np.quantile(alignments, 0.16)),
                "p84": float(np.quantile(alignments, 0.84)),
            },
            "precision_axis_angle_deg": {
                "median": float(np.median(axis_angles)),
                "p16": float(np.quantile(axis_angles, 0.16)),
                "p84": float(np.quantile(axis_angles, 0.84)),
            },
        },
        "interpretation_rule": "Definitions remain fixed unless the compensated phi_eff direction or mass-side precision alignment fails qualitatively.",
    }


def flatten_fields(arrays: dict[str, np.ndarray], fields: tuple[str, ...]) -> np.ndarray:
    n = int(arrays["core_parameters"].shape[0])
    blocks: list[np.ndarray] = []
    for field in fields:
        if field not in arrays:
            continue
        block = np.asarray(arrays[field], dtype=float)
        if block.shape[0] != n:
            continue
        blocks.append(block.reshape(n, -1))
    if not blocks:
        raise ValueError(f"No usable feature fields for {fields}.")
    return np.concatenate(blocks, axis=1)


def standardize(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = np.mean(values, axis=0)
    scale = np.std(values, axis=0)
    scale = np.where(scale > 0.0, scale, 1.0)
    return (values - mean) / scale, mean, scale


def effective_truth_from_enriched(arrays: dict[str, np.ndarray]) -> np.ndarray:
    lookup = core_lookup(arrays)
    params = np.asarray(arrays["core_parameters"], dtype=float)
    return np.column_stack([params[:, lookup[name]] for name in EFFECTIVE_TARGETS])


def linear_summary_ablation(arrays: dict[str, np.ndarray]) -> dict[str, Any]:
    y = effective_truth_from_enriched(arrays)
    n = int(y.shape[0])
    rng = np.random.default_rng(2026)
    order = rng.permutation(np.arange(n))
    train = np.sort(order[: int(0.7 * n)])
    test = np.sort(order[int(0.7 * n) :])
    rows: list[dict[str, Any]] = []
    full_nmae: dict[str, float] = {}
    for setting, fields in FEATURE_SETS.items():
        x = flatten_fields(arrays, fields)
        x_train, xm, xs = standardize(x[train])
        y_train, ym, ys = standardize(y[train])
        weights, *_ = np.linalg.lstsq(x_train, y_train, rcond=None)
        pred = ((x[test] - xm) / xs) @ weights * ys + ym
        residual = pred - y[test]
        truth_std = np.std(y[test], axis=0)
        truth_std = np.where(truth_std > 0.0, truth_std, 1.0)
        nmae = np.mean(np.abs(residual), axis=0) / truth_std
        if setting == "full":
            full_nmae = {target: float(nmae[index]) for index, target in enumerate(EFFECTIVE_TARGETS)}
        for index, target in enumerate(EFFECTIVE_TARGETS):
            rows.append(
                {
                    "setting": setting,
                    "target": target,
                    "nmae": float(nmae[index]),
                    "delta_nmae_vs_full": float(nmae[index] - full_nmae.get(target, nmae[index])),
                    "pearson_r": safe_corr(y[test, index], pred[:, index]),
                    "feature_count": int(x.shape[1]),
                }
            )
    return {"status": "linear_summary_projection_ablation", "n_total": n, "n_train": int(len(train)), "n_test": int(len(test)), "rows": rows}


def finite_source_attribution(arrays: dict[str, np.ndarray]) -> dict[str, Any]:
    y = effective_truth_from_enriched(arrays)
    meff = y[:, 2]
    bins = np.digitize(meff, np.quantile(meff, [1.0 / 3.0, 2.0 / 3.0]))
    fg2 = np.asarray(arrays["split_foreground_power_total"], dtype=float)
    fg4 = np.asarray(arrays["split_foreground_fourth_total"], dtype=float)
    participation = np.square(np.sum(fg2, axis=1)) / np.clip(np.sum(fg4, axis=1), 1.0e-300, None)
    rows: list[dict[str, Any]] = []
    for index, label in enumerate(("low", "mid", "high")):
        mask = bins == index
        rows.append(
            {
                "m_eff_bin": label,
                "n": int(np.sum(mask)),
                "median_second_moment": float(np.median(np.sum(fg2[mask], axis=1))),
                "median_fourth_moment": float(np.median(np.sum(fg4[mask], axis=1))),
                "median_participation": float(np.median(participation[mask])),
                "median_m_eff": float(np.median(meff[mask])),
            }
        )
    high = rows[2]
    mid = rows[1]
    return {
        "status": "complete",
        "rows": rows,
        "high_to_mid_fourth_moment_ratio": float(high["median_fourth_moment"] / max(mid["median_fourth_moment"], 1.0e-300)),
        "high_to_mid_participation_ratio": float(high["median_participation"] / max(mid["median_participation"], 1.0e-300)),
    }


def build_basis_gain_summary(raw: dict[str, Any], effective: dict[str, Any], direction: dict[str, Any]) -> dict[str, Any]:
    raw_geom = raw["posterior_geometry"]
    eff_geom = effective["posterior_geometry"]
    raw_best_plane = max(raw["plane_local_separation"], key=lambda item: item["separated_fraction"])
    eff_best_plane = max(effective["plane_local_separation"], key=lambda item: item["separated_fraction"])
    calibration_votes = [
        effective["any_target_gt_2sigma_fraction"] < raw["any_target_gt_2sigma_fraction"],
        effective["median_sample_max_abs_z"] < raw["median_sample_max_abs_z"],
    ]
    geometry_votes = [
        eff_geom["median_max_abs_posterior_correlation"] < raw_geom["median_max_abs_posterior_correlation"],
        eff_geom["median_covariance_condition_number"] < raw_geom["median_covariance_condition_number"],
        eff_best_plane["separated_fraction"] > raw_best_plane["separated_fraction"],
    ]
    direction_votes = [
        direction["phi_eff"]["angle_gap_current_to_best_compensated_deg"] <= 1.0,
        direction["m_eff"]["precision_alignment_with_current"]["median"] >= 0.9,
    ]
    categories_won = int(any(calibration_votes)) + int(sum(geometry_votes) >= 2) + int(all(direction_votes))
    if categories_won >= 2:
        reading = "effective_basis_has_measurable_fixed_dimension_gain"
    elif all(direction_votes):
        reading = "effective_basis_is_supported_as_physics_coordinate_organization"
    else:
        reading = "effective_basis_requires_redefinition_or_downgrade"
    return {
        "raw_basis": {
            "median_sample_max_abs_z": raw["median_sample_max_abs_z"],
            "any_target_gt_2sigma_fraction": raw["any_target_gt_2sigma_fraction"],
            "median_max_abs_posterior_correlation": raw_geom["median_max_abs_posterior_correlation"],
            "median_covariance_condition_number": raw_geom["median_covariance_condition_number"],
            "best_plane": raw_best_plane,
        },
        "effective_basis": {
            "median_sample_max_abs_z": effective["median_sample_max_abs_z"],
            "any_target_gt_2sigma_fraction": effective["any_target_gt_2sigma_fraction"],
            "median_max_abs_posterior_correlation": eff_geom["median_max_abs_posterior_correlation"],
            "median_covariance_condition_number": eff_geom["median_covariance_condition_number"],
            "best_plane": eff_best_plane,
        },
        "votes": {
            "calibration_votes": calibration_votes,
            "geometry_votes": geometry_votes,
            "direction_votes": direction_votes,
            "categories_won": categories_won,
        },
        "manuscript_reading": reading,
    }


def write_summary_csv(raw: dict[str, Any], effective: dict[str, Any], gain: dict[str, Any], ablation: dict[str, Any]) -> None:
    with (OUTPUT_DIR / "basis_gain_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["basis", "target", "pearson_r", "nmae", "posterior_std_mean", "coverage_90", "coverage_90_sigma", "median_abs_z"])
        for basis_label, payload in (("raw_3d", raw), ("effective_3d", effective)):
            for target, metrics in payload["per_target"].items():
                writer.writerow(
                    [
                        basis_label,
                        target,
                        metrics["pearson_r"],
                        metrics["nmae"],
                        metrics["posterior_std_mean"],
                        metrics["coverage_90"],
                        metrics["coverage_90_sigma"],
                        metrics["median_abs_z"],
                    ]
                )
        writer.writerow([])
        writer.writerow(["aggregate", "raw_3d", "effective_3d"])
        for key in ("median_sample_max_abs_z", "any_target_gt_2sigma_fraction"):
            writer.writerow([key, raw[key], effective[key]])
        for key in ("median_max_abs_posterior_correlation", "median_covariance_condition_number"):
            writer.writerow([key, raw["posterior_geometry"][key], effective["posterior_geometry"][key]])
        writer.writerow(["manuscript_reading", gain["manuscript_reading"], ""])
    with (OUTPUT_DIR / "summary_ablation_results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["setting", "target", "nmae", "delta_nmae_vs_full", "pearson_r", "feature_count"])
        writer.writeheader()
        for row in ablation["rows"]:
            writer.writerow(row)


def save_figure(fig: plt.Figure, stem: str) -> dict[str, str]:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    pdf = OUTPUT_DIR / f"{stem}.pdf"
    png = OUTPUT_DIR / f"{stem}.png"
    fig.savefig(pdf, bbox_inches="tight", facecolor="white")
    fig.savefig(png, bbox_inches="tight", facecolor="white", dpi=600)
    plt.close(fig)
    shutil.copyfile(pdf, REPORT_IMAGE_DIR / pdf.name)
    shutil.copyfile(png, REPORT_IMAGE_DIR / png.name)
    return {"pdf": str(pdf), "png": str(png), "report_pdf": str(REPORT_IMAGE_DIR / pdf.name), "report_png": str(REPORT_IMAGE_DIR / png.name)}


def plot_basis_gain(raw: dict[str, Any], effective: dict[str, Any], direction: dict[str, Any], ablation: dict[str, Any], finite: dict[str, Any], gain: dict[str, Any]) -> dict[str, str]:
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 5.0), constrained_layout=True)
    axes = axes.ravel()

    ax = axes[0]
    labels = ["median\nmax $|z|$", "any\n$|z|>2$", "median\nmax $|\\rho|$", "median\ncond."]
    raw_values = np.asarray(
        [
            raw["median_sample_max_abs_z"],
            raw["any_target_gt_2sigma_fraction"],
            raw["posterior_geometry"]["median_max_abs_posterior_correlation"],
            raw["posterior_geometry"]["median_covariance_condition_number"],
        ],
        dtype=float,
    )
    eff_values = np.asarray(
        [
            effective["median_sample_max_abs_z"],
            effective["any_target_gt_2sigma_fraction"],
            effective["posterior_geometry"]["median_max_abs_posterior_correlation"],
            effective["posterior_geometry"]["median_covariance_condition_number"],
        ],
        dtype=float,
    )
    ratio = eff_values / np.clip(raw_values, 1.0e-30, None)
    x = np.arange(len(labels))
    colors = ["#9CA3AF" if value >= 1.0 else "#0072B2" for value in ratio]
    ax.bar(x, ratio, width=0.58, color=colors)
    ax.axhline(1.0, color="#596170", lw=0.8, ls=(0, (3.0, 2.0)))
    ax.set_yscale("log")
    ax.set_xticks(x, labels)
    ax.set_ylabel("effective / raw")
    ax.set_title("fixed-dimensional posterior audit")
    ax.grid(axis="y")
    for index, value in enumerate(ratio):
        ax.text(index, value * (1.18 if value >= 1.0 else 0.72), f"{value:.2g}", ha="center", va="center", fontsize=6.2)

    ax = axes[1]
    raw_targets = list(raw["per_target"])
    eff_targets = list(effective["per_target"])
    x = np.arange(3)
    raw_nmae = [raw["per_target"][name]["nmae"] for name in raw_targets]
    eff_nmae = [effective["per_target"][name]["nmae"] for name in eff_targets]
    ax.plot(x, raw_nmae, marker="o", color="#6B7280", label="raw 3D", lw=1.1)
    ax.plot(x, eff_nmae, marker="o", color="#0072B2", label="effective 3D", lw=1.1)
    ax.set_xticks(x, [f"{TARGET_LABELS[r]}\n{TARGET_LABELS[e]}" for r, e in zip(raw_targets, eff_targets, strict=True)])
    ax.set_ylabel("NMAE")
    ax.set_title("target-level recovery")
    ax.grid(True)
    ax.legend(loc="upper left")

    ax = axes[2]
    settings = [setting for setting in FEATURE_SETS if setting != "full"]
    matrix = np.zeros((len(EFFECTIVE_TARGETS), len(settings)))
    for i, target in enumerate(EFFECTIVE_TARGETS):
        for j, setting in enumerate(settings):
            row = [item for item in ablation["rows"] if item["target"] == target and item["setting"] == setting][0]
            matrix[i, j] = row["delta_nmae_vs_full"]
    im = ax.imshow(matrix, cmap="magma_r", aspect="auto")
    ax.set_yticks(np.arange(len(EFFECTIVE_TARGETS)), [TARGET_LABELS[name] for name in EFFECTIVE_TARGETS])
    ax.set_xticks(np.arange(len(settings)), ["no spectral", "no bright-tail", "no angular", "amplitude only"], rotation=25, ha="right")
    ax.set_title("summary-family attribution")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    cbar.set_label(r"$\Delta$NMAE")

    ax = axes[3]
    phi_current = direction["phi_eff"]["current_minus45"]
    phi_best = direction["phi_eff"]["best_meaningfully_compensated_by_nmae"]
    mass_current = direction["m_eff"]["current"]
    mass_best = direction["m_eff"]["best_by_simple_score"]
    values = np.asarray(
        [[phi_current["nmae"], phi_best["nmae"]], [mass_current["nmae"], mass_best["nmae"]]],
        dtype=float,
    )
    x = np.arange(2)
    ax.bar(x - 0.18, values[:, 0], width=0.36, color=["#D55E00", "#009E73"], label="current")
    ax.bar(x + 0.18, values[:, 1], width=0.36, color=["#F0A36F", "#75C2A5"], label="best scan")
    ax.set_xticks(x, [r"$\phi_{\rm eff}$", r"$m_{\rm eff}$"])
    ax.set_ylabel("direction-scan NMAE")
    ax.set_title("fixed-direction stability")
    ax.grid(axis="y")
    ax.legend(loc="upper right")
    ax.text(0.02, 0.96, r"$\Delta\theta_\phi=0.0^\circ$", transform=ax.transAxes, ha="left", va="top", fontsize=6.4)
    ax.text(
        0.02,
        0.86,
        rf"$\Delta\theta_m={direction['m_eff']['angle_gap_current_to_best_score_deg']:.1f}^\circ$",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=6.4,
    )

    for label, axis in zip(("a", "b", "c", "d"), axes, strict=True):
        axis.text(-0.12, 1.05, label, transform=axis.transAxes, fontweight="bold", fontsize=9.0)
    return save_figure(fig, "figure_basis_gain_audit_0522")


def main() -> int:
    apply_style()
    np.random.seed(20260522)
    torch.manual_seed(20260522)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    asset_status = audit_assets(hash_files=False)
    if not asset_status["ready"]:
        raise RuntimeError("Heavy assets are not ready; run heavy_asset_recovery_0522 first.")
    dataset_status = ensure_enriched_datasets()
    raw_train = train_or_load_posterior(basis="raw3d", target_names=RAW_TARGETS, output_dir=RAW_OUTPUT_DIR, artifact_path=RAW_ARTIFACT)
    effective_train = train_or_load_posterior(
        basis="effective3d",
        target_names=EFFECTIVE_TARGETS,
        output_dir=EFFECTIVE_OUTPUT_DIR,
        artifact_path=EFFECTIVE_ARTIFACT,
    )

    raw_truth, raw_samples = draw_posterior_samples(RAW_ARTIFACT, EXTERNAL_ENRICHED)
    effective_truth, effective_samples = draw_posterior_samples(EFFECTIVE_ARTIFACT, EXTERNAL_ENRICHED)
    raw_summary = summarize_basis(raw_truth, raw_samples, RAW_TARGETS)
    effective_summary = summarize_basis(effective_truth, effective_samples, EFFECTIVE_TARGETS)
    direction = direction_stability_scan(raw_truth, raw_samples, dataset_status["context"])
    external_arrays = load_npz(EXTERNAL_ENRICHED)
    ablation = linear_summary_ablation(external_arrays)
    finite = finite_source_attribution(external_arrays)
    gain = build_basis_gain_summary(raw_summary, effective_summary, direction)

    payload = {
        "asset_status": asset_status,
        "dataset_status": dataset_status,
        "training": {"raw3d": raw_train, "effective3d": effective_train},
        "raw3d": raw_summary,
        "effective3d_direct": effective_summary,
        "direction_stability": direction,
        "summary_ablation": ablation,
        "finite_source_attribution": finite,
        "basis_gain_summary": gain,
    }
    write_json(OUTPUT_DIR / "raw3d_posterior_results.json", raw_summary)
    write_json(OUTPUT_DIR / "effective3d_direct_posterior_results.json", effective_summary)
    write_json(OUTPUT_DIR / "direction_stability_scan.json", direction)
    write_json(OUTPUT_DIR / "summary_ablation_results.json", ablation)
    write_json(OUTPUT_DIR / "finite_source_meff_attribution_results.json", finite)
    write_json(OUTPUT_DIR / "basis_gain_summary.json", gain)
    write_json(OUTPUT_DIR / "direction_and_basis_audit_results.json", payload)
    write_summary_csv(raw_summary, effective_summary, gain, ablation)
    figure_manifest = plot_basis_gain(raw_summary, effective_summary, direction, ablation, finite, gain)
    write_json(OUTPUT_DIR / "figure_manifest.json", figure_manifest)
    print(json.dumps(to_jsonable({"output_dir": OUTPUT_DIR, "reading": gain["manuscript_reading"], "figure": figure_manifest}), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
