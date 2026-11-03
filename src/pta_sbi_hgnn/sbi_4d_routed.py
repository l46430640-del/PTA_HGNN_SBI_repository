from __future__ import annotations

from dataclasses import dataclass
import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from sbi.inference import SNPE
from sbi.utils import BoxUniform, posterior_nn

from .hgnn_train import HGNNTrainConfig, _build_tensor_arrays, _prepare_dataset
from .io import write_output
from .sbi_4d import (
    SBI4DConfig,
    _aggregate_selection_metrics,
    _apply_target_transform,
    _assemble_embedding_matrix,
    _artifact_metadata_from_config,
    _build_bridge_summary,
    _build_frequency_block_conditionals,
    _encode_components_for_checkpoint,
    _evaluate_posterior,
    _fit_standardizer,
    _fit_target_transform,
    _invert_target_transform,
    _select_4d_physical_embedding,
    load_sbi_4d_posterior_artifact,
    save_sbi_4d_posterior_artifact,
)


@dataclass(frozen=True)
class Routed4DConfig:
    baseline_artifact_path: str
    train_dataset_path: str
    external_dataset_path: str
    output_dir: str
    baseline_results_path: str | None = None
    seed: int = 2026
    num_folds: int = 5
    device: str = "cpu"
    oof_num_posterior_samples: int = 128
    external_num_posterior_samples: int = 256
    failure_z_threshold: float = 1.5
    good_z_threshold: float = 0.75
    high_z_threshold: float = 1.0
    router_l2_penalty: float = 1.0
    router_auc_gate: float = 0.70
    router_precision_gate: float = 0.60
    router_head_mixed_recall_gate: float = 0.60
    routing_recall_target: float = 0.75
    routing_safe_fpr_cap: float = 0.25
    oracle_bh_mae_improvement: float = 0.10
    oracle_bh_coverage_improvement: float = 0.02
    oracle_axis_mae_degradation_cap: float = 0.05
    oracle_failure_count_improvement: float = 0.15
    result_filename: str = "routed_sbi_4d_results.json"
    summary_filename: str = "routed_sbi_4d_summary.md"
    specialist_artifact_filename: str = "unsafe_specialist_posterior_artifact.pt"


@dataclass(frozen=True)
class DatasetBlocks:
    dataset_path: str
    sample_ids: tuple[str, ...]
    sample_names: tuple[str, ...]
    targets: np.ndarray
    base_embeddings: np.ndarray
    component_groups: dict[str, list[str]]
    conditional_summary: np.ndarray | None
    systematics_summary: np.ndarray | None
    bridge_summary: np.ndarray | None
    auxiliary_bridge_summary: np.ndarray | None
    angular_physics: np.ndarray
    systematics_observables: np.ndarray
    cadence_summary: np.ndarray


def _load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle) or {}
    if not isinstance(payload, dict):
        raise ValueError("Routed 4D config YAML top level must be a mapping.")
    return payload


def load_routed_4d_config(path: str | Path) -> Routed4DConfig:
    raw = _load_yaml(path)
    output = raw.get("output") or {}
    if not isinstance(output, dict):
        raise ValueError("'output' must be a mapping.")
    return Routed4DConfig(
        baseline_artifact_path=str(raw.get("baseline_artifact_path", "")).strip(),
        train_dataset_path=str(raw.get("train_dataset_path", "")).strip(),
        external_dataset_path=str(raw.get("external_dataset_path", "")).strip(),
        output_dir=str(output.get("directory", "")).strip(),
        baseline_results_path=(
            str(raw.get("baseline_results_path", "")).strip() or None
        ),
        seed=int(raw.get("seed", 2026)),
        num_folds=int(raw.get("num_folds", 5)),
        device=str(raw.get("device", "cpu")).strip() or "cpu",
        oof_num_posterior_samples=int(raw.get("oof_num_posterior_samples", 128)),
        external_num_posterior_samples=int(raw.get("external_num_posterior_samples", 256)),
        failure_z_threshold=float(raw.get("failure_z_threshold", 1.5)),
        good_z_threshold=float(raw.get("good_z_threshold", 0.75)),
        high_z_threshold=float(raw.get("high_z_threshold", 1.0)),
        router_l2_penalty=float(raw.get("router_l2_penalty", 1.0)),
        router_auc_gate=float(raw.get("router_auc_gate", 0.70)),
        router_precision_gate=float(raw.get("router_precision_gate", 0.60)),
        router_head_mixed_recall_gate=float(raw.get("router_head_mixed_recall_gate", 0.60)),
        routing_recall_target=float(raw.get("routing_recall_target", 0.75)),
        routing_safe_fpr_cap=float(raw.get("routing_safe_fpr_cap", 0.25)),
        oracle_bh_mae_improvement=float(raw.get("oracle_bh_mae_improvement", 0.10)),
        oracle_bh_coverage_improvement=float(raw.get("oracle_bh_coverage_improvement", 0.02)),
        oracle_axis_mae_degradation_cap=float(raw.get("oracle_axis_mae_degradation_cap", 0.05)),
        oracle_failure_count_improvement=float(raw.get("oracle_failure_count_improvement", 0.15)),
        result_filename=str(output.get("filename", "routed_sbi_4d_results.json")).strip() or "routed_sbi_4d_results.json",
        summary_filename=str(output.get("summary_filename", "routed_sbi_4d_summary.md")).strip() or "routed_sbi_4d_summary.md",
        specialist_artifact_filename=(
            str(output.get("specialist_artifact_filename", "unsafe_specialist_posterior_artifact.pt")).strip()
            or "unsafe_specialist_posterior_artifact.pt"
        ),
    )


def _deepcopy_component_groups(component_groups: dict[str, list[str]]) -> dict[str, list[str]]:
    return {str(key): list(value) for key, value in component_groups.items()}


def _load_baseline_reference(config: Routed4DConfig) -> tuple[dict[str, Any], dict[str, Any]]:
    artifact = load_sbi_4d_posterior_artifact(config.baseline_artifact_path, device=config.device)
    results_path = (
        Path(config.baseline_results_path)
        if config.baseline_results_path is not None
        else Path(config.baseline_artifact_path).with_name("sbi_4d_results.json")
    )
    with results_path.open("r", encoding="utf-8") as handle:
        results = json.load(handle)
    return artifact, results


def _reference_config_for_dataset(
    artifact: dict[str, Any],
    results: dict[str, Any],
    *,
    dataset_path: str,
    output_dir: str,
    seed: int,
    device: str,
) -> SBI4DConfig:
    metadata = artifact["training_metadata"]["artifact_metadata"]
    training = results.get("training", {})
    posterior_training = results.get("posterior_training", {})
    selected_hyperparameters = artifact["training_metadata"].get(
        "selected_hyperparameters",
        posterior_training.get("selected_hyperparameters", {}),
    )
    return SBI4DConfig(
        dataset_path=dataset_path,
        encoder_checkpoint=str(metadata["encoder_checkpoint"]),
        output_dir=output_dir,
        target_names=tuple(str(item) for item in metadata["target_names"]),
        dataset_adapter_kind=(
            str(metadata["dataset_adapter_kind"]) if metadata["dataset_adapter_kind"] is not None else None
        ),
        global_feature_fields=tuple(str(item) for item in metadata["global_feature_fields"]),
        angular_conditioning_feature_fields=tuple(
            str(item)
            for item in metadata.get(
                "angular_conditioning_feature_fields",
                ["systematics_observable_features", "cadence_summary"],
            )
        ),
        systematics_feature_field=(
            str(metadata["systematics_feature_field"]) if metadata["systematics_feature_field"] is not None else None
        ),
        auxiliary_bridge_feature_field=(
            str(metadata["auxiliary_bridge_feature_field"])
            if metadata.get("auxiliary_bridge_feature_field") is not None
            else None
        ),
        bridge_summary_strategy=str(metadata["bridge_summary_strategy"]),
        embedding_strategy=str(metadata["embedding_strategy"]),
        seed=seed,
        train_fraction=float(training.get("train_fraction", 0.7)),
        test_fraction=float(training.get("test_fraction", 0.2)),
        max_num_epochs=int(selected_hyperparameters.get("max_num_epochs", training.get("max_num_epochs", 6))),
        training_batch_size=int(selected_hyperparameters.get("training_batch_size", training.get("training_batch_size", 512))),
        posterior_hidden_features=int(
            selected_hyperparameters.get("posterior_hidden_features", training.get("posterior_hidden_features", 96))
        ),
        posterior_num_transforms=int(
            selected_hyperparameters.get("posterior_num_transforms", training.get("posterior_num_transforms", 4))
        ),
        target_transform=str(selected_hyperparameters.get("target_transform", training.get("target_transform", "standardize"))),
        posterior_validation_fraction=float(training.get("posterior_validation_fraction", 0.1)),
        posterior_stop_after_epochs=int(training.get("posterior_stop_after_epochs", 20)),
        selection_num_seeds=int(posterior_training.get("selection_num_seeds", 3)),
        selection_seed_stride=int(posterior_training.get("selection_seed_stride", 1000)),
        selection_variance_penalty=float(posterior_training.get("selection_variance_penalty", 0.5)),
        selection_cdf_weight=float(posterior_training.get("selection_cdf_weight", 0.25)),
        selection_zscore_weight=float(posterior_training.get("selection_zscore_weight", 0.01)),
        selection_regime_metric_weight=float(posterior_training.get("selection_regime_metric_weight", 0.0)),
        selection_regime_stratified=bool(posterior_training.get("selection_regime_stratified", False)),
        num_posterior_samples=int(training.get("num_posterior_samples", 128)),
        device=device,
    )


def _build_dataset_blocks(config: SBI4DConfig) -> DatasetBlocks:
    train_config = HGNNTrainConfig(
        dataset_path=config.dataset_path,
        output_dir=config.output_dir,
        seed=config.seed,
        dataset_adapter_kind=config.dataset_adapter_kind,
        global_feature_fields=config.global_feature_fields,
        angular_conditioning_feature_fields=config.angular_conditioning_feature_fields,
        target_names=config.target_names,
        device=config.device,
    )
    dataset, prepared_metadata = _prepare_dataset(train_config)
    _, arrays = _build_tensor_arrays(dataset, train_config)
    device = torch.device(config.device)
    components = _encode_components_for_checkpoint(arrays, config.encoder_checkpoint, device)
    embeddings, component_groups, _ = _select_4d_physical_embedding(components, config.embedding_strategy)
    base_embeddings = embeddings.detach().cpu().numpy()
    n_samples = int(base_embeddings.shape[0])
    conditional_summary = _build_frequency_block_conditionals(
        arrays["directional_mode_features"],
        arrays["anisotropy_features"].reshape(arrays["anisotropy_features"].shape[0], -1),
    )
    systematics_summary = None
    if config.systematics_feature_field:
        systematics_summary = np.asarray(dataset.raw_arrays[config.systematics_feature_field], dtype=float)[:n_samples].reshape(n_samples, -1)
    auxiliary_bridge_summary = None
    if config.auxiliary_bridge_feature_field:
        auxiliary_bridge_summary = np.asarray(dataset.raw_arrays[config.auxiliary_bridge_feature_field], dtype=float)[:n_samples].reshape(n_samples, -1)
    truncated_raw_arrays = {
        key: np.asarray(value)[:n_samples]
        if np.asarray(value).ndim >= 1 and np.asarray(value).shape[0] >= n_samples
        else np.asarray(value)
        for key, value in dataset.raw_arrays.items()
    }
    if "angular_physics_features" not in truncated_raw_arrays:
        raise KeyError("Dataset must provide 'angular_physics_features' for routed specialist features.")
    if "systematics_observable_features" not in truncated_raw_arrays:
        raise KeyError("Dataset must provide 'systematics_observable_features' for routed specialist features.")
    if "cadence_summary" not in truncated_raw_arrays:
        raise KeyError("Dataset must provide 'cadence_summary' for routed specialist features.")
    bridge_summary = _build_bridge_summary(truncated_raw_arrays, config.bridge_summary_strategy)
    return DatasetBlocks(
        dataset_path=str(prepared_metadata["dataset_path"]),
        sample_ids=tuple(str(item) for item in dataset.sample_ids[:n_samples]),
        sample_names=tuple(str(item) for item in dataset.sample_names[:n_samples]),
        targets=np.asarray(arrays["targets"][:n_samples], dtype=float),
        base_embeddings=base_embeddings,
        component_groups=_deepcopy_component_groups(component_groups),
        conditional_summary=np.asarray(conditional_summary[:n_samples], dtype=float) if conditional_summary is not None else None,
        systematics_summary=np.asarray(systematics_summary, dtype=float) if systematics_summary is not None else None,
        bridge_summary=np.asarray(bridge_summary[:n_samples], dtype=float) if bridge_summary is not None else None,
        auxiliary_bridge_summary=np.asarray(auxiliary_bridge_summary, dtype=float) if auxiliary_bridge_summary is not None else None,
        angular_physics=np.asarray(truncated_raw_arrays["angular_physics_features"], dtype=float)[:n_samples].reshape(n_samples, -1),
        systematics_observables=np.asarray(truncated_raw_arrays["systematics_observable_features"], dtype=float)[:n_samples].reshape(n_samples, -1),
        cadence_summary=np.asarray(truncated_raw_arrays["cadence_summary"], dtype=float)[:n_samples].reshape(n_samples, -1),
    )


def _candidate_from_reference(config: SBI4DConfig) -> dict[str, Any]:
    return {
        "max_num_epochs": int(config.max_num_epochs),
        "training_batch_size": int(config.training_batch_size),
        "posterior_hidden_features": int(config.posterior_hidden_features),
        "posterior_num_transforms": int(config.posterior_num_transforms),
        "target_transform": str(config.target_transform),
    }


def _outer_kfold_indices(n_samples: int, *, num_folds: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    if num_folds < 2:
        raise ValueError("num_folds must be at least 2.")
    order = np.random.default_rng(seed).permutation(np.arange(n_samples, dtype=int))
    fold_parts = [np.asarray(part, dtype=int) for part in np.array_split(order, num_folds)]
    folds: list[tuple[np.ndarray, np.ndarray]] = []
    for fold_index in range(num_folds):
        test_idx = np.sort(fold_parts[fold_index])
        train_idx = np.sort(np.concatenate([part for index, part in enumerate(fold_parts) if index != fold_index]))
        folds.append((train_idx, test_idx))
    return folds


def _nested_train_calibration_split(
    candidate_indices: np.ndarray,
    *,
    calibration_fraction: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    if candidate_indices.size < 4:
        raise ValueError("Need at least four candidate indices for a nested train/calibration split.")
    order = np.random.default_rng(seed).permutation(np.asarray(candidate_indices, dtype=int))
    n_calibration = max(1, int(np.floor(float(calibration_fraction) * float(order.size))))
    n_calibration = min(n_calibration, order.size - 2)
    calibration_idx = np.sort(order[:n_calibration])
    train_idx = np.sort(order[n_calibration:])
    return train_idx, calibration_idx


def _evaluate_posterior_detailed(
    posterior: Any,
    embeddings: np.ndarray,
    targets: np.ndarray,
    indices: np.ndarray,
    *,
    target_transform: dict[str, np.ndarray | str],
    num_posterior_samples: int,
    device: torch.device,
) -> dict[str, Any]:
    truth_values: list[np.ndarray] = []
    mean_values: list[np.ndarray] = []
    std_values: list[np.ndarray] = []
    cdf_values: list[np.ndarray] = []
    coverage_hits: dict[str, list[np.ndarray]] = {level: [] for level in ("0.5", "0.8", "0.9")}

    for index in np.asarray(indices, dtype=int).tolist():
        x_o = torch.as_tensor(embeddings[index], dtype=torch.float32, device=device)
        samples = posterior.sample((num_posterior_samples,), x=x_o)
        sample_array = _invert_target_transform(samples.detach().cpu().numpy(), target_transform)
        truth = np.asarray(targets[index], dtype=float)
        mean_values.append(np.mean(sample_array, axis=0))
        std_values.append(np.std(sample_array, axis=0))
        truth_values.append(truth)
        cdf_values.append(np.mean(sample_array <= truth[None, :], axis=0))
        for label, level in (("0.5", 0.5), ("0.8", 0.8), ("0.9", 0.9)):
            alpha = 0.5 * (1.0 - level)
            lower = np.quantile(sample_array, alpha, axis=0)
            upper = np.quantile(sample_array, 1.0 - alpha, axis=0)
            coverage_hits[label].append(((truth >= lower) & (truth <= upper)).astype(float))

    truth_array = np.asarray(truth_values, dtype=float)
    mean_array = np.asarray(mean_values, dtype=float)
    std_array = np.asarray(std_values, dtype=float)
    cdf_array = np.asarray(cdf_values, dtype=float)
    hit_arrays = {label: np.asarray(values, dtype=float) for label, values in coverage_hits.items()}
    residual = mean_array - truth_array
    return {
        "sample_indices": np.asarray(indices, dtype=int),
        "truth": truth_array,
        "posterior_mean": mean_array,
        "posterior_std": std_array,
        "posterior_cdf_at_truth": cdf_array,
        "coverage_hits": hit_arrays,
        "results": {
            "posterior_mean_mae": np.mean(np.abs(residual), axis=0),
            "posterior_mean_rmse": np.sqrt(np.mean(np.square(residual), axis=0)),
            "posterior_mean_bias": np.mean(residual, axis=0),
            "posterior_std_mean": np.mean(std_array, axis=0),
            "empirical_coverage": {
                label: np.mean(values, axis=0) if values.size > 0 else np.zeros(truth_array.shape[1], dtype=float)
                for label, values in hit_arrays.items()
            },
            "posterior_cdf_mean": np.mean(cdf_array, axis=0),
            "posterior_cdf_std": np.std(cdf_array, axis=0),
        },
    }


def _merge_detailed_evaluations(
    primary: dict[str, Any],
    fallback: dict[str, Any],
    use_primary_mask: np.ndarray,
) -> dict[str, Any]:
    mask = np.asarray(use_primary_mask, dtype=bool)
    if primary["truth"].shape != fallback["truth"].shape:
        raise ValueError("Primary and fallback evaluations must have the same shape.")
    truth = np.asarray(primary["truth"], dtype=float)
    if not np.allclose(truth, np.asarray(fallback["truth"], dtype=float)):
        raise ValueError("Primary and fallback evaluations must correspond to the same truth table.")
    merged_hits: dict[str, np.ndarray] = {}
    for label in ("0.5", "0.8", "0.9"):
        primary_hits = np.asarray(primary["coverage_hits"][label], dtype=float)
        fallback_hits = np.asarray(fallback["coverage_hits"][label], dtype=float)
        merged_hits[label] = np.where(mask[:, None], primary_hits, fallback_hits)
    merged = {
        "sample_indices": np.asarray(primary["sample_indices"], dtype=int),
        "truth": truth,
        "posterior_mean": np.where(mask[:, None], np.asarray(primary["posterior_mean"], dtype=float), np.asarray(fallback["posterior_mean"], dtype=float)),
        "posterior_std": np.where(mask[:, None], np.asarray(primary["posterior_std"], dtype=float), np.asarray(fallback["posterior_std"], dtype=float)),
        "posterior_cdf_at_truth": np.where(mask[:, None], np.asarray(primary["posterior_cdf_at_truth"], dtype=float), np.asarray(fallback["posterior_cdf_at_truth"], dtype=float)),
        "coverage_hits": merged_hits,
    }
    residual = merged["posterior_mean"] - truth
    merged["results"] = {
        "posterior_mean_mae": np.mean(np.abs(residual), axis=0),
        "posterior_mean_rmse": np.sqrt(np.mean(np.square(residual), axis=0)),
        "posterior_mean_bias": np.mean(residual, axis=0),
        "posterior_std_mean": np.mean(merged["posterior_std"], axis=0),
        "empirical_coverage": {
            label: np.mean(values, axis=0) if values.size > 0 else np.zeros(truth.shape[1], dtype=float)
            for label, values in merged_hits.items()
        },
        "posterior_cdf_mean": np.mean(merged["posterior_cdf_at_truth"], axis=0),
        "posterior_cdf_std": np.std(merged["posterior_cdf_at_truth"], axis=0),
    }
    return merged


def _abs_z_from_evaluation(evaluation: dict[str, Any]) -> np.ndarray:
    truth = np.asarray(evaluation["truth"], dtype=float)
    mean = np.asarray(evaluation["posterior_mean"], dtype=float)
    std = np.asarray(evaluation["posterior_std"], dtype=float)
    return np.abs((mean - truth) / np.clip(std, 1.0e-12, None))


def classify_failure_typology(
    abs_z: np.ndarray,
    *,
    failure_threshold: float = 1.5,
    good_threshold: float = 0.75,
) -> dict[str, np.ndarray]:
    values = np.asarray(abs_z, dtype=float)
    if values.ndim != 2 or values.shape[1] != 4:
        raise ValueError("Expected abs_z with shape [sample, 4].")
    head_mass_high = (values[:, 0] >= failure_threshold) | (values[:, 1] >= failure_threshold)
    beta_high = values[:, 2] >= failure_threshold
    bh_high = values[:, 3] >= failure_threshold
    good_sample = np.max(values, axis=1) < good_threshold
    head_mass_failure = head_mass_high & (~bh_high)
    b_BH_failure = bh_high & (~head_mass_high)
    mixed_failure = head_mass_high & bh_high
    beta_only_failure = beta_high & (~head_mass_high) & (~bh_high)
    other_or_intermediate = ~(good_sample | head_mass_failure | b_BH_failure | mixed_failure | beta_only_failure)
    unsafe = head_mass_failure | b_BH_failure | mixed_failure
    return {
        "good_sample": np.asarray(good_sample, dtype=bool),
        "head_mass_failure": np.asarray(head_mass_failure, dtype=bool),
        "b_BH_failure": np.asarray(b_BH_failure, dtype=bool),
        "mixed_failure": np.asarray(mixed_failure, dtype=bool),
        "beta_only_failure": np.asarray(beta_only_failure, dtype=bool),
        "other_or_intermediate": np.asarray(other_or_intermediate, dtype=bool),
        "unsafe": np.asarray(unsafe, dtype=bool),
    }


def summarize_typology(labels: dict[str, np.ndarray]) -> dict[str, int]:
    return {
        key: int(np.sum(np.asarray(value, dtype=bool)))
        for key, value in labels.items()
        if key != "unsafe"
    }


def summarize_high_z_counts(abs_z: np.ndarray, *, threshold: float = 1.0) -> dict[str, int]:
    values = np.asarray(abs_z, dtype=float)
    head_mass_high = (values[:, 0] >= threshold) | (values[:, 1] >= threshold)
    bh_high = values[:, 3] >= threshold
    any_high = np.max(values, axis=1) >= threshold
    return {
        "mixed_high_z_count": int(np.sum(head_mass_high & bh_high)),
        "head_mass_high_z_count": int(np.sum(head_mass_high & (~bh_high))),
        "any_high_z_count": int(np.sum(any_high)),
    }


def _binary_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(labels, dtype=bool)
    s = np.asarray(scores, dtype=float)
    pos = s[y]
    neg = s[~y]
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    comparisons = (pos[:, None] > neg[None, :]).astype(float)
    ties = (pos[:, None] == neg[None, :]).astype(float)
    return float(np.mean(comparisons) + 0.5 * np.mean(ties))


def _classification_metrics(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, float]:
    y = np.asarray(labels, dtype=bool)
    pred = np.asarray(scores, dtype=float) >= float(threshold)
    tp = int(np.sum(pred & y))
    fp = int(np.sum(pred & (~y)))
    fn = int(np.sum((~pred) & y))
    tn = int(np.sum((~pred) & (~y)))
    precision = float(tp / max(1, tp + fp))
    recall = float(tp / max(1, tp + fn))
    false_positive_rate = float(fp / max(1, fp + tn))
    return {
        "threshold": float(threshold),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "safe_false_positive_rate": false_positive_rate,
    }


def _threshold_grid(scores: np.ndarray) -> np.ndarray:
    unique_scores = np.unique(np.asarray(scores, dtype=float))
    if unique_scores.size == 0:
        return np.asarray([0.0], dtype=float)
    return np.sort(unique_scores)


def _select_router_gate_threshold(
    scores: np.ndarray,
    unsafe_labels: np.ndarray,
    head_mixed_mask: np.ndarray,
    *,
    min_precision: float,
) -> dict[str, Any] | None:
    best_result: dict[str, Any] | None = None
    head_mixed = np.asarray(head_mixed_mask, dtype=bool)
    for threshold in _threshold_grid(scores):
        metrics = _classification_metrics(unsafe_labels, scores, float(threshold))
        if metrics["precision"] < float(min_precision):
            continue
        pred = np.asarray(scores, dtype=float) >= float(threshold)
        head_mixed_recall = float(np.sum(pred & head_mixed) / max(1, int(np.sum(head_mixed))))
        candidate = {**metrics, "head_mixed_recall": head_mixed_recall}
        if best_result is None or candidate["head_mixed_recall"] > best_result["head_mixed_recall"]:
            best_result = candidate
    return best_result


def select_routing_threshold(
    scores: np.ndarray,
    unsafe_labels: np.ndarray,
    *,
    recall_target: float,
    safe_fpr_cap: float,
) -> dict[str, Any] | None:
    for threshold in _threshold_grid(scores):
        metrics = _classification_metrics(unsafe_labels, scores, float(threshold))
        if metrics["recall"] >= float(recall_target) and metrics["safe_false_positive_rate"] <= float(safe_fpr_cap):
            return metrics
    return None


def _prepare_router_features(
    blocks: DatasetBlocks,
) -> tuple[np.ndarray, list[str]]:
    base_embeddings = np.asarray(blocks.base_embeddings, dtype=float)
    conditional_summary = (
        np.asarray(blocks.conditional_summary, dtype=float)
        if blocks.conditional_summary is not None
        else np.zeros((base_embeddings.shape[0], 0), dtype=float)
    )
    angular_physics = np.asarray(blocks.angular_physics, dtype=float)
    systematics = np.asarray(blocks.systematics_observables, dtype=float)
    cadence = np.asarray(blocks.cadence_summary, dtype=float)
    context = np.concatenate([systematics, cadence], axis=1)
    interactions = (angular_physics[:, :, None] * context[:, None, :]).reshape(base_embeddings.shape[0], -1)
    features = np.concatenate(
        [
            base_embeddings,
            conditional_summary,
            angular_physics,
            systematics,
            cadence,
            interactions,
        ],
        axis=1,
    )
    features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
    labels = [f"embedding_{index}" for index in range(base_embeddings.shape[1])]
    labels.extend(f"conditional_{index}" for index in range(conditional_summary.shape[1]))
    labels.extend(f"angular_physics_{index}" for index in range(angular_physics.shape[1]))
    labels.extend(f"systematics_{index}" for index in range(systematics.shape[1]))
    labels.extend(f"cadence_{index}" for index in range(cadence.shape[1]))
    labels.extend(f"angular_x_context_{index}" for index in range(interactions.shape[1]))
    return features, labels


def _fit_ridge_router(
    x_train: np.ndarray,
    y_train: np.ndarray,
    *,
    l2_penalty: float,
) -> dict[str, np.ndarray | float]:
    mean = np.mean(x_train, axis=0)
    scale = np.std(x_train, axis=0)
    scale = np.where(scale > 0.0, scale, 1.0)
    x_std = (x_train - mean) / scale
    design = np.concatenate([np.ones((x_std.shape[0], 1), dtype=float), x_std], axis=1)
    gram = design.T @ design
    penalty = float(l2_penalty) * np.eye(gram.shape[0], dtype=float)
    penalty[0, 0] = 0.0
    rhs = design.T @ np.asarray(y_train, dtype=float)
    coef = np.linalg.solve(gram + penalty, rhs)
    return {
        "mean": np.asarray(mean, dtype=float),
        "scale": np.asarray(scale, dtype=float),
        "coef": np.asarray(coef, dtype=float),
        "l2_penalty": float(l2_penalty),
    }


def _predict_ridge_router(model: dict[str, np.ndarray | float], x: np.ndarray) -> np.ndarray:
    mean = np.asarray(model["mean"], dtype=float)
    scale = np.asarray(model["scale"], dtype=float)
    coef = np.asarray(model["coef"], dtype=float)
    x_std = (np.asarray(x, dtype=float) - mean) / scale
    design = np.concatenate([np.ones((x_std.shape[0], 1), dtype=float), x_std], axis=1)
    return np.asarray(design @ coef, dtype=float)


def _top_feature_weights(labels: list[str], weights: np.ndarray, *, top_k: int = 12) -> list[dict[str, float | str]]:
    abs_weights = np.abs(np.asarray(weights, dtype=float))
    if abs_weights.size == 0:
        return []
    order = np.argsort(-abs_weights)[: min(top_k, abs_weights.size)]
    return [
        {
            "feature": str(labels[index]),
            "weight": float(weights[index]),
            "abs_weight": float(abs_weights[index]),
        }
        for index in order.tolist()
    ]


def _train_selected_candidate(
    blocks: DatasetBlocks,
    config: SBI4DConfig,
    train_idx: np.ndarray,
    calibration_idx: np.ndarray,
    *,
    num_posterior_samples: int,
    device: torch.device,
) -> dict[str, Any]:
    candidate = _candidate_from_reference(config)
    embedding_standardizer = _fit_standardizer(blocks.base_embeddings, train_idx)
    conditional_standardizer = (
        _fit_standardizer(blocks.conditional_summary, train_idx)
        if blocks.conditional_summary is not None and blocks.conditional_summary.shape[1] > 0
        else None
    )
    systematics_standardizer = (
        _fit_standardizer(blocks.systematics_summary, train_idx)
        if blocks.systematics_summary is not None and blocks.systematics_summary.shape[1] > 0
        else None
    )
    bridge_standardizer = (
        _fit_standardizer(blocks.bridge_summary, train_idx)
        if blocks.bridge_summary is not None and blocks.bridge_summary.shape[1] > 0
        else None
    )
    auxiliary_bridge_standardizer = (
        _fit_standardizer(blocks.auxiliary_bridge_summary, train_idx)
        if blocks.auxiliary_bridge_summary is not None and blocks.auxiliary_bridge_summary.shape[1] > 0
        else None
    )
    embeddings = _assemble_embedding_matrix(
        blocks.base_embeddings,
        component_groups=_deepcopy_component_groups(blocks.component_groups),
        embedding_standardizer=embedding_standardizer,
        bridge_summary_strategy=config.bridge_summary_strategy,
        conditional_summary=blocks.conditional_summary,
        conditional_standardizer=conditional_standardizer,
        systematics_summary=blocks.systematics_summary,
        systematics_standardizer=systematics_standardizer,
        bridge_summary=blocks.bridge_summary,
        bridge_standardizer=bridge_standardizer,
        auxiliary_bridge_summary=blocks.auxiliary_bridge_summary,
        auxiliary_bridge_standardizer=auxiliary_bridge_standardizer,
    )
    target_transform = _fit_target_transform(blocks.targets[train_idx], candidate["target_transform"])
    transformed_targets = _apply_target_transform(blocks.targets, target_transform)
    theta_train = torch.as_tensor(transformed_targets[train_idx], dtype=torch.float32, device=device)
    x_train = torch.as_tensor(embeddings[train_idx], dtype=torch.float32, device=device)
    theta_min = torch.min(theta_train, dim=0).values
    theta_max = torch.max(theta_train, dim=0).values
    padding = 0.05 * torch.clamp(theta_max - theta_min, min=1.0e-6)
    prior = BoxUniform(low=theta_min - padding, high=theta_max + padding)

    seed_runs: list[dict[str, Any]] = []
    for seed_offset in range(max(1, int(config.selection_num_seeds))):
        seed_value = int(config.seed + seed_offset * config.selection_seed_stride)
        torch.manual_seed(seed_value)
        np.random.seed(seed_value)
        density_estimator_build_fn = posterior_nn(
            model="maf",
            hidden_features=int(candidate["posterior_hidden_features"]),
            num_transforms=int(candidate["posterior_num_transforms"]),
        )
        inference = SNPE(prior=prior, density_estimator=density_estimator_build_fn, device=config.device)
        density_estimator = inference.append_simulations(theta_train, x_train).train(
            max_num_epochs=int(candidate["max_num_epochs"]),
            training_batch_size=int(candidate["training_batch_size"]),
            validation_fraction=config.posterior_validation_fraction,
            stop_after_epochs=config.posterior_stop_after_epochs,
            show_train_summary=False,
        )
        posterior = inference.build_posterior(density_estimator)
        calibration_eval = _evaluate_posterior(
            posterior,
            embeddings,
            blocks.targets,
            np.asarray(calibration_idx, dtype=int),
            target_transform=target_transform,
            num_posterior_samples=num_posterior_samples,
            device=device,
            target_names=config.target_names,
        )
        seed_runs.append(
            {
                "seed": seed_value,
                "posterior": posterior,
                "posterior_training": dict(getattr(inference, "summary", {})),
                "calibration_eval": calibration_eval,
                "regime_evaluations": {},
            }
        )

    selection_metrics = _aggregate_selection_metrics(
        seed_runs,
        variance_penalty=config.selection_variance_penalty,
        cdf_weight=config.selection_cdf_weight,
        zscore_weight=config.selection_zscore_weight,
        regime_metric_weight=config.selection_regime_metric_weight,
    )
    target_selection_score = float(selection_metrics["selection_score_mean"])
    selected_seed_run = min(
        seed_runs,
        key=lambda item: abs(
            _aggregate_selection_metrics(
                [item],
                variance_penalty=0.0,
                cdf_weight=config.selection_cdf_weight,
                zscore_weight=config.selection_zscore_weight,
                regime_metric_weight=config.selection_regime_metric_weight,
            )["selection_score_mean"]
            - target_selection_score
        ),
    )
    return {
        "posterior": selected_seed_run["posterior"],
        "target_transform": target_transform,
        "embeddings": embeddings,
        "selection_metrics": selection_metrics,
        "selected_seed": int(selected_seed_run["seed"]),
        "selected_training_summary": selected_seed_run["posterior_training"],
        "preprocessing": {
            "embedding_standardizer": embedding_standardizer,
            "conditional_standardizer": conditional_standardizer,
            "systematics_standardizer": systematics_standardizer,
            "bridge_standardizer": bridge_standardizer,
            "auxiliary_bridge_standardizer": auxiliary_bridge_standardizer,
        },
    }


def _build_artifact_from_fit(fit: dict[str, Any], config: SBI4DConfig) -> dict[str, Any]:
    return {
        "posterior": fit["posterior"],
        "preprocessing": fit["preprocessing"],
        "target_transform": fit["target_transform"],
        "training_metadata": {
            "artifact_metadata": _artifact_metadata_from_config(config),
            "selected_candidate_index": 0,
            "selected_hyperparameters": _candidate_from_reference(config),
        },
    }


def _evaluate_loaded_artifact_on_blocks(
    artifact: dict[str, Any],
    blocks: DatasetBlocks,
    config: SBI4DConfig,
    *,
    num_posterior_samples: int,
    device: torch.device,
) -> dict[str, Any]:
    embeddings = _assemble_embedding_matrix(
        blocks.base_embeddings,
        component_groups=_deepcopy_component_groups(blocks.component_groups),
        embedding_standardizer=artifact["preprocessing"]["embedding_standardizer"],
        bridge_summary_strategy=config.bridge_summary_strategy,
        conditional_summary=blocks.conditional_summary,
        conditional_standardizer=artifact["preprocessing"].get("conditional_standardizer"),
        systematics_summary=blocks.systematics_summary,
        systematics_standardizer=artifact["preprocessing"].get("systematics_standardizer"),
        bridge_summary=blocks.bridge_summary,
        bridge_standardizer=artifact["preprocessing"].get("bridge_standardizer"),
        auxiliary_bridge_summary=blocks.auxiliary_bridge_summary,
        auxiliary_bridge_standardizer=artifact["preprocessing"].get("auxiliary_bridge_standardizer"),
    )
    indices = np.arange(blocks.targets.shape[0], dtype=int)
    return _evaluate_posterior_detailed(
        artifact["posterior"],
        embeddings,
        blocks.targets,
        indices,
        target_transform=artifact["target_transform"],
        num_posterior_samples=num_posterior_samples,
        device=device,
    )


def _metric_map(evaluation: dict[str, Any], target_names: tuple[str, str, str, str]) -> dict[str, dict[str, float]]:
    results = evaluation["results"]
    mae = np.asarray(results["posterior_mean_mae"], dtype=float)
    rmse = np.asarray(results["posterior_mean_rmse"], dtype=float)
    bias = np.asarray(results["posterior_mean_bias"], dtype=float)
    std = np.asarray(results["posterior_std_mean"], dtype=float)
    coverage_90 = np.asarray(results["empirical_coverage"]["0.9"], dtype=float)
    cdf_mean = np.asarray(results["posterior_cdf_mean"], dtype=float)
    return {
        str(name): {
            "mae": float(mae[index]),
            "rmse": float(rmse[index]),
            "bias": float(bias[index]),
            "posterior_std_mean": float(std[index]),
            "coverage_90": float(coverage_90[index]),
            "posterior_cdf_mean": float(cdf_mean[index]),
        }
        for index, name in enumerate(target_names)
    }


def _oracle_gate(
    baseline_eval: dict[str, Any],
    oracle_eval: dict[str, Any],
    *,
    target_names: tuple[str, str, str, str],
    high_z_threshold: float,
    bh_mae_improvement: float,
    bh_coverage_improvement: float,
    axis_mae_degradation_cap: float,
    failure_count_improvement: float,
) -> dict[str, Any]:
    baseline_metrics = _metric_map(baseline_eval, target_names)
    oracle_metrics = _metric_map(oracle_eval, target_names)
    baseline_high_z = summarize_high_z_counts(_abs_z_from_evaluation(baseline_eval), threshold=high_z_threshold)
    oracle_high_z = summarize_high_z_counts(_abs_z_from_evaluation(oracle_eval), threshold=high_z_threshold)

    b_baseline = baseline_metrics["b_BH"]
    b_oracle = oracle_metrics["b_BH"]
    mae_improvement_fraction = (
        float((b_baseline["mae"] - b_oracle["mae"]) / b_baseline["mae"])
        if b_baseline["mae"] > 0.0
        else 0.0
    )
    coverage_gain = float(b_oracle["coverage_90"] - b_baseline["coverage_90"])
    other_axis_pass = True
    other_axis_delta: dict[str, dict[str, float]] = {}
    for axis_name in ("phi_star", "M_BH_max", "beta"):
        baseline_axis = baseline_metrics[axis_name]
        oracle_axis = oracle_metrics[axis_name]
        mae_ratio = (
            float((oracle_axis["mae"] - baseline_axis["mae"]) / baseline_axis["mae"])
            if baseline_axis["mae"] > 0.0
            else 0.0
        )
        other_axis_delta[axis_name] = {
            "baseline_mae": float(baseline_axis["mae"]),
            "oracle_mae": float(oracle_axis["mae"]),
            "mae_ratio": mae_ratio,
        }
        if mae_ratio > float(axis_mae_degradation_cap):
            other_axis_pass = False

    head_mass_drop = (
        float((baseline_high_z["head_mass_high_z_count"] - oracle_high_z["head_mass_high_z_count"]) / baseline_high_z["head_mass_high_z_count"])
        if baseline_high_z["head_mass_high_z_count"] > 0
        else 0.0
    )
    mixed_drop = (
        float((baseline_high_z["mixed_high_z_count"] - oracle_high_z["mixed_high_z_count"]) / baseline_high_z["mixed_high_z_count"])
        if baseline_high_z["mixed_high_z_count"] > 0
        else 0.0
    )
    gate_pass = bool(
        (mae_improvement_fraction >= float(bh_mae_improvement) or coverage_gain >= float(bh_coverage_improvement))
        and other_axis_pass
        and head_mass_drop >= float(failure_count_improvement)
        and mixed_drop >= float(failure_count_improvement)
    )
    return {
        "pass": gate_pass,
        "b_BH_mae_improvement_fraction": mae_improvement_fraction,
        "b_BH_coverage_90_gain": coverage_gain,
        "other_axis_delta": other_axis_delta,
        "baseline_high_z_counts": baseline_high_z,
        "oracle_high_z_counts": oracle_high_z,
        "head_mass_high_z_drop_fraction": head_mass_drop,
        "mixed_high_z_drop_fraction": mixed_drop,
    }


def _router_and_specialist_pipeline(config: Routed4DConfig) -> dict[str, Any]:
    artifact, baseline_results = _load_baseline_reference(config)
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    baseline_train_config = _reference_config_for_dataset(
        artifact,
        baseline_results,
        dataset_path=config.train_dataset_path,
        output_dir=str(output_dir / "train_prepared"),
        seed=config.seed,
        device=config.device,
    )
    baseline_external_config = _reference_config_for_dataset(
        artifact,
        baseline_results,
        dataset_path=config.external_dataset_path,
        output_dir=str(output_dir / "external_prepared"),
        seed=config.seed,
        device=config.device,
    )
    train_blocks = _build_dataset_blocks(baseline_train_config)
    external_blocks = _build_dataset_blocks(baseline_external_config)
    device = torch.device(config.device)
    target_names = baseline_train_config.target_names

    outer_folds = _outer_kfold_indices(train_blocks.targets.shape[0], num_folds=config.num_folds, seed=config.seed)
    baseline_val_fraction = max(0.0, 1.0 - baseline_train_config.train_fraction - baseline_train_config.test_fraction)
    inner_calibration_fraction = float(
        baseline_val_fraction / max(1.0e-12, baseline_train_config.train_fraction + baseline_val_fraction)
    )

    oof_truth = np.zeros_like(train_blocks.targets, dtype=float)
    oof_mean = np.zeros_like(train_blocks.targets, dtype=float)
    oof_std = np.zeros_like(train_blocks.targets, dtype=float)
    oof_cdf = np.zeros_like(train_blocks.targets, dtype=float)
    oof_hits = {label: np.zeros_like(train_blocks.targets, dtype=float) for label in ("0.5", "0.8", "0.9")}
    baseline_fold_summaries: list[dict[str, Any]] = []

    for fold_index, (fold_train_idx, fold_test_idx) in enumerate(outer_folds):
        fit_train_idx, calibration_idx = _nested_train_calibration_split(
            fold_train_idx,
            calibration_fraction=inner_calibration_fraction,
            seed=config.seed + fold_index,
        )
        fit = _train_selected_candidate(
            train_blocks,
            baseline_train_config,
            fit_train_idx,
            calibration_idx,
            num_posterior_samples=config.oof_num_posterior_samples,
            device=device,
        )
        fold_eval = _evaluate_posterior_detailed(
            fit["posterior"],
            fit["embeddings"],
            train_blocks.targets,
            fold_test_idx,
            target_transform=fit["target_transform"],
            num_posterior_samples=config.oof_num_posterior_samples,
            device=device,
        )
        oof_truth[fold_test_idx] = np.asarray(fold_eval["truth"], dtype=float)
        oof_mean[fold_test_idx] = np.asarray(fold_eval["posterior_mean"], dtype=float)
        oof_std[fold_test_idx] = np.asarray(fold_eval["posterior_std"], dtype=float)
        oof_cdf[fold_test_idx] = np.asarray(fold_eval["posterior_cdf_at_truth"], dtype=float)
        for label in ("0.5", "0.8", "0.9"):
            oof_hits[label][fold_test_idx] = np.asarray(fold_eval["coverage_hits"][label], dtype=float)
        baseline_fold_summaries.append(
            {
                "fold_index": int(fold_index),
                "n_train_fit": int(fit_train_idx.size),
                "n_calibration": int(calibration_idx.size),
                "n_holdout": int(fold_test_idx.size),
                "selected_seed": int(fit["selected_seed"]),
                "selection_score": float(fit["selection_metrics"]["selection_score"]),
                "holdout_mae": np.mean(np.abs(fold_eval["posterior_mean"] - fold_eval["truth"]), axis=0),
            }
        )

    oof_baseline_eval = {
        "sample_indices": np.arange(train_blocks.targets.shape[0], dtype=int),
        "truth": oof_truth,
        "posterior_mean": oof_mean,
        "posterior_std": oof_std,
        "posterior_cdf_at_truth": oof_cdf,
        "coverage_hits": oof_hits,
    }
    oof_baseline_eval = _merge_detailed_evaluations(oof_baseline_eval, oof_baseline_eval, np.ones(train_blocks.targets.shape[0], dtype=bool))
    oof_abs_z = _abs_z_from_evaluation(oof_baseline_eval)
    failure_labels = classify_failure_typology(
        oof_abs_z,
        failure_threshold=config.failure_z_threshold,
        good_threshold=config.good_z_threshold,
    )

    router_features, router_feature_labels = _prepare_router_features(train_blocks)
    unsafe_labels = np.asarray(failure_labels["unsafe"], dtype=bool)
    head_mixed_mask = np.asarray(failure_labels["head_mass_failure"] | failure_labels["mixed_failure"], dtype=bool)
    router_scores_oof = np.zeros(train_blocks.targets.shape[0], dtype=float)
    router_fold_summaries: list[dict[str, Any]] = []
    for fold_index, (fold_train_idx, fold_test_idx) in enumerate(outer_folds):
        router_model = _fit_ridge_router(
            router_features[fold_train_idx],
            unsafe_labels[fold_train_idx].astype(float),
            l2_penalty=config.router_l2_penalty,
        )
        fold_scores = _predict_ridge_router(router_model, router_features[fold_test_idx])
        router_scores_oof[fold_test_idx] = fold_scores
        router_fold_summaries.append(
            {
                "fold_index": int(fold_index),
                "n_train": int(fold_train_idx.size),
                "n_holdout": int(fold_test_idx.size),
                "holdout_auc": _binary_auc(unsafe_labels[fold_test_idx], fold_scores),
            }
        )
    router_auc = _binary_auc(unsafe_labels, router_scores_oof)
    router_gate_threshold = _select_router_gate_threshold(
        router_scores_oof,
        unsafe_labels,
        head_mixed_mask,
        min_precision=config.router_precision_gate,
    )
    router_gate_pass = bool(
        np.isfinite(router_auc)
        and router_auc >= float(config.router_auc_gate)
        and router_gate_threshold is not None
        and router_gate_threshold["head_mixed_recall"] >= float(config.router_head_mixed_recall_gate)
    )
    oof_asset_path = output_dir / "oof_failure_asset.npz"
    np.savez(
        oof_asset_path,
        sample_ids=np.asarray(train_blocks.sample_ids, dtype=str),
        sample_names=np.asarray(train_blocks.sample_names, dtype=str),
        truth=np.asarray(oof_baseline_eval["truth"], dtype=float),
        posterior_mean=np.asarray(oof_baseline_eval["posterior_mean"], dtype=float),
        posterior_std=np.asarray(oof_baseline_eval["posterior_std"], dtype=float),
        posterior_cdf_at_truth=np.asarray(oof_baseline_eval["posterior_cdf_at_truth"], dtype=float),
        abs_z=np.asarray(oof_abs_z, dtype=float),
        bridge_summary=(
            np.asarray(train_blocks.bridge_summary, dtype=float)
            if train_blocks.bridge_summary is not None
            else np.zeros((train_blocks.targets.shape[0], 0), dtype=float)
        ),
        cadence_summary=np.asarray(train_blocks.cadence_summary, dtype=float),
        systematics_observables=np.asarray(train_blocks.systematics_observables, dtype=float),
        angular_physics=np.asarray(train_blocks.angular_physics, dtype=float),
        router_scores_oof=np.asarray(router_scores_oof, dtype=float),
        unsafe_labels=unsafe_labels.astype(np.int8),
        good_sample=np.asarray(failure_labels["good_sample"], dtype=np.int8),
        head_mass_failure=np.asarray(failure_labels["head_mass_failure"], dtype=np.int8),
        b_BH_failure=np.asarray(failure_labels["b_BH_failure"], dtype=np.int8),
        mixed_failure=np.asarray(failure_labels["mixed_failure"], dtype=np.int8),
        beta_only_failure=np.asarray(failure_labels["beta_only_failure"], dtype=np.int8),
        other_or_intermediate=np.asarray(failure_labels["other_or_intermediate"], dtype=np.int8),
    )

    result: dict[str, Any] = {
        "baseline_reference": {
            "baseline_artifact_path": str(Path(config.baseline_artifact_path)),
            "baseline_results_path": str(Path(config.baseline_results_path) if config.baseline_results_path else Path(config.baseline_artifact_path).with_name("sbi_4d_results.json")),
            "baseline_encoder_checkpoint": baseline_train_config.encoder_checkpoint,
            "baseline_train_dataset_path": train_blocks.dataset_path,
            "baseline_external_dataset_path": external_blocks.dataset_path,
            "baseline_output_dir_untouched": str(Path(config.baseline_artifact_path).parent),
            "train_target_names": list(target_names),
        },
        "oof_baseline": {
            "fold_summaries": baseline_fold_summaries,
            "metrics": _metric_map(oof_baseline_eval, target_names),
            "failure_typology_counts": summarize_typology(failure_labels),
            "high_z_counts": summarize_high_z_counts(oof_abs_z, threshold=config.high_z_threshold),
        },
        "router": {
            "feature_count": int(router_features.shape[1]),
            "l2_penalty": float(config.router_l2_penalty),
            "oof_auc": float(router_auc),
            "gate_threshold": router_gate_threshold,
            "gate_pass": router_gate_pass,
            "oof_asset_path": str(oof_asset_path),
            "fold_summaries": router_fold_summaries,
        },
    }

    if not router_gate_pass:
        return result

    unsafe_indices = np.flatnonzero(unsafe_labels)
    safe_indices = np.flatnonzero(~unsafe_labels)
    safe_order = safe_indices[np.argsort(-router_scores_oof[safe_indices])]
    safe_quota = min(int(unsafe_indices.size), int(safe_order.size))
    hard_negative_indices = np.sort(safe_order[:safe_quota])
    specialist_indices = np.sort(np.concatenate([unsafe_indices, hard_negative_indices]))

    specialist_oof_mean = np.zeros_like(train_blocks.targets, dtype=float)
    specialist_oof_std = np.zeros_like(train_blocks.targets, dtype=float)
    specialist_oof_cdf = np.zeros_like(train_blocks.targets, dtype=float)
    specialist_oof_hits = {label: np.zeros_like(train_blocks.targets, dtype=float) for label in ("0.5", "0.8", "0.9")}
    specialist_fold_summaries: list[dict[str, Any]] = []
    for fold_index, (fold_train_idx, fold_test_idx) in enumerate(outer_folds):
        fold_specialist_candidates = np.intersect1d(fold_train_idx, specialist_indices, assume_unique=False)
        if fold_specialist_candidates.size < 8:
            raise RuntimeError(f"Specialist subset is too small on fold {fold_index}: {fold_specialist_candidates.size}")
        fit_train_idx, calibration_idx = _nested_train_calibration_split(
            fold_specialist_candidates,
            calibration_fraction=inner_calibration_fraction,
            seed=config.seed + 100 + fold_index,
        )
        fit = _train_selected_candidate(
            train_blocks,
            baseline_train_config,
            fit_train_idx,
            calibration_idx,
            num_posterior_samples=config.oof_num_posterior_samples,
            device=device,
        )
        fold_eval = _evaluate_posterior_detailed(
            fit["posterior"],
            fit["embeddings"],
            train_blocks.targets,
            fold_test_idx,
            target_transform=fit["target_transform"],
            num_posterior_samples=config.oof_num_posterior_samples,
            device=device,
        )
        specialist_oof_mean[fold_test_idx] = np.asarray(fold_eval["posterior_mean"], dtype=float)
        specialist_oof_std[fold_test_idx] = np.asarray(fold_eval["posterior_std"], dtype=float)
        specialist_oof_cdf[fold_test_idx] = np.asarray(fold_eval["posterior_cdf_at_truth"], dtype=float)
        for label in ("0.5", "0.8", "0.9"):
            specialist_oof_hits[label][fold_test_idx] = np.asarray(fold_eval["coverage_hits"][label], dtype=float)
        specialist_fold_summaries.append(
            {
                "fold_index": int(fold_index),
                "n_specialist_fit": int(fit_train_idx.size),
                "n_specialist_calibration": int(calibration_idx.size),
                "selected_seed": int(fit["selected_seed"]),
                "selection_score": float(fit["selection_metrics"]["selection_score"]),
            }
        )
    specialist_oof_eval = _merge_detailed_evaluations(
        {
            "sample_indices": np.arange(train_blocks.targets.shape[0], dtype=int),
            "truth": oof_truth,
            "posterior_mean": specialist_oof_mean,
            "posterior_std": specialist_oof_std,
            "posterior_cdf_at_truth": specialist_oof_cdf,
            "coverage_hits": specialist_oof_hits,
        },
        {
            "sample_indices": np.arange(train_blocks.targets.shape[0], dtype=int),
            "truth": oof_truth,
            "posterior_mean": specialist_oof_mean,
            "posterior_std": specialist_oof_std,
            "posterior_cdf_at_truth": specialist_oof_cdf,
            "coverage_hits": specialist_oof_hits,
        },
        np.ones(train_blocks.targets.shape[0], dtype=bool),
    )
    oracle_eval = _merge_detailed_evaluations(specialist_oof_eval, oof_baseline_eval, unsafe_labels)
    oracle_gate = _oracle_gate(
        oof_baseline_eval,
        oracle_eval,
        target_names=target_names,
        high_z_threshold=config.high_z_threshold,
        bh_mae_improvement=config.oracle_bh_mae_improvement,
        bh_coverage_improvement=config.oracle_bh_coverage_improvement,
        axis_mae_degradation_cap=config.oracle_axis_mae_degradation_cap,
        failure_count_improvement=config.oracle_failure_count_improvement,
    )
    result["specialist"] = {
        "unsafe_count": int(unsafe_indices.size),
        "hard_negative_count": int(hard_negative_indices.size),
        "specialist_subset_count": int(specialist_indices.size),
        "fold_summaries": specialist_fold_summaries,
        "oracle_metrics": _metric_map(oracle_eval, target_names),
        "oracle_gate": oracle_gate,
    }

    if not bool(oracle_gate["pass"]):
        return result

    routing_threshold = select_routing_threshold(
        router_scores_oof,
        unsafe_labels,
        recall_target=config.routing_recall_target,
        safe_fpr_cap=config.routing_safe_fpr_cap,
    )
    result["routing"] = {
        "threshold": routing_threshold,
    }
    if routing_threshold is None:
        return result

    full_router_model = _fit_ridge_router(
        router_features,
        unsafe_labels.astype(float),
        l2_penalty=config.router_l2_penalty,
    )
    result["router"]["full_model_top_weights"] = _top_feature_weights(
        router_feature_labels,
        np.asarray(full_router_model["coef"], dtype=float)[1:],
    )

    specialist_fit_train_idx, specialist_calibration_idx = _nested_train_calibration_split(
        specialist_indices,
        calibration_fraction=inner_calibration_fraction,
        seed=config.seed + 1000,
    )
    full_specialist_fit = _train_selected_candidate(
        train_blocks,
        baseline_train_config,
        specialist_fit_train_idx,
        specialist_calibration_idx,
        num_posterior_samples=config.oof_num_posterior_samples,
        device=device,
    )
    specialist_artifact_payload = _build_artifact_from_fit(full_specialist_fit, baseline_train_config)
    specialist_artifact_path = save_sbi_4d_posterior_artifact(
        output_dir / config.specialist_artifact_filename,
        posterior=specialist_artifact_payload["posterior"],
        preprocessing=specialist_artifact_payload["preprocessing"],
        target_transform=specialist_artifact_payload["target_transform"],
        training_metadata=specialist_artifact_payload["training_metadata"],
    )

    baseline_external_eval = _evaluate_loaded_artifact_on_blocks(
        artifact,
        external_blocks,
        baseline_external_config,
        num_posterior_samples=config.external_num_posterior_samples,
        device=device,
    )
    specialist_external_eval = _evaluate_loaded_artifact_on_blocks(
        specialist_artifact_payload,
        external_blocks,
        baseline_external_config,
        num_posterior_samples=config.external_num_posterior_samples,
        device=device,
    )
    external_router_features, _ = _prepare_router_features(external_blocks)
    external_router_scores = _predict_ridge_router(full_router_model, external_router_features)
    route_mask = external_router_scores >= float(routing_threshold["threshold"])
    routed_external_eval = _merge_detailed_evaluations(specialist_external_eval, baseline_external_eval, route_mask)

    result["routing"]["specialist_artifact_path"] = str(specialist_artifact_path)
    result["routing"]["external_routed_fraction"] = float(np.mean(route_mask))
    result["routing"]["external_router_score_mean"] = float(np.mean(external_router_scores))
    result["routing"]["external_router_score_std"] = float(np.std(external_router_scores))
    result["external_evaluation"] = {
        "baseline_metrics": _metric_map(baseline_external_eval, target_names),
        "routed_metrics": _metric_map(routed_external_eval, target_names),
        "baseline_high_z_counts": summarize_high_z_counts(_abs_z_from_evaluation(baseline_external_eval), threshold=config.high_z_threshold),
        "routed_high_z_counts": summarize_high_z_counts(_abs_z_from_evaluation(routed_external_eval), threshold=config.high_z_threshold),
        "sample_id_71": {
            "baseline_abs_z": _abs_z_from_evaluation(baseline_external_eval)[71].tolist() if baseline_external_eval["truth"].shape[0] > 71 else None,
            "routed_abs_z": _abs_z_from_evaluation(routed_external_eval)[71].tolist() if routed_external_eval["truth"].shape[0] > 71 else None,
        },
        "sample_id_245": {
            "baseline_abs_z": _abs_z_from_evaluation(baseline_external_eval)[245].tolist() if baseline_external_eval["truth"].shape[0] > 245 else None,
            "routed_abs_z": _abs_z_from_evaluation(routed_external_eval)[245].tolist() if routed_external_eval["truth"].shape[0] > 245 else None,
        },
        "sample_id_99": {
            "baseline_abs_z": _abs_z_from_evaluation(baseline_external_eval)[99].tolist() if baseline_external_eval["truth"].shape[0] > 99 else None,
            "routed_abs_z": _abs_z_from_evaluation(routed_external_eval)[99].tolist() if routed_external_eval["truth"].shape[0] > 99 else None,
        },
        "sample_id_105": {
            "baseline_abs_z": _abs_z_from_evaluation(baseline_external_eval)[105].tolist() if baseline_external_eval["truth"].shape[0] > 105 else None,
            "routed_abs_z": _abs_z_from_evaluation(routed_external_eval)[105].tolist() if routed_external_eval["truth"].shape[0] > 105 else None,
        },
        "baseline_max_b_abs_z_sample": int(np.argmax(_abs_z_from_evaluation(baseline_external_eval)[:, 3])),
    }
    router_model_path = output_dir / "router_model.npz"
    np.savez(
        router_model_path,
        mean=np.asarray(full_router_model["mean"], dtype=float),
        scale=np.asarray(full_router_model["scale"], dtype=float),
        coef=np.asarray(full_router_model["coef"], dtype=float),
        feature_labels=np.asarray(router_feature_labels, dtype=str),
    )
    result["routing"]["router_model_path"] = str(router_model_path)
    return result


def _write_summary(result: dict[str, Any], path: Path) -> None:
    lines = [
        "# Routed 4D SBI Summary",
        "",
        f"- baseline_artifact: `{result['baseline_reference']['baseline_artifact_path']}`",
        f"- baseline_output_dir_untouched: `{result['baseline_reference']['baseline_output_dir_untouched']}`",
        f"- train_dataset: `{result['baseline_reference']['baseline_train_dataset_path']}`",
        f"- external_dataset: `{result['baseline_reference']['baseline_external_dataset_path']}`",
        "",
        "## OOF Baseline",
        "",
    ]
    for name, metrics in result["oof_baseline"]["metrics"].items():
        lines.append(
            f"- {name}: mae={metrics['mae']:.6g}, coverage_90={metrics['coverage_90']:.4f}, posterior_std_mean={metrics['posterior_std_mean']:.6g}"
        )
    lines.extend(
        [
            "",
            "## Failure Typology",
            "",
        ]
    )
    for name, count in result["oof_baseline"]["failure_typology_counts"].items():
        lines.append(f"- {name}: {count}")
    lines.extend(
        [
            "",
            "## Router",
            "",
            f"- feature_count: {result['router']['feature_count']}",
            f"- oof_auc: {result['router']['oof_auc']:.4f}",
            f"- gate_pass: {int(bool(result['router']['gate_pass']))}",
        ]
    )
    if result["router"].get("gate_threshold") is not None:
        gate = result["router"]["gate_threshold"]
        lines.extend(
            [
                f"- gate_threshold: {gate['threshold']:.6g}",
                f"- gate_precision: {gate['precision']:.4f}",
                f"- gate_recall: {gate['recall']:.4f}",
                f"- gate_head_mixed_recall: {gate['head_mixed_recall']:.4f}",
                f"- gate_safe_fpr: {gate['safe_false_positive_rate']:.4f}",
            ]
        )
    if "specialist" in result:
        lines.extend(
            [
                "",
                "## Specialist Oracle",
                "",
                f"- unsafe_count: {result['specialist']['unsafe_count']}",
                f"- hard_negative_count: {result['specialist']['hard_negative_count']}",
                f"- specialist_subset_count: {result['specialist']['specialist_subset_count']}",
                f"- oracle_gate_pass: {int(bool(result['specialist']['oracle_gate']['pass']))}",
                f"- oracle_b_BH_mae_improvement_fraction: {result['specialist']['oracle_gate']['b_BH_mae_improvement_fraction']:.4f}",
                f"- oracle_b_BH_coverage_90_gain: {result['specialist']['oracle_gate']['b_BH_coverage_90_gain']:.4f}",
                f"- oracle_head_mass_high_z_drop_fraction: {result['specialist']['oracle_gate']['head_mass_high_z_drop_fraction']:.4f}",
                f"- oracle_mixed_high_z_drop_fraction: {result['specialist']['oracle_gate']['mixed_high_z_drop_fraction']:.4f}",
            ]
        )
    if result.get("routing", {}).get("threshold") is not None:
        routing = result["routing"]["threshold"]
        lines.extend(
            [
                "",
                "## Routed External Evaluation",
                "",
                f"- routing_threshold: {routing['threshold']:.6g}",
                f"- routing_recall: {routing['recall']:.4f}",
                f"- routing_safe_fpr: {routing['safe_false_positive_rate']:.4f}",
                f"- external_routed_fraction: {result['routing']['external_routed_fraction']:.4f}",
            ]
        )
        for name, metrics in result["external_evaluation"]["baseline_metrics"].items():
            routed = result["external_evaluation"]["routed_metrics"][name]
            lines.append(
                f"- {name}: baseline_mae={metrics['mae']:.6g}, routed_mae={routed['mae']:.6g}, baseline_cov90={metrics['coverage_90']:.4f}, routed_cov90={routed['coverage_90']:.4f}"
            )
        lines.extend(
            [
                "",
                "### High-Z Counts",
                "",
                f"- baseline_mixed_high_z_count: {result['external_evaluation']['baseline_high_z_counts']['mixed_high_z_count']}",
                f"- routed_mixed_high_z_count: {result['external_evaluation']['routed_high_z_counts']['mixed_high_z_count']}",
                f"- baseline_head_mass_high_z_count: {result['external_evaluation']['baseline_high_z_counts']['head_mass_high_z_count']}",
                f"- routed_head_mass_high_z_count: {result['external_evaluation']['routed_high_z_counts']['head_mass_high_z_count']}",
                f"- baseline_any_high_z_count: {result['external_evaluation']['baseline_high_z_counts']['any_high_z_count']}",
                f"- routed_any_high_z_count: {result['external_evaluation']['routed_high_z_counts']['any_high_z_count']}",
                f"- baseline_max_b_abs_z_sample: {result['external_evaluation']['baseline_max_b_abs_z_sample']}",
            ]
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def run_routed_4d(config: Routed4DConfig) -> dict[str, Any]:
    if not config.baseline_artifact_path.strip():
        raise ValueError("'baseline_artifact_path' must be a non-empty string.")
    if not config.train_dataset_path.strip():
        raise ValueError("'train_dataset_path' must be a non-empty string.")
    if not config.external_dataset_path.strip():
        raise ValueError("'external_dataset_path' must be a non-empty string.")
    if not config.output_dir.strip():
        raise ValueError("'output.directory' must be a non-empty string.")
    if config.num_folds != 5:
        raise ValueError("This routed workflow currently expects num_folds=5 for honest OOF labeling.")
    result = _router_and_specialist_pipeline(config)
    output_dir = Path(config.output_dir)
    json_path = write_output(result, str(output_dir), config.result_filename)
    summary_path = output_dir / config.summary_filename
    _write_summary(result, summary_path)
    return {
        "result_path": json_path,
        "summary_path": summary_path,
        "result": result,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run routed-specialist 4D SBI validation without altering the canonical baseline.")
    parser.add_argument("--config", required=True, help="Path to routed 4D YAML config.")
    args = parser.parse_args(argv)
    config = load_routed_4d_config(args.config)
    outputs = run_routed_4d(config)
    print(str(outputs["result_path"]))
    print(str(outputs["summary_path"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
