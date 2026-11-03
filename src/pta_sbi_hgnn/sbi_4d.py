from __future__ import annotations

from dataclasses import dataclass
import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from sbi.inference import SNPE
from sbi.utils import BoxUniform, posterior_nn

from .benchmark_dataset import make_reproducible_split_indices
from .hgnn_checkpoint import align_feature_arrays_to_checkpoint, load_hgnn_encoder_checkpoint
from .hgnn_train import HGNNTrainConfig, _build_tensor_arrays, _make_batch, _prepare_dataset, _standardize_feature_arrays
from .io import write_output


@dataclass(frozen=True)
class SBI4DConfig:
    dataset_path: str
    encoder_checkpoint: str
    output_dir: str
    target_names: tuple[str, ...]
    dataset_adapter_kind: str | None = "residual_v1_formal"
    derived_target_context: dict[str, float] | None = None
    global_feature_fields: tuple[str, ...] = (
        "split_foreground_power_total",
        "split_background_power_total",
        "split_foreground_fourth_total",
        "total_residual_rms_per_pulsar",
        "cadence_summary",
    )
    systematics_feature_field: str | None = None
    auxiliary_bridge_feature_field: str | None = None
    angular_conditioning_feature_fields: tuple[str, ...] = (
        "systematics_observable_features",
        "cadence_summary",
    )
    bridge_summary_strategy: str = "cross_block_v1"
    embedding_strategy: str = "physical_split_joint_4d"
    seed: int = 2026
    train_fraction: float = 0.7
    test_fraction: float = 0.2
    limit_samples: int | None = None
    max_num_epochs: int = 6
    training_batch_size: int = 512
    posterior_hidden_features: int = 96
    posterior_num_transforms: int = 4
    target_transform: str = "standardize"
    posterior_validation_fraction: float = 0.1
    posterior_stop_after_epochs: int = 20
    selection_max_evaluations: int = 128
    selection_num_seeds: int = 3
    selection_seed_stride: int = 1000
    selection_variance_penalty: float = 0.5
    selection_cdf_weight: float = 0.25
    selection_zscore_weight: float = 0.01
    selection_regime_stratified: bool = False
    selection_regime_metric_weight: float = 0.0
    candidate_max_num_epochs: tuple[int, ...] = ()
    candidate_training_batch_sizes: tuple[int, ...] = ()
    candidate_posterior_hidden_features: tuple[int, ...] = ()
    candidate_posterior_num_transforms: tuple[int, ...] = ()
    candidate_target_transforms: tuple[str, ...] = ()
    num_posterior_samples: int = 256
    max_test_evaluations: int = 64
    device: str = "cpu"
    output_filename: str = "sbi_4d_results.json"
    summary_filename: str = "sbi_4d_summary.md"
    posterior_artifact_filename: str = "sbi_4d_posterior_artifact.pt"


CROSS_BLOCK_V1_LABELS = (
    "fg_bg_logratio",
    "shot_proxy",
    "anisotropy_strength",
    "anisotropy_delta",
    "systematics_strength",
    "fg_bg_x_anisotropy",
    "shot_x_anisotropy",
    "fg_bg_x_systematics",
    "shot_x_systematics",
)

ANGULAR_SYSTEMATICS_ANGULAR_FEATURES: tuple[tuple[str, int], ...] = (
    ("dipole_ratio_mean", 1),
    ("quadrupole_ratio_mean", 2),
    ("anisotropy_mean", 7),
    ("anisotropy_delta", 8),
)

ANGULAR_SYSTEMATICS_CONTEXT_FEATURES: tuple[tuple[str, int], ...] = (
    ("coherence_lowband_corr_mean", 2),
    ("coherence_highband_cleaned_corr_mean", 4),
    ("common_fraction_mean", 5),
    ("cadence_std", 11),
    ("cadence_range", 12),
)


def _load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle) or {}
    if not isinstance(payload, dict):
        raise ValueError("SBI config YAML top level must be a mapping.")
    return payload


def _coerce_int_tuple(value: Any) -> tuple[int, ...]:
    if value is None:
        return ()
    if isinstance(value, int):
        return (int(value),)
    if not isinstance(value, list):
        raise ValueError("Expected an int or list of ints.")
    return tuple(int(item) for item in value)


def _coerce_str_tuple(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        return (value.strip(),)
    if not isinstance(value, list):
        raise ValueError("Expected a string or list of strings.")
    return tuple(str(item).strip() for item in value)


def load_sbi_4d_config(path: str | Path) -> SBI4DConfig:
    raw = _load_yaml(path)
    output = raw.get("output") or {}
    target_names = raw.get("target_names") or []
    if not isinstance(target_names, list) or len(target_names) < 2:
        raise ValueError("'target_names' must be a list of at least two parameter names.")
    derived_target_context = raw.get("derived_target_context")
    if derived_target_context is not None:
        if not isinstance(derived_target_context, dict):
            raise ValueError("'derived_target_context' must be a mapping.")
        derived_target_context = {str(key): float(value) for key, value in derived_target_context.items()}
    return SBI4DConfig(
        dataset_path=str(raw.get("dataset_path", "")).strip(),
        encoder_checkpoint=str(raw.get("encoder_checkpoint", "")).strip(),
        output_dir=str(output.get("directory", "")).strip(),
        target_names=tuple(str(name).strip() for name in target_names),  # type: ignore[arg-type]
        dataset_adapter_kind=str((raw.get("dataset_adapter") or {}).get("kind", "residual_v1_formal")).strip(),
        derived_target_context=derived_target_context,
        global_feature_fields=tuple(
            str(item).strip()
            for item in raw.get(
                "global_feature_fields",
                [
                    "split_foreground_power_total",
                    "split_background_power_total",
                    "split_foreground_fourth_total",
                    "total_residual_rms_per_pulsar",
                    "cadence_summary",
                ],
            )
        ),
        angular_conditioning_feature_fields=_coerce_str_tuple(
            raw.get("angular_conditioning_feature_fields", ["systematics_observable_features", "cadence_summary"])
        ),
        systematics_feature_field=(
            str(raw.get("systematics_feature_field", "")).strip() or None
        ),
        auxiliary_bridge_feature_field=(
            str(raw.get("auxiliary_bridge_feature_field", "")).strip() or None
        ),
        bridge_summary_strategy=str(raw.get("bridge_summary_strategy", "cross_block_v1")).strip() or "cross_block_v1",
        embedding_strategy=str(raw.get("embedding_strategy", "physical_split_joint_4d")).strip() or "physical_split_joint_4d",
        seed=int(raw.get("seed", 2026)),
        train_fraction=float(raw.get("train_fraction", 0.7)),
        test_fraction=float(raw.get("test_fraction", 0.2)),
        limit_samples=int(raw["limit_samples"]) if raw.get("limit_samples") is not None else None,
        max_num_epochs=int(raw.get("max_num_epochs", 6)),
        training_batch_size=int(raw.get("training_batch_size", 512)),
        posterior_hidden_features=int(raw.get("posterior_hidden_features", 96)),
        posterior_num_transforms=int(raw.get("posterior_num_transforms", 4)),
        target_transform=str(raw.get("target_transform", "standardize")).strip() or "standardize",
        posterior_validation_fraction=float(raw.get("posterior_validation_fraction", 0.1)),
        posterior_stop_after_epochs=int(raw.get("posterior_stop_after_epochs", 20)),
        selection_max_evaluations=int(raw.get("selection_max_evaluations", 128)),
        selection_num_seeds=int(raw.get("selection_num_seeds", 3)),
        selection_seed_stride=int(raw.get("selection_seed_stride", 1000)),
        selection_variance_penalty=float(raw.get("selection_variance_penalty", 0.5)),
        selection_cdf_weight=float(raw.get("selection_cdf_weight", 0.25)),
        selection_zscore_weight=float(raw.get("selection_zscore_weight", 0.01)),
        selection_regime_stratified=bool(raw.get("selection_regime_stratified", False)),
        selection_regime_metric_weight=float(raw.get("selection_regime_metric_weight", 0.0)),
        candidate_max_num_epochs=_coerce_int_tuple(raw.get("candidate_max_num_epochs")),
        candidate_training_batch_sizes=_coerce_int_tuple(raw.get("candidate_training_batch_sizes")),
        candidate_posterior_hidden_features=_coerce_int_tuple(raw.get("candidate_posterior_hidden_features")),
        candidate_posterior_num_transforms=_coerce_int_tuple(raw.get("candidate_posterior_num_transforms")),
        candidate_target_transforms=_coerce_str_tuple(raw.get("candidate_target_transforms")),
        num_posterior_samples=int(raw.get("num_posterior_samples", 256)),
        max_test_evaluations=int(raw.get("max_test_evaluations", 64)),
        device=str(raw.get("device", "cpu")).strip() or "cpu",
        output_filename=str(output.get("filename", "sbi_4d_results.json")).strip() or "sbi_4d_results.json",
        summary_filename=str(output.get("summary_filename", "sbi_4d_summary.md")).strip() or "sbi_4d_summary.md",
        posterior_artifact_filename=str(output.get("posterior_artifact_filename", "sbi_4d_posterior_artifact.pt")).strip() or "sbi_4d_posterior_artifact.pt",
    )


def _build_frequency_block_conditionals(
    directional_mode_features: np.ndarray,
    anisotropy_features: np.ndarray,
) -> np.ndarray:
    n_frequency = int(directional_mode_features.shape[1])
    n_blocks = 2 if n_frequency < 6 else 3
    block_edges = np.linspace(0, n_frequency, n_blocks + 1, dtype=int)

    directional_blocks: list[np.ndarray] = []
    anisotropy_blocks: list[np.ndarray] = []
    for block_index in range(n_blocks):
        start = int(block_edges[block_index])
        stop = int(block_edges[block_index + 1])
        if stop <= start:
            continue
        directional_blocks.append(np.mean(directional_mode_features[:, start:stop, :], axis=1))
        anisotropy_blocks.append(np.mean(anisotropy_features[:, start:stop], axis=1, keepdims=True))

    if not directional_blocks:
        return np.zeros((directional_mode_features.shape[0], 0), dtype=float)

    directional_summary = np.concatenate(directional_blocks, axis=1)
    anisotropy_summary = np.concatenate(anisotropy_blocks, axis=1)

    if len(directional_blocks) >= 2:
        directional_delta = directional_blocks[-1] - directional_blocks[0]
        anisotropy_delta = anisotropy_blocks[-1] - anisotropy_blocks[0]
        return np.concatenate([directional_summary, directional_delta, anisotropy_summary, anisotropy_delta], axis=1)
    return np.concatenate([directional_summary, anisotropy_summary], axis=1)


def _build_cross_block_v1_bridge_features(raw_arrays: dict[str, np.ndarray]) -> np.ndarray:
    eps = 1.0e-30
    foreground_power = np.asarray(raw_arrays["split_foreground_power_total"], dtype=float).reshape(len(raw_arrays["split_foreground_power_total"]), -1)
    background_power = np.asarray(raw_arrays["split_background_power_total"], dtype=float).reshape(len(raw_arrays["split_background_power_total"]), -1)
    foreground_fourth = np.asarray(raw_arrays["split_foreground_fourth_total"], dtype=float).reshape(len(raw_arrays["split_foreground_fourth_total"]), -1)
    angular_physics = np.asarray(raw_arrays["angular_physics_features"], dtype=float).reshape(len(raw_arrays["angular_physics_features"]), -1)
    systematics = np.asarray(raw_arrays["systematics_observable_features"], dtype=float).reshape(len(raw_arrays["systematics_observable_features"]), -1)

    fg_bg_logratio = np.log10((np.mean(foreground_power, axis=1) + eps) / (np.mean(background_power, axis=1) + eps))
    shot_proxy = np.log10(
        (np.mean(foreground_fourth, axis=1) + eps)
        / (np.square(np.mean(foreground_power, axis=1)) + eps)
        + eps
    )
    anisotropy_strength = np.mean(angular_physics[:, [1, 2, 3, 7]], axis=1)
    anisotropy_delta = angular_physics[:, 8]
    systematics_strength = np.mean(systematics[:, [0, 2, 5]], axis=1)

    return np.stack(
        [
            fg_bg_logratio,
            shot_proxy,
            anisotropy_strength,
            anisotropy_delta,
            systematics_strength,
            fg_bg_logratio * anisotropy_strength,
            shot_proxy * anisotropy_strength,
            fg_bg_logratio * systematics_strength,
            shot_proxy * systematics_strength,
        ],
        axis=1,
    )


def _build_angular_systematics_bridge_features(raw_arrays: dict[str, np.ndarray]) -> np.ndarray:
    angular_physics = np.asarray(raw_arrays["angular_physics_features"], dtype=float).reshape(len(raw_arrays["angular_physics_features"]), -1)
    systematics = np.asarray(raw_arrays["systematics_observable_features"], dtype=float).reshape(len(raw_arrays["systematics_observable_features"]), -1)

    angular_block = np.stack(
        [angular_physics[:, index] for _, index in ANGULAR_SYSTEMATICS_ANGULAR_FEATURES],
        axis=1,
    )
    context_block = np.stack(
        [systematics[:, index] for _, index in ANGULAR_SYSTEMATICS_CONTEXT_FEATURES],
        axis=1,
    )
    interaction_block = np.einsum("si,sj->sij", angular_block, context_block).reshape(angular_block.shape[0], -1)
    features = np.concatenate([angular_block, context_block, interaction_block], axis=1)
    return np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)


def _bridge_summary_labels(strategy: str) -> tuple[str, ...]:
    if strategy == "cross_block_v1":
        return CROSS_BLOCK_V1_LABELS
    if strategy == "angular_systematics_v1":
        angular_labels = tuple(name for name, _ in ANGULAR_SYSTEMATICS_ANGULAR_FEATURES)
        context_labels = tuple(name for name, _ in ANGULAR_SYSTEMATICS_CONTEXT_FEATURES)
        interaction_labels = tuple(
            f"{angular_name}__x__{context_name}"
            for angular_name in angular_labels
            for context_name in context_labels
        )
        return CROSS_BLOCK_V1_LABELS + angular_labels + context_labels + interaction_labels
    raise ValueError(f"Unsupported bridge_summary_strategy: {strategy}")


def _build_bridge_summary(raw_arrays: dict[str, np.ndarray], strategy: str) -> np.ndarray:
    base_summary = _build_cross_block_v1_bridge_features(raw_arrays)
    if strategy == "cross_block_v1":
        return base_summary
    if strategy == "angular_systematics_v1":
        coupling_summary = _build_angular_systematics_bridge_features(raw_arrays)
        return np.concatenate([base_summary, coupling_summary], axis=1)
    raise ValueError(f"Unsupported bridge_summary_strategy: {strategy}")


def _safe_standardize(array: np.ndarray, train_idx: np.ndarray) -> np.ndarray:
    mean = np.mean(array[train_idx], axis=0)
    scale = np.std(array[train_idx], axis=0)
    scale = np.where(scale > 0.0, scale, 1.0)
    return (array - mean) / scale


def _select_4d_physical_embedding(
    components: dict[str, torch.Tensor],
    strategy: str,
) -> tuple[torch.Tensor, dict[str, list[str]], dict[str, tuple[int, int]]]:
    if strategy != "physical_split_joint_4d":
        raise ValueError(f"Unsupported embedding_strategy: {strategy}")

    # The native residual branch remains part of the encoder representation learning,
    # but we exclude its pooled component from the explicit population posterior block
    # until it improves 4D joint geometry instead of destabilizing it.
    population_keys = [key for key in ("graph", "global", "residual") if key in components]
    anisotropy_keys = [key for key in ("global", "anisotropy", "angular_pair", "angular_mode", "directional_mode") if key in components]
    population_embedding = torch.cat([components[key] for key in population_keys], dim=-1)
    anisotropy_embedding = torch.cat([components[key] for key in anisotropy_keys], dim=-1)
    population_dim = int(population_embedding.shape[1])
    anisotropy_dim = int(anisotropy_embedding.shape[1])
    return torch.cat([population_embedding, anisotropy_embedding], dim=-1), {
        "population_head": population_keys,
        "anisotropy_head": anisotropy_keys,
    }, {
        "population_head": (0, population_dim),
        "anisotropy_head": (population_dim, population_dim + anisotropy_dim),
    }


def _encode_components_for_checkpoint(
    arrays: dict[str, np.ndarray],
    checkpoint_path: str,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    encoder, checkpoint = load_hgnn_encoder_checkpoint(checkpoint_path, device)
    aligned_arrays = align_feature_arrays_to_checkpoint(arrays, checkpoint)
    standardized_arrays = dict(aligned_arrays)
    standardized_arrays.update(_standardize_feature_arrays(aligned_arrays, checkpoint["normalization"], include_targets=False))
    edge_index = torch.as_tensor(standardized_arrays["edge_index"], dtype=torch.long, device=device)
    pair_tensor = torch.as_tensor(standardized_arrays["pair_features"], dtype=torch.float32, device=device)
    background_pair_tensor = torch.as_tensor(standardized_arrays["background_pair_features"], dtype=torch.float32, device=device)
    angular_pair_tensor = torch.as_tensor(standardized_arrays["angular_pair_features"], dtype=torch.float32, device=device)
    angular_mode_tensor = torch.as_tensor(standardized_arrays["angular_mode_features"], dtype=torch.float32, device=device)
    angular_conditioning_tensor = torch.as_tensor(standardized_arrays["angular_conditioning_features"], dtype=torch.float32, device=device)
    directional_mode_tensor = torch.as_tensor(standardized_arrays["directional_mode_features"], dtype=torch.float32, device=device)
    anisotropy_tensor = torch.as_tensor(standardized_arrays["anisotropy_features"], dtype=torch.float32, device=device)
    edge_tensor = torch.as_tensor(standardized_arrays["edge_features"], dtype=torch.float32, device=device)
    global_tensor = torch.as_tensor(standardized_arrays["global_features"], dtype=torch.float32, device=device)
    node_tensor = torch.as_tensor(standardized_arrays["node_features"], dtype=torch.float32, device=device)
    residual_node_tensor = torch.as_tensor(standardized_arrays["residual_node_features"], dtype=torch.float32, device=device)
    residual_native_tensor = torch.as_tensor(standardized_arrays["residual_native_series"], dtype=torch.float32, device=device)

    with torch.no_grad():
        indices = torch.arange(pair_tensor.shape[0], device=device)
        batch = _make_batch(
            indices,
            pair_tensor=pair_tensor,
            background_pair_tensor=background_pair_tensor,
            angular_pair_tensor=angular_pair_tensor,
            angular_mode_tensor=angular_mode_tensor,
            angular_conditioning_tensor=angular_conditioning_tensor,
            directional_mode_tensor=directional_mode_tensor,
            edge_tensor=edge_tensor,
            node_tensor=node_tensor,
            residual_node_tensor=residual_node_tensor,
            residual_native_tensor=residual_native_tensor,
            global_tensor=global_tensor,
            anisotropy_tensor=anisotropy_tensor,
        )
        components = encoder.encoder.encode_components(batch, edge_index)
    return components


def _build_embedding_blocks(
    config: SBI4DConfig,
) -> tuple[
    np.ndarray,
    np.ndarray,
    dict[str, list[str]],
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    dict[str, tuple[int, int]],
]:
    train_config = HGNNTrainConfig(
        dataset_path=config.dataset_path,
        output_dir=config.output_dir,
        seed=config.seed,
        dataset_adapter_kind=config.dataset_adapter_kind,
        derived_target_context=config.derived_target_context,
        global_feature_fields=config.global_feature_fields,
        angular_conditioning_feature_fields=config.angular_conditioning_feature_fields,
        target_names=config.target_names,
        limit_samples=config.limit_samples,
        device=config.device,
    )
    dataset, _ = _prepare_dataset(train_config)
    _, arrays = _build_tensor_arrays(dataset, train_config)

    device = torch.device(config.device)
    components = _encode_components_for_checkpoint(arrays, config.encoder_checkpoint, device)
    embeddings, component_groups, block_slices = _select_4d_physical_embedding(components, config.embedding_strategy)
    embeddings = embeddings.cpu().numpy()
    n_samples = embeddings.shape[0]

    conditional_summary = None
    if config.embedding_strategy == "physical_split_joint_4d":
        conditional_summary = _build_frequency_block_conditionals(
            arrays["directional_mode_features"],
            arrays["anisotropy_features"].reshape(arrays["anisotropy_features"].shape[0], -1),
        )
    systematics_summary = None
    if config.systematics_feature_field:
        systematics_summary = np.asarray(dataset.raw_arrays[config.systematics_feature_field], dtype=float)[:n_samples].reshape(n_samples, -1)
    auxiliary_bridge_summary = None
    if config.auxiliary_bridge_feature_field:
        auxiliary_bridge_summary = np.asarray(
            dataset.raw_arrays[config.auxiliary_bridge_feature_field],
            dtype=float,
        )[:n_samples].reshape(n_samples, -1)
    truncated_raw_arrays = {
        key: np.asarray(value)[:n_samples] if np.asarray(value).ndim >= 1 and np.asarray(value).shape[0] >= n_samples else np.asarray(value)
        for key, value in dataset.raw_arrays.items()
    }
    bridge_summary = _build_bridge_summary(truncated_raw_arrays, config.bridge_summary_strategy)
    return (
        embeddings,
        arrays["targets"],
        component_groups,
        conditional_summary,
        systematics_summary,
        bridge_summary,
        auxiliary_bridge_summary,
        block_slices,
    )


def _fit_standardizer(array: np.ndarray, train_idx: np.ndarray) -> dict[str, np.ndarray]:
    mean = np.mean(array[train_idx], axis=0)
    scale = np.std(array[train_idx], axis=0)
    scale = np.where(scale > 0.0, scale, 1.0)
    return {
        "mean": np.asarray(mean, dtype=float),
        "scale": np.asarray(scale, dtype=float),
    }


def _apply_standardizer(array: np.ndarray, standardizer: dict[str, np.ndarray]) -> np.ndarray:
    values = np.asarray(array, dtype=float)
    mean = np.asarray(standardizer["mean"], dtype=float)
    scale = np.asarray(standardizer["scale"], dtype=float)
    if values.ndim == 2 and mean.ndim == 1:
        target_dim = int(mean.shape[0])
        if values.shape[1] < target_dim:
            raise ValueError(
                f"Cannot standardize array with feature_dim={values.shape[1]} against expected_dim={target_dim}."
            )
        if values.shape[1] != target_dim:
            values = values[:, :target_dim]
    return (values - mean) / scale


def _assemble_embedding_matrix(
    base_embeddings: np.ndarray,
    *,
    component_groups: dict[str, list[str]],
    embedding_standardizer: dict[str, np.ndarray],
    bridge_summary_strategy: str = "cross_block_v1",
    conditional_summary: np.ndarray | None = None,
    conditional_standardizer: dict[str, np.ndarray] | None = None,
    systematics_summary: np.ndarray | None = None,
    systematics_standardizer: dict[str, np.ndarray] | None = None,
    bridge_summary: np.ndarray | None = None,
    bridge_standardizer: dict[str, np.ndarray] | None = None,
    auxiliary_bridge_summary: np.ndarray | None = None,
    auxiliary_bridge_standardizer: dict[str, np.ndarray] | None = None,
) -> np.ndarray:
    embeddings = _apply_standardizer(base_embeddings, embedding_standardizer)
    extra_blocks: list[np.ndarray] = []
    if conditional_summary is not None and conditional_summary.shape[1] > 0 and conditional_standardizer is not None:
        extra_blocks.append(_apply_standardizer(conditional_summary, conditional_standardizer))
        component_groups["anisotropy_frequency_conditionals"] = [
            "directional_mode_frequency_blocks",
            "anisotropy_frequency_blocks",
        ]
    if systematics_summary is not None and systematics_summary.shape[1] > 0 and systematics_standardizer is not None:
        extra_blocks.append(_apply_standardizer(systematics_summary, systematics_standardizer))
        component_groups["anisotropy_systematics_conditionals"] = [
            "systematics_observable_features"
        ]
    if extra_blocks:
        embeddings = np.concatenate([embeddings, *extra_blocks], axis=1)
    if bridge_summary is not None and bridge_summary.shape[1] > 0 and bridge_standardizer is not None:
        embeddings = np.concatenate([embeddings, _apply_standardizer(bridge_summary, bridge_standardizer)], axis=1)
        component_groups["cross_block_bridge_summaries"] = list(_bridge_summary_labels(bridge_summary_strategy))
    if auxiliary_bridge_summary is not None and auxiliary_bridge_summary.shape[1] > 0 and auxiliary_bridge_standardizer is not None:
        embeddings = np.concatenate(
            [embeddings, _apply_standardizer(auxiliary_bridge_summary, auxiliary_bridge_standardizer)],
            axis=1,
        )
        component_groups["auxiliary_bridge_features"] = [
            "foreground_bridge_auxiliary_summary"
        ]
    return embeddings


def _pairwise_mahalanobis_hit_rate(
    sample_array: np.ndarray,
    truth: np.ndarray,
    pair: tuple[int, int],
    level: float,
) -> float:
    pair_samples = sample_array[:, pair]
    pair_truth = truth[list(pair)]
    pair_mean = np.mean(pair_samples, axis=0)
    pair_cov = np.cov(pair_samples, rowvar=False)
    if pair_cov.shape != (2, 2):
        pair_cov = np.eye(2, dtype=float)
    pair_cov = pair_cov + 1.0e-6 * np.eye(2, dtype=float)
    delta = pair_truth - pair_mean
    mahalanobis_sq = float(delta.T @ np.linalg.inv(pair_cov) @ delta)
    chi2_threshold = -2.0 * math.log(max(1.0e-6, 1.0 - level))
    return float(mahalanobis_sq <= chi2_threshold)


def _pairwise_correlation_matrix(sample_array: np.ndarray) -> np.ndarray:
    covariance = np.cov(sample_array, rowvar=False)
    if covariance.ndim != 2:
        return np.eye(sample_array.shape[1], dtype=float)
    scale = np.sqrt(np.clip(np.diag(covariance), 1.0e-12, None))
    denom = np.outer(scale, scale)
    correlation = covariance / np.where(denom > 0.0, denom, 1.0)
    return np.clip(correlation, -1.0, 1.0)


def _fit_target_transform(train_targets: np.ndarray, transform_name: str) -> dict[str, np.ndarray | str]:
    if transform_name == "none":
        dim = train_targets.shape[1]
        return {
            "name": "none",
            "mean": np.zeros(dim, dtype=float),
            "matrix": np.eye(dim, dtype=float),
            "inverse_matrix": np.eye(dim, dtype=float),
        }
    if transform_name == "standardize":
        mean = np.mean(train_targets, axis=0)
        scale = np.std(train_targets, axis=0)
        scale = np.where(scale > 0.0, scale, 1.0)
        matrix = np.diag(1.0 / scale)
        inverse_matrix = np.diag(scale)
        return {
            "name": "standardize",
            "mean": mean,
            "matrix": matrix,
            "inverse_matrix": inverse_matrix,
        }
    if transform_name == "whiten":
        mean = np.mean(train_targets, axis=0)
        centered = train_targets - mean
        covariance = np.cov(centered, rowvar=False)
        covariance = covariance + 1.0e-8 * np.eye(covariance.shape[0], dtype=float)
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        eigenvalues = np.clip(eigenvalues, 1.0e-10, None)
        whitening = eigenvectors @ np.diag(1.0 / np.sqrt(eigenvalues)) @ eigenvectors.T
        inverse_whitening = eigenvectors @ np.diag(np.sqrt(eigenvalues)) @ eigenvectors.T
        return {
            "name": "whiten",
            "mean": mean,
            "matrix": whitening,
            "inverse_matrix": inverse_whitening,
        }
    raise ValueError(f"Unsupported target_transform: {transform_name}")


def _apply_target_transform(targets: np.ndarray, transform: dict[str, np.ndarray | str]) -> np.ndarray:
    mean = np.asarray(transform["mean"], dtype=float)
    matrix = np.asarray(transform["matrix"], dtype=float)
    return (targets - mean) @ matrix.T


def _invert_target_transform(samples: np.ndarray, transform: dict[str, np.ndarray | str]) -> np.ndarray:
    mean = np.asarray(transform["mean"], dtype=float)
    inverse_matrix = np.asarray(transform["inverse_matrix"], dtype=float)
    return samples @ inverse_matrix.T + mean


def _candidate_grid(config: SBI4DConfig) -> list[dict[str, Any]]:
    epochs = config.candidate_max_num_epochs or (config.max_num_epochs,)
    batch_sizes = config.candidate_training_batch_sizes or (config.training_batch_size,)
    hidden_features = config.candidate_posterior_hidden_features or (config.posterior_hidden_features,)
    num_transforms = config.candidate_posterior_num_transforms or (config.posterior_num_transforms,)
    transforms = config.candidate_target_transforms or (config.target_transform,)

    candidates: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    for epoch_count in epochs:
        for batch_size in batch_sizes:
            for hidden_dim in hidden_features:
                for transform_count in num_transforms:
                    for target_transform in transforms:
                        key = (epoch_count, batch_size, hidden_dim, transform_count, target_transform)
                        if key in seen:
                            continue
                        seen.add(key)
                        candidates.append(
                            {
                                "max_num_epochs": int(epoch_count),
                                "training_batch_size": int(batch_size),
                                "posterior_hidden_features": int(hidden_dim),
                                "posterior_num_transforms": int(transform_count),
                                "target_transform": str(target_transform),
                            }
                        )
    return candidates


def _pair_names(target_names: tuple[str, ...]) -> list[tuple[int, int, str]]:
    pair_names: list[tuple[int, int, str]] = []
    for first in range(len(target_names)):
        for second in range(first + 1, len(target_names)):
            pair_names.append((first, second, f"{target_names[first]}__{target_names[second]}"))
    return pair_names


def _evaluate_posterior(
    posterior: Any,
    embeddings: np.ndarray,
    targets: np.ndarray,
    indices: np.ndarray,
    *,
    target_transform: dict[str, np.ndarray | str],
    num_posterior_samples: int,
    device: torch.device,
    target_names: tuple[str, ...],
) -> dict[str, Any]:
    posterior_means: list[np.ndarray] = []
    posterior_stds: list[np.ndarray] = []
    truth_values: list[np.ndarray] = []
    posterior_cdf_values: list[np.ndarray] = []
    coverage_hits: dict[str, list[np.ndarray]] = {label: [] for label in ("0.5", "0.8", "0.9")}
    pair_names = _pair_names(target_names)
    pairwise_coverage_hits: dict[str, list[float]] = {
        f"{pair_name}@{level}": [] for _, _, pair_name in pair_names for level in ("0.8", "0.9")
    }
    pairwise_posterior_corrs: dict[str, list[float]] = {pair_name: [] for _, _, pair_name in pair_names}

    for index in indices.tolist():
        x_o = torch.as_tensor(embeddings[index], dtype=torch.float32, device=device)
        samples = posterior.sample((num_posterior_samples,), x=x_o)
        sample_array = _invert_target_transform(samples.detach().cpu().numpy(), target_transform)
        truth = np.asarray(targets[index], dtype=float)
        posterior_means.append(np.mean(sample_array, axis=0))
        posterior_stds.append(np.std(sample_array, axis=0))
        truth_values.append(truth)
        posterior_cdf_values.append(np.mean(sample_array <= truth[None, :], axis=0))
        for label, level in (("0.5", 0.5), ("0.8", 0.8), ("0.9", 0.9)):
            alpha = 0.5 * (1.0 - level)
            lower = np.quantile(sample_array, alpha, axis=0)
            upper = np.quantile(sample_array, 1.0 - alpha, axis=0)
            coverage_hits[label].append(((truth >= lower) & (truth <= upper)).astype(float))
        posterior_corr = _pairwise_correlation_matrix(sample_array)
        for first, second, pair_name in pair_names:
            pairwise_posterior_corrs[pair_name].append(float(posterior_corr[first, second]))
            pairwise_coverage_hits[f"{pair_name}@0.8"].append(
                _pairwise_mahalanobis_hit_rate(sample_array, truth, (first, second), 0.8)
            )
            pairwise_coverage_hits[f"{pair_name}@0.9"].append(
                _pairwise_mahalanobis_hit_rate(sample_array, truth, (first, second), 0.9)
            )

    truth_array = np.asarray(truth_values, dtype=float)
    mean_array = np.asarray(posterior_means, dtype=float)
    std_array = np.asarray(posterior_stds, dtype=float)
    cdf_array = np.asarray(posterior_cdf_values, dtype=float)
    residual = mean_array - truth_array
    empirical_error_corr = _pairwise_correlation_matrix(residual)
    pairwise_summary: dict[str, Any] = {}
    for first, second, pair_name in pair_names:
        posterior_corr_mean = float(np.mean(pairwise_posterior_corrs[pair_name]))
        error_corr_value = float(empirical_error_corr[first, second])
        pairwise_summary[pair_name] = {
            "posterior_corr_mean": posterior_corr_mean,
            "empirical_error_corr": error_corr_value,
            "corr_sign_match": float(np.sign(posterior_corr_mean) == np.sign(error_corr_value)),
            "coverage_80": float(np.mean(pairwise_coverage_hits[f"{pair_name}@0.8"])),
            "coverage_90": float(np.mean(pairwise_coverage_hits[f"{pair_name}@0.9"])),
        }

    return {
        "target_names": list(target_names),
        "posterior_mean_mae": np.mean(np.abs(residual), axis=0),
        "posterior_mean_rmse": np.sqrt(np.mean(np.square(residual), axis=0)),
        "posterior_mean_bias": np.mean(residual, axis=0),
        "posterior_std_mean": np.mean(std_array, axis=0),
        "empirical_coverage": {
            label: np.mean(np.asarray(values, dtype=float), axis=0) for label, values in coverage_hits.items()
        },
        "posterior_cdf_mean": np.mean(cdf_array, axis=0),
        "posterior_cdf_std": np.std(cdf_array, axis=0),
        "pairwise_joint_diagnostics": pairwise_summary,
        "truth": truth_array,
        "posterior_mean": mean_array,
        "posterior_std": std_array,
        "posterior_cdf_at_truth": cdf_array,
    }


def _coverage_selection_metrics(
    evaluation: dict[str, Any],
    *,
    target_names: tuple[str, ...],
    cdf_weight: float = 0.5,
    zscore_weight: float = 0.0,
) -> dict[str, float]:
    target_coverage = {"0.5": 0.5, "0.8": 0.8, "0.9": 0.9}
    coverage = evaluation["empirical_coverage"]
    one_d_abs_errors = [
        abs(float(value) - target_coverage[level])
        for level, values in coverage.items()
        for value in np.asarray(values, dtype=float).tolist()
    ]
    pairwise = evaluation["pairwise_joint_diagnostics"]
    pairwise_abs_errors = [
        abs(float(payload[f"coverage_{int(level * 100)}"]) - level)
        for payload in pairwise.values()
        for level in (0.8, 0.9)
    ]
    cdf_mean = np.asarray(evaluation["posterior_cdf_mean"], dtype=float)
    cdf_mean_abs_error = float(np.mean(np.abs(cdf_mean - 0.5)))
    truth = np.asarray(evaluation["truth"], dtype=float)
    posterior_mean = np.asarray(evaluation["posterior_mean"], dtype=float)
    posterior_std = np.asarray(evaluation["posterior_std"], dtype=float)
    abs_zscore = np.abs((posterior_mean - truth) / np.clip(posterior_std, 1.0e-12, None))
    zscore_mean_abs = float(np.mean(abs_zscore))
    zscore_q90 = float(np.quantile(abs_zscore.reshape(-1), 0.9))
    cdf_at_truth = np.asarray(evaluation["posterior_cdf_at_truth"], dtype=float)
    cdf_tail_deviation = np.abs(cdf_at_truth - 0.5)
    cdf_tail_q90 = float(np.quantile(cdf_tail_deviation.reshape(-1), 0.9))
    zscore_q90_by_target = np.quantile(abs_zscore, 0.9, axis=0)
    cdf_tail_q90_by_target = np.quantile(cdf_tail_deviation, 0.9, axis=0)
    zscore_bad_rate_by_target = np.mean(abs_zscore >= 1.5, axis=0)
    cdf_extreme_rate_by_target = np.mean(cdf_tail_deviation >= 0.45, axis=0)
    one_d_coverage_abs_error = float(np.mean(one_d_abs_errors)) if one_d_abs_errors else 0.0
    pairwise_coverage_abs_error = float(np.mean(pairwise_abs_errors)) if pairwise_abs_errors else 0.0
    posterior_std_mean = np.asarray(evaluation["posterior_std_mean"], dtype=float)
    mae = np.asarray(evaluation["posterior_mean_mae"], dtype=float)
    normalized_mae = float(np.mean(mae / np.clip(posterior_std_mean, 1.0e-12, None)))
    score = (
        1.0 * one_d_coverage_abs_error
        + 1.5 * pairwise_coverage_abs_error
        + float(cdf_weight) * cdf_mean_abs_error
        + float(zscore_weight) * zscore_mean_abs
        + 0.05 * normalized_mae
    )
    metrics = {
        "selection_score": score,
        "one_d_coverage_abs_error": one_d_coverage_abs_error,
        "pairwise_coverage_abs_error": pairwise_coverage_abs_error,
        "cdf_mean_abs_error": cdf_mean_abs_error,
        "zscore_mean_abs": zscore_mean_abs,
        "zscore_q90": zscore_q90,
        "cdf_tail_q90": cdf_tail_q90,
    }
    for index, target_name in enumerate(target_names):
        metrics[f"{target_name}_zscore_q90"] = float(zscore_q90_by_target[index])
        metrics[f"{target_name}_cdf_tail_q90"] = float(cdf_tail_q90_by_target[index])
        metrics[f"{target_name}_zscore_bad_rate"] = float(zscore_bad_rate_by_target[index])
        metrics[f"{target_name}_cdf_extreme_rate"] = float(cdf_extreme_rate_by_target[index])
    return metrics


def _regime_tail_score(metrics: dict[str, float]) -> float:
    required = (
        "phi_star_zscore_q90",
        "M_BH_max_zscore_q90",
        "b_BH_zscore_bad_rate",
        "beta_zscore_q90",
    )
    if any(key not in metrics for key in required):
        return float(metrics["selection_score"])
    head_mass_tail = max(float(metrics["phi_star_zscore_q90"]), float(metrics["M_BH_max_zscore_q90"]))
    head_cdf_tail = max(float(metrics["phi_star_cdf_tail_q90"]), float(metrics["M_BH_max_cdf_tail_q90"]))
    bh_bad_sample_penalty = (
        0.55 * float(metrics["b_BH_zscore_bad_rate"])
        + 0.45 * float(metrics["b_BH_cdf_extreme_rate"])
    )
    beta_tail = 0.5 * float(metrics["beta_zscore_q90"]) + 0.5 * float(metrics["beta_cdf_tail_q90"])
    return (
        0.10 * float(metrics["selection_score"])
        + 0.45 * head_mass_tail
        + 0.20 * head_cdf_tail
        + 0.22 * bh_bad_sample_penalty
        + 0.03 * beta_tail
    )


def _aggregate_selection_metrics(
    seed_runs: list[dict[str, Any]],
    *,
    variance_penalty: float,
    cdf_weight: float,
    zscore_weight: float,
    regime_metric_weight: float,
) -> dict[str, Any]:
    if not seed_runs:
        raise ValueError("Expected at least one evaluation to aggregate.")
    per_seed_metrics: list[dict[str, float]] = []
    per_seed_regime_metrics: list[dict[str, dict[str, float]]] = []
    for item in seed_runs:
        overall_metrics = _coverage_selection_metrics(
            item["calibration_eval"],
            target_names=tuple(str(name) for name in item["calibration_eval"]["target_names"]) if "target_names" in item["calibration_eval"] else (),
            cdf_weight=cdf_weight,
            zscore_weight=zscore_weight,
        )
        regime_metrics: dict[str, dict[str, float]] = {}
        regime_scores: list[float] = []
        regime_tail_scores: list[float] = []
        for regime_name, regime_eval in item.get("regime_evaluations", {}).items():
            regime_metric = _coverage_selection_metrics(
                regime_eval,
                target_names=tuple(str(name) for name in regime_eval["target_names"]) if "target_names" in regime_eval else (),
                cdf_weight=cdf_weight,
                zscore_weight=zscore_weight,
            )
            regime_metric["regime_tail_score"] = _regime_tail_score(regime_metric)
            regime_metrics[regime_name] = regime_metric
            regime_scores.append(float(regime_metric["selection_score"]))
            regime_tail_scores.append(float(regime_metric["regime_tail_score"]))
        metrics = dict(overall_metrics)
        metrics["regime_selection_score_mean"] = float(np.mean(regime_scores)) if regime_scores else 0.0
        metrics["regime_tail_score"] = float(np.max(regime_tail_scores)) if regime_tail_scores else 0.0
        metrics["selection_score"] = metrics["selection_score"] + float(regime_metric_weight) * metrics["regime_tail_score"]
        per_seed_metrics.append(metrics)
        per_seed_regime_metrics.append(regime_metrics)
    metric_names = tuple(per_seed_metrics[0].keys())
    aggregated = {
        f"{name}_mean": float(np.mean([metrics[name] for metrics in per_seed_metrics]))
        for name in metric_names
    }
    aggregated.update(
        {
            f"{name}_std": float(np.std([metrics[name] for metrics in per_seed_metrics]))
            for name in metric_names
        }
    )
    aggregated["selection_score"] = (
        aggregated["selection_score_mean"] + variance_penalty * aggregated["selection_score_std"]
    )
    aggregated["per_seed_metrics"] = per_seed_metrics
    aggregated["per_seed_regime_metrics"] = per_seed_regime_metrics
    return aggregated


def _select_regime_stratified_indices(
    candidate_indices: np.ndarray,
    bridge_summary: np.ndarray,
    *,
    max_evaluations: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    if candidate_indices.size == 0 or max_evaluations <= 0:
        return np.asarray([], dtype=int), {
            "enabled": True,
            "selected_count": 0,
            "high_anis_low_systematics_count": 0,
            "low_anis_high_systematics_count": 0,
            "fallback_count": 0,
        }

    if bridge_summary.ndim != 2 or bridge_summary.shape[1] < 5:
        selected = candidate_indices[:max_evaluations].astype(int)
        return selected, {
            "enabled": True,
            "selected_count": int(len(selected)),
            "high_anis_low_systematics_count": 0,
            "low_anis_high_systematics_count": 0,
            "fallback_count": int(len(selected)),
            "fallback_reason": "bridge_summary_unavailable",
        }

    regime_groups, regime_summary = _partition_regime_indices(candidate_indices, bridge_summary)
    high_anis_low_sys = regime_groups["high_anis_low_systematics"]
    low_anis_high_sys = regime_groups["low_anis_high_systematics"]

    selected: list[int] = []
    target_per_regime = max(1, max_evaluations // 2)
    for bucket in (high_anis_low_sys, low_anis_high_sys):
        for index in bucket[:target_per_regime]:
            value = int(index)
            if value not in selected:
                selected.append(value)

    if len(selected) < max_evaluations:
        for index in candidate_indices:
            value = int(index)
            if value not in selected:
                selected.append(value)
            if len(selected) >= max_evaluations:
                break

    selected_array = np.asarray(selected[:max_evaluations], dtype=int)
    return selected_array, {
        **regime_summary,
        "enabled": True,
        "selected_count": int(len(selected_array)),
        "high_anis_low_systematics_count": int(np.sum(np.isin(selected_array, high_anis_low_sys))),
        "low_anis_high_systematics_count": int(np.sum(np.isin(selected_array, low_anis_high_sys))),
        "fallback_count": int(
            len(selected_array)
            - np.sum(np.isin(selected_array, high_anis_low_sys))
            - np.sum(np.isin(selected_array, low_anis_high_sys))
        ),
    }


def _partition_regime_indices(
    candidate_indices: np.ndarray,
    bridge_summary: np.ndarray,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    if candidate_indices.size == 0 or bridge_summary.ndim != 2 or bridge_summary.shape[1] < 5:
        return {
            "high_anis_low_systematics": np.asarray([], dtype=int),
            "low_anis_high_systematics": np.asarray([], dtype=int),
        }, {
            "selected_count": int(candidate_indices.size),
            "high_anis_low_systematics_count": 0,
            "low_anis_high_systematics_count": 0,
            "anisotropy_threshold": 0.0,
            "systematics_threshold": 0.0,
        }

    anisotropy_strength = np.asarray(bridge_summary[candidate_indices, 2], dtype=float)
    systematics_strength = np.asarray(bridge_summary[candidate_indices, 4], dtype=float)
    anis_threshold = float(np.median(anisotropy_strength))
    sys_threshold = float(np.median(systematics_strength))
    high_anis_low_sys = candidate_indices[
        (anisotropy_strength >= anis_threshold) & (systematics_strength <= sys_threshold)
    ]
    low_anis_high_sys = candidate_indices[
        (anisotropy_strength < anis_threshold) & (systematics_strength > sys_threshold)
    ]
    return {
        "high_anis_low_systematics": np.asarray(high_anis_low_sys, dtype=int),
        "low_anis_high_systematics": np.asarray(low_anis_high_sys, dtype=int),
    }, {
        "selected_count": int(candidate_indices.size),
        "high_anis_low_systematics_count": int(len(high_anis_low_sys)),
        "low_anis_high_systematics_count": int(len(low_anis_high_sys)),
        "anisotropy_threshold": anis_threshold,
        "systematics_threshold": sys_threshold,
    }


def _artifact_metadata_from_config(config: SBI4DConfig) -> dict[str, Any]:
    return {
        "dataset_adapter_kind": config.dataset_adapter_kind,
        "global_feature_fields": list(config.global_feature_fields),
        "angular_conditioning_feature_fields": list(config.angular_conditioning_feature_fields),
        "systematics_feature_field": config.systematics_feature_field,
        "auxiliary_bridge_feature_field": config.auxiliary_bridge_feature_field,
        "bridge_summary_strategy": config.bridge_summary_strategy,
        "embedding_strategy": config.embedding_strategy,
        "target_names": list(config.target_names),
        "derived_target_context": config.derived_target_context,
        "encoder_checkpoint": config.encoder_checkpoint,
    }


def save_sbi_4d_posterior_artifact(
    path: str | Path,
    *,
    posterior: Any,
    preprocessing: dict[str, Any],
    target_transform: dict[str, np.ndarray | str],
    training_metadata: dict[str, Any],
) -> Path:
    artifact_path = Path(path)
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "posterior": posterior,
            "preprocessing": preprocessing,
            "target_transform": target_transform,
            "training_metadata": training_metadata,
        },
        artifact_path,
    )
    return artifact_path


def load_sbi_4d_posterior_artifact(path: str | Path, device: str = "cpu") -> dict[str, Any]:
    return torch.load(Path(path), map_location=torch.device(device), weights_only=False)


def evaluate_saved_sbi_4d_posterior(
    artifact_path: str | Path,
    *,
    dataset_path: str,
    device: str = "cpu",
    num_posterior_samples: int = 256,
    max_evaluations: int | None = None,
    seed: int = 2026,
) -> dict[str, Any]:
    artifact = load_sbi_4d_posterior_artifact(artifact_path, device=device)
    metadata = artifact["training_metadata"]["artifact_metadata"]
    config = SBI4DConfig(
        dataset_path=dataset_path,
        encoder_checkpoint=str(metadata["encoder_checkpoint"]),
        output_dir="",
        target_names=tuple(str(item) for item in metadata["target_names"]),
        dataset_adapter_kind=(str(metadata["dataset_adapter_kind"]) if metadata["dataset_adapter_kind"] is not None else None),
        derived_target_context=(
            {str(key): float(value) for key, value in metadata["derived_target_context"].items()}
            if metadata.get("derived_target_context") is not None
            else None
        ),
        global_feature_fields=tuple(str(item) for item in metadata["global_feature_fields"]),
        angular_conditioning_feature_fields=tuple(
            str(item) for item in metadata.get("angular_conditioning_feature_fields", ["systematics_observable_features", "cadence_summary"])
        ),
        systematics_feature_field=(
            str(metadata["systematics_feature_field"]) if metadata["systematics_feature_field"] is not None else None
        ),
        auxiliary_bridge_feature_field=(
            str(metadata["auxiliary_bridge_feature_field"]) if metadata.get("auxiliary_bridge_feature_field") is not None else None
        ),
        bridge_summary_strategy=str(metadata["bridge_summary_strategy"]),
        embedding_strategy=str(metadata["embedding_strategy"]),
        seed=seed,
        device=device,
        num_posterior_samples=num_posterior_samples,
        limit_samples=max_evaluations,
    )
    base_embeddings, targets, component_groups, conditional_summary, systematics_summary, bridge_summary, auxiliary_bridge_summary, _ = _build_embedding_blocks(config)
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
    indices = np.arange(embeddings.shape[0], dtype=int)
    if max_evaluations is not None:
        indices = indices[:max_evaluations]
    evaluation = _evaluate_posterior(
        artifact["posterior"],
        embeddings,
        targets,
        indices,
        target_transform=artifact["target_transform"],
        num_posterior_samples=num_posterior_samples,
        device=torch.device(device),
        target_names=tuple(str(item) for item in metadata["target_names"]),
    )
    return {
        "artifact_path": str(Path(artifact_path)),
        "dataset_path": dataset_path,
        "target_names": list(metadata["target_names"]),
        "n_evaluated": int(len(indices)),
        "results": {
            "posterior_mean_mae": evaluation["posterior_mean_mae"],
            "posterior_mean_rmse": evaluation["posterior_mean_rmse"],
            "posterior_mean_bias": evaluation["posterior_mean_bias"],
            "posterior_std_mean": evaluation["posterior_std_mean"],
            "empirical_coverage": evaluation["empirical_coverage"],
            "posterior_cdf_mean": evaluation["posterior_cdf_mean"],
            "posterior_cdf_std": evaluation["posterior_cdf_std"],
            "pairwise_joint_diagnostics": evaluation["pairwise_joint_diagnostics"],
        },
        "posterior_examples": {
            "truth": evaluation["truth"],
            "posterior_mean": evaluation["posterior_mean"],
            "posterior_std": evaluation["posterior_std"],
            "posterior_cdf_at_truth": evaluation["posterior_cdf_at_truth"],
        },
    }


def run_sbi_4d(config: SBI4DConfig) -> dict[str, Any]:
    device = torch.device(config.device)

    base_embeddings, targets, component_groups, conditional_summary, systematics_summary, bridge_summary, auxiliary_bridge_summary, block_slices = _build_embedding_blocks(config)
    split_indices = make_reproducible_split_indices(
        base_embeddings.shape[0],
        train_fraction=config.train_fraction,
        val_fraction=max(0.0, 1.0 - config.train_fraction - config.test_fraction),
        seed=config.seed,
        shuffle=True,
    )
    train_idx = split_indices["train"]
    calibration_pool_idx = split_indices.get("val", np.asarray([], dtype=int))
    test_idx = split_indices["test"][: config.max_test_evaluations]

    embedding_standardizer = _fit_standardizer(base_embeddings, train_idx)
    conditional_standardizer = (
        _fit_standardizer(conditional_summary, train_idx)
        if conditional_summary is not None and conditional_summary.shape[1] > 0
        else None
    )
    systematics_standardizer = (
        _fit_standardizer(systematics_summary, train_idx)
        if systematics_summary is not None and systematics_summary.shape[1] > 0
        else None
    )
    bridge_standardizer = (
        _fit_standardizer(bridge_summary, train_idx)
        if bridge_summary is not None and bridge_summary.shape[1] > 0
        else None
    )
    auxiliary_bridge_standardizer = (
        _fit_standardizer(auxiliary_bridge_summary, train_idx)
        if auxiliary_bridge_summary is not None and auxiliary_bridge_summary.shape[1] > 0
        else None
    )
    if config.selection_regime_stratified:
        calibration_idx, calibration_regime_summary = _select_regime_stratified_indices(
            calibration_pool_idx,
            bridge_summary,
            max_evaluations=config.selection_max_evaluations,
        )
    else:
        calibration_idx = calibration_pool_idx[: config.selection_max_evaluations]
        calibration_regime_summary = {
            "enabled": False,
            "selected_count": int(len(calibration_idx)),
        }
    calibration_regime_groups, calibration_regime_partition = _partition_regime_indices(calibration_idx, bridge_summary)
    calibration_regime_summary = {
        **calibration_regime_summary,
        **calibration_regime_partition,
        "partition": calibration_regime_partition,
    }
    embeddings = _assemble_embedding_matrix(
        base_embeddings,
        component_groups=component_groups,
        embedding_standardizer=embedding_standardizer,
        bridge_summary_strategy=config.bridge_summary_strategy,
        conditional_summary=conditional_summary,
        conditional_standardizer=conditional_standardizer,
        systematics_summary=systematics_summary,
        systematics_standardizer=systematics_standardizer,
        bridge_summary=bridge_summary,
        bridge_standardizer=bridge_standardizer,
        auxiliary_bridge_summary=auxiliary_bridge_summary,
        auxiliary_bridge_standardizer=auxiliary_bridge_standardizer,
    )

    candidate_results: list[dict[str, Any]] = []
    candidates = _candidate_grid(config)
    best_candidate: dict[str, Any] | None = None
    best_posterior: Any = None
    best_target_transform: dict[str, np.ndarray | str] | None = None
    selection_seed_count = max(1, int(config.selection_num_seeds))

    for candidate_index, candidate in enumerate(candidates):
        target_transform = _fit_target_transform(targets[train_idx], candidate["target_transform"])
        transformed_targets = _apply_target_transform(targets, target_transform)
        theta_train = torch.as_tensor(transformed_targets[train_idx], dtype=torch.float32, device=device)
        x_train = torch.as_tensor(embeddings[train_idx], dtype=torch.float32, device=device)

        theta_min = torch.min(theta_train, dim=0).values
        theta_max = torch.max(theta_train, dim=0).values
        padding = 0.05 * torch.clamp(theta_max - theta_min, min=1.0e-6)
        prior = BoxUniform(low=theta_min - padding, high=theta_max + padding)

        selection_indices = calibration_idx if calibration_idx.size > 0 else test_idx
        seed_runs: list[dict[str, Any]] = []
        for seed_offset in range(selection_seed_count):
            seed_value = int(config.seed + seed_offset * config.selection_seed_stride)
            torch.manual_seed(seed_value)
            np.random.seed(seed_value)
            density_estimator_build_fn = posterior_nn(
                model="maf",
                hidden_features=candidate["posterior_hidden_features"],
                num_transforms=candidate["posterior_num_transforms"],
            )
            inference = SNPE(prior=prior, density_estimator=density_estimator_build_fn, device=config.device)
            density_estimator = inference.append_simulations(theta_train, x_train).train(
                max_num_epochs=candidate["max_num_epochs"],
                training_batch_size=candidate["training_batch_size"],
                validation_fraction=config.posterior_validation_fraction,
                stop_after_epochs=config.posterior_stop_after_epochs,
                show_train_summary=False,
            )
            posterior = inference.build_posterior(density_estimator)
            training_summary = dict(getattr(inference, "summary", {}))
            calibration_eval = _evaluate_posterior(
                posterior,
                embeddings,
                targets,
                selection_indices,
                target_transform=target_transform,
                num_posterior_samples=config.num_posterior_samples,
                device=device,
                target_names=config.target_names,
            )
            regime_evaluations: dict[str, dict[str, Any]] = {}
            if config.selection_regime_metric_weight > 0.0:
                for regime_name, regime_indices in calibration_regime_groups.items():
                    if regime_indices.size == 0:
                        continue
                    regime_evaluations[regime_name] = _evaluate_posterior(
                        posterior,
                        embeddings,
                        targets,
                        regime_indices,
                        target_transform=target_transform,
                        num_posterior_samples=config.num_posterior_samples,
                        device=device,
                        target_names=config.target_names,
                    )
            seed_run = {
                "seed": seed_value,
                "posterior": posterior,
                "posterior_training": training_summary,
                "calibration_eval": calibration_eval,
                "regime_evaluations": regime_evaluations,
            }
            seed_runs.append(seed_run)
        if not seed_runs:
            raise RuntimeError("Posterior multi-seed selection produced no trained posterior.")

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
        candidate_result = {
            "candidate_index": candidate_index,
            "hyperparameters": candidate,
            "posterior_training": {
                "selection_num_seeds": selection_seed_count,
                "selection_seed_stride": int(config.selection_seed_stride),
                "selection_cdf_weight": float(config.selection_cdf_weight),
                "selection_zscore_weight": float(config.selection_zscore_weight),
                "selection_regime_metric_weight": float(config.selection_regime_metric_weight),
                "selection_regime_summary": calibration_regime_summary,
                "seed_runs": [
                    {
                        "seed": int(item["seed"]),
                        "posterior_training": item["posterior_training"],
                        "regime_evaluation_keys": sorted(item.get("regime_evaluations", {}).keys()),
                    }
                    for item in seed_runs
                ],
                "selected_seed": int(selected_seed_run["seed"]),
                "selected_density_training_summary": selected_seed_run["posterior_training"],
            },
            "selection_metrics": selection_metrics,
            "calibration_results": {
                "mean_over_seeds": {
                    "posterior_mean_mae": np.mean(
                        [np.asarray(item["calibration_eval"]["posterior_mean_mae"], dtype=float) for item in seed_runs],
                        axis=0,
                    ),
                    "posterior_mean_rmse": np.mean(
                        [np.asarray(item["calibration_eval"]["posterior_mean_rmse"], dtype=float) for item in seed_runs],
                        axis=0,
                    ),
                    "posterior_std_mean": np.mean(
                        [np.asarray(item["calibration_eval"]["posterior_std_mean"], dtype=float) for item in seed_runs],
                        axis=0,
                    ),
                    "empirical_coverage": {
                        level: np.mean(
                            [np.asarray(item["calibration_eval"]["empirical_coverage"][level], dtype=float) for item in seed_runs],
                            axis=0,
                        )
                        for level in ("0.5", "0.8", "0.9")
                    },
                },
                "selected_seed": selected_seed_run["calibration_eval"],
            },
        }
        candidate_results.append(candidate_result)
        if best_candidate is None or selection_metrics["selection_score"] < best_candidate["selection_metrics"]["selection_score"]:
            best_candidate = candidate_result
            best_posterior = selected_seed_run["posterior"]
            best_target_transform = target_transform

    if best_candidate is None or best_posterior is None or best_target_transform is None:
        raise RuntimeError("Posterior candidate selection produced no valid result.")

    test_eval = _evaluate_posterior(
        best_posterior,
        embeddings,
        targets,
        test_idx,
        target_transform=best_target_transform,
        num_posterior_samples=config.num_posterior_samples,
        device=device,
        target_names=config.target_names,
    )

    preprocessing = {
        "embedding_standardizer": embedding_standardizer,
        "conditional_standardizer": conditional_standardizer,
        "systematics_standardizer": systematics_standardizer,
        "bridge_standardizer": bridge_standardizer,
        "auxiliary_bridge_standardizer": auxiliary_bridge_standardizer,
    }

    return {
        "task": "encoder_based_4d_sbi",
        "encoder_checkpoint": config.encoder_checkpoint,
        "dataset_path": config.dataset_path,
        "target_names": list(config.target_names),
        "embedding_strategy": config.embedding_strategy,
        "embedding_component_groups": component_groups,
        "training": {
            "seed": config.seed,
            "train_fraction": config.train_fraction,
            "test_fraction": config.test_fraction,
            "limit_samples": config.limit_samples,
            "max_num_epochs": config.max_num_epochs,
            "training_batch_size": config.training_batch_size,
            "posterior_hidden_features": config.posterior_hidden_features,
            "posterior_num_transforms": config.posterior_num_transforms,
            "target_transform": config.target_transform,
            "posterior_validation_fraction": config.posterior_validation_fraction,
            "posterior_stop_after_epochs": config.posterior_stop_after_epochs,
            "bridge_summary_strategy": config.bridge_summary_strategy,
            "num_posterior_samples": config.num_posterior_samples,
            "n_train": int(len(train_idx)),
            "n_calibration_evaluated": int(len(calibration_idx if calibration_idx.size > 0 else test_idx)),
            "n_test_evaluated": int(len(test_idx)),
        },
        "posterior_training": {
            "selection_strategy": "held_out_coverage",
            "selection_split": "val" if calibration_idx.size > 0 else "test_fallback",
            "selection_num_seeds": selection_seed_count,
            "selection_seed_stride": int(config.selection_seed_stride),
            "selection_variance_penalty": float(config.selection_variance_penalty),
            "selection_cdf_weight": float(config.selection_cdf_weight),
            "selection_zscore_weight": float(config.selection_zscore_weight),
            "selection_regime_metric_weight": float(config.selection_regime_metric_weight),
            "selection_regime_stratified": bool(config.selection_regime_stratified),
            "selection_regime_summary": calibration_regime_summary,
            "candidate_results": candidate_results,
            "selected_candidate_index": int(best_candidate["candidate_index"]),
            "selected_hyperparameters": best_candidate["hyperparameters"],
            "selected_selection_metrics": best_candidate["selection_metrics"],
            "selected_density_training_summary": best_candidate["posterior_training"]["selected_density_training_summary"],
        },
        "posterior_artifact": {
            "preprocessing": preprocessing,
            "target_transform": best_target_transform,
            "training_metadata": {
                "artifact_metadata": _artifact_metadata_from_config(config),
                "selected_candidate_index": int(best_candidate["candidate_index"]),
                "selected_hyperparameters": best_candidate["hyperparameters"],
            },
            "posterior": best_posterior,
        },
        "results": {
            "posterior_mean_mae": test_eval["posterior_mean_mae"],
            "posterior_mean_rmse": test_eval["posterior_mean_rmse"],
            "posterior_mean_bias": test_eval["posterior_mean_bias"],
            "posterior_std_mean": test_eval["posterior_std_mean"],
            "empirical_coverage": test_eval["empirical_coverage"],
            "posterior_cdf_mean": test_eval["posterior_cdf_mean"],
            "posterior_cdf_std": test_eval["posterior_cdf_std"],
            "pairwise_joint_diagnostics": test_eval["pairwise_joint_diagnostics"],
        },
        "posterior_examples": {
            "truth": test_eval["truth"],
            "posterior_mean": test_eval["posterior_mean"],
            "posterior_std": test_eval["posterior_std"],
            "posterior_cdf_at_truth": test_eval["posterior_cdf_at_truth"],
        },
    }


def save_sbi_4d_outputs(result: dict[str, Any], config: SBI4DConfig) -> dict[str, Path]:
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    artifact_payload = result.pop("posterior_artifact", None)
    artifact_path = None
    if artifact_payload is not None:
        artifact_path = save_sbi_4d_posterior_artifact(
            output_dir / config.posterior_artifact_filename,
            posterior=artifact_payload["posterior"],
            preprocessing=artifact_payload["preprocessing"],
            target_transform=artifact_payload["target_transform"],
            training_metadata=artifact_payload["training_metadata"],
        )
        result.setdefault("artifacts", {})
        result["artifacts"]["posterior_artifact_path"] = str(artifact_path)
    json_path = write_output(result, str(output_dir), config.output_filename)
    summary_path = output_dir / config.summary_filename
    mae = result["results"]["posterior_mean_mae"]
    rmse = result["results"]["posterior_mean_rmse"]
    std = result["results"]["posterior_std_mean"]
    coverage = result["results"]["empirical_coverage"]
    pairwise = result["results"].get("pairwise_joint_diagnostics", {})
    target_names = result["target_names"]

    lines = [
        f"# {len(target_names)}D SBI summary",
        "",
        f"- targets: {', '.join(target_names)}",
        f"- n_train: {result['training']['n_train']}",
        f"- n_calibration_evaluated: {result['training']['n_calibration_evaluated']}",
        f"- n_test_evaluated: {result['training']['n_test_evaluated']}",
        f"- selected_candidate_index: {result['posterior_training']['selected_candidate_index']}",
        f"- selected_target_transform: {result['posterior_training']['selected_hyperparameters']['target_transform']}",
        f"- selected_max_num_epochs: {result['posterior_training']['selected_hyperparameters']['max_num_epochs']}",
        f"- selected_training_batch_size: {result['posterior_training']['selected_hyperparameters']['training_batch_size']}",
        f"- selected_hidden_features: {result['posterior_training']['selected_hyperparameters']['posterior_hidden_features']}",
        f"- selected_num_transforms: {result['posterior_training']['selected_hyperparameters']['posterior_num_transforms']}",
        f"- selection_score: {result['posterior_training']['selected_selection_metrics']['selection_score']:.6e}",
        f"- selection_cdf_weight: {result['posterior_training']['selection_cdf_weight']:.3f}",
        f"- selection_zscore_weight: {result['posterior_training']['selection_zscore_weight']:.3f}",
        f"- selection_regime_metric_weight: {result['posterior_training']['selection_regime_metric_weight']:.3f}",
        f"- selection_regime_stratified: {int(result['posterior_training']['selection_regime_stratified'])}",
        f"- selected_cdf_mean_abs_error: {result['posterior_training']['selected_selection_metrics']['cdf_mean_abs_error_mean']:.6e}",
        f"- selected_zscore_mean_abs: {result['posterior_training']['selected_selection_metrics']['zscore_mean_abs_mean']:.6e}",
        f"- selected_regime_selection_score: {result['posterior_training']['selected_selection_metrics'].get('regime_selection_score_mean_mean', 0.0):.6e}",
        f"- selected_regime_tail_score: {result['posterior_training']['selected_selection_metrics'].get('regime_tail_score_mean', 0.0):.6e}",
        f"- selection_split: {result['posterior_training']['selection_split']}",
        f"- posterior_artifact_path: {result.get('artifacts', {}).get('posterior_artifact_path', 'not_saved')}",
        "",
    ]
    regime_summary = result["posterior_training"].get("selection_regime_summary", {})
    if regime_summary:
        lines.extend(
            [
                "## Selection Regime Summary",
                "",
                f"- selected_count: {regime_summary.get('selected_count', 0)}",
                f"- high_anis_low_systematics_count: {regime_summary.get('high_anis_low_systematics_count', 0)}",
                f"- low_anis_high_systematics_count: {regime_summary.get('low_anis_high_systematics_count', 0)}",
                f"- fallback_count: {regime_summary.get('fallback_count', 0)}",
                "",
            ]
        )
    for index, target_name in enumerate(target_names):
        lines.extend(
            [
                f"## {target_name}",
                "",
                f"- posterior_mean_mae: {mae[index]:.6e}",
                f"- posterior_mean_rmse: {rmse[index]:.6e}",
                f"- posterior_std_mean: {std[index]:.6e}",
                f"- coverage_50: {coverage['0.5'][index]:.3f}",
                f"- coverage_80: {coverage['0.8'][index]:.3f}",
                f"- coverage_90: {coverage['0.9'][index]:.3f}",
                "",
            ]
        )
    if pairwise:
        lines.extend(["## Pairwise diagnostics", ""])
        for pair_name, payload in pairwise.items():
            lines.extend(
                [
                    f"### {pair_name}",
                    "",
                    f"- posterior_corr_mean: {payload['posterior_corr_mean']:.3f}",
                    f"- empirical_error_corr: {payload['empirical_error_corr']:.3f}",
                    f"- corr_sign_match: {int(payload['corr_sign_match'])}",
                    f"- joint_coverage_80: {payload['coverage_80']:.3f}",
                    f"- joint_coverage_90: {payload['coverage_90']:.3f}",
                    "",
                ]
            )
    summary_path.write_text("\n".join(lines), encoding="utf-8")
    payload = {"result_json_path": json_path, "summary_markdown_path": summary_path}
    if artifact_path is not None:
        payload["posterior_artifact_path"] = artifact_path
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run encoder-based SBI with SNPE on PTA embeddings.")
    parser.add_argument("--config", required=True)
    args = parser.parse_args(argv)
    config = load_sbi_4d_config(args.config)
    result = run_sbi_4d(config)
    output_paths = save_sbi_4d_outputs(result, config)
    print(json.dumps({key: str(value) for key, value in output_paths.items()}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
