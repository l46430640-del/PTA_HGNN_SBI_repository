from __future__ import annotations

from dataclasses import dataclass
import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler
import yaml

from .benchmark_dataset import build_benchmark_splits, load_hgnn_v1_benchmark_dataset, make_reproducible_split_indices
from .hgnn_data_adapter import adapt_residual_v1_formal_dataset
from .hgnn_model import HGNNBatch, HGNNRegressor
from .io import write_output


@dataclass(frozen=True)
class HGNNTrainConfig:
    dataset_path: str
    output_dir: str
    seed: int = 2026
    dataset_adapter_kind: str | None = None
    derived_target_context: dict[str, float] | None = None
    pair_feature_field: str = "total_cross_power_pairs"
    background_pair_feature_field: str = "background_cross_power_pairs"
    angular_pair_feature_field: str = "angular_pair_features"
    angular_mode_feature_field: str = "angular_mode_features"
    directional_mode_feature_field: str = "directional_mode_features"
    anisotropy_feature_field: str = "anisotropy_contrast_per_frequency"
    residual_node_feature_field: str = "residual_node_features"
    residual_native_series_field: str = "residual_native_series"
    static_edge_feature_fields: tuple[str, ...] = ("hd_template_pairs", "edge_separation_deg", "edge_midpoint_direction")
    global_feature_fields: tuple[str, ...] = (
        "split_foreground_power_total",
        "split_background_power_total",
        "split_foreground_fourth_total",
        "total_residual_rms_per_pulsar",
        "cadence_summary",
    )
    angular_conditioning_feature_fields: tuple[str, ...] = ()
    angular_conditioning_mode: str = "none"
    target_names: tuple[str, ...] = ("phi_star", "M_BH_max", "beta", "b_BH")
    train_fraction: float = 0.7
    val_fraction: float = 0.1
    shuffle: bool = True
    batch_size: int = 256
    regime_balanced_batches: bool = False
    sampling_weight_asset_path: str | None = None
    max_epochs: int = 20
    learning_rate: float = 1.0e-3
    weight_decay: float = 1.0e-4
    hidden_dim: int = 64
    num_message_passing_steps: int = 2
    limit_samples: int | None = None
    device: str = "cpu"
    output_filename: str = "hgnn_training_results.json"
    summary_filename: str = "hgnn_training_summary.md"


def _load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle) or {}
    if not isinstance(payload, dict):
        raise ValueError("HGNN training config YAML top level must be a mapping.")
    return payload


def _coerce_sequence(value: Any, label: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        return (value,)
    if not isinstance(value, list):
        raise ValueError(f"'{label}' must be a string or list of strings.")
    result: list[str] = []
    for index, item in enumerate(value):
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"'{label}[{index}]' must be a non-empty string.")
        result.append(item.strip())
    return tuple(result)


def load_hgnn_train_config(path: str | Path) -> HGNNTrainConfig:
    raw = _load_yaml(path)
    adapter = raw.get("dataset_adapter") or {}
    split = raw.get("split") or {}
    model = raw.get("model") or {}
    optimization = raw.get("optimization") or {}
    output = raw.get("output") or {}
    angular_conditioning = raw.get("angular_conditioning") or {}

    dataset_path = str(raw.get("dataset_path", "")).strip()
    output_dir = str(output.get("directory", "")).strip()
    if not dataset_path:
        raise ValueError("'dataset_path' must be a non-empty string.")
    if not output_dir:
        raise ValueError("'output.directory' must be a non-empty string.")

    adapter_kind = adapter.get("kind")
    if adapter_kind is not None:
        adapter_kind = str(adapter_kind).strip()
    derived_target_context = raw.get("derived_target_context")
    if derived_target_context is not None:
        if not isinstance(derived_target_context, dict):
            raise ValueError("'derived_target_context' must be a mapping.")
        derived_target_context = {str(key): float(value) for key, value in derived_target_context.items()}
    angular_conditioning_mode = (
        str(angular_conditioning.get("mode", model.get("angular_conditioning_mode", "none"))).strip() or "none"
    )
    default_conditioning_fields: list[str] = []
    if angular_conditioning_mode != "none":
        default_conditioning_fields = ["systematics_observable_features", "cadence_summary"]

    return HGNNTrainConfig(
        dataset_path=dataset_path,
        output_dir=output_dir,
        seed=int(raw.get("seed", 2026)),
        dataset_adapter_kind=adapter_kind,
        derived_target_context=derived_target_context,
        pair_feature_field=str(raw.get("pair_feature_field", "total_cross_power_pairs")).strip(),
        background_pair_feature_field=str(raw.get("background_pair_feature_field", "background_cross_power_pairs")).strip(),
        angular_pair_feature_field=str(raw.get("angular_pair_feature_field", "angular_pair_features")).strip(),
        angular_mode_feature_field=str(raw.get("angular_mode_feature_field", "angular_mode_features")).strip(),
        directional_mode_feature_field=str(raw.get("directional_mode_feature_field", "directional_mode_features")).strip(),
        anisotropy_feature_field=str(raw.get("anisotropy_feature_field", "anisotropy_contrast_per_frequency")).strip(),
        residual_node_feature_field=str(raw.get("residual_node_feature_field", "residual_node_features")).strip(),
        residual_native_series_field=str(raw.get("residual_native_series_field", "residual_native_series")).strip(),
        static_edge_feature_fields=_coerce_sequence(
            raw.get("static_edge_feature_fields", ["hd_template_pairs", "edge_separation_deg", "edge_midpoint_direction"]),
            "static_edge_feature_fields",
        ),
        global_feature_fields=_coerce_sequence(
            raw.get(
                "global_feature_fields",
                [
                    "split_foreground_power_total",
                    "split_background_power_total",
                    "split_foreground_fourth_total",
                    "total_residual_rms_per_pulsar",
                    "cadence_summary",
                ],
            ),
            "global_feature_fields",
        ),
        angular_conditioning_feature_fields=_coerce_sequence(
            angular_conditioning.get("feature_fields", default_conditioning_fields),
            "angular_conditioning.feature_fields",
        ),
        angular_conditioning_mode=angular_conditioning_mode,
        target_names=_coerce_sequence(
            raw.get("target_names", ["phi_star", "M_BH_max", "beta", "b_BH"]),
            "target_names",
        ),
        train_fraction=float(split.get("train_fraction", 0.7)),
        val_fraction=float(split.get("val_fraction", 0.1)),
        shuffle=bool(split.get("shuffle", True)),
        batch_size=int(optimization.get("batch_size", 256)),
        regime_balanced_batches=bool(optimization.get("regime_balanced_batches", raw.get("regime_balanced_batches", False))),
        sampling_weight_asset_path=(
            str(raw.get("sampling_weight_asset_path", "")).strip() or None
        ),
        max_epochs=int(optimization.get("max_epochs", 20)),
        learning_rate=float(optimization.get("learning_rate", 1.0e-3)),
        weight_decay=float(optimization.get("weight_decay", 1.0e-4)),
        hidden_dim=int(model.get("hidden_dim", 64)),
        num_message_passing_steps=int(model.get("num_message_passing_steps", 2)),
        limit_samples=int(raw["limit_samples"]) if raw.get("limit_samples") is not None else None,
        device=str(raw.get("device", "cpu")).strip() or "cpu",
        output_filename=str(output.get("filename", "hgnn_training_results.json")).strip() or "hgnn_training_results.json",
        summary_filename=str(output.get("summary_filename", "hgnn_training_summary.md")).strip() or "hgnn_training_summary.md",
    )


def _fit_standardization(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = np.mean(values, axis=0)
    scale = np.std(values, axis=0)
    scale = np.where(scale > 0.0, scale, 1.0)
    return mean, scale


def _apply_standardization(values: np.ndarray, mean: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return (values - mean) / scale


def _invert_standardization(values: np.ndarray, mean: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return values * scale + mean


def _is_prepared_benchmark_dataset(path: str | Path) -> bool:
    candidate = Path(path)
    return candidate.is_file() and candidate.name == "adapted_benchmark_dataset.npz"


def _prepare_dataset(config: HGNNTrainConfig) -> tuple[Any, dict[str, Any]]:
    dataset_path = config.dataset_path
    dataset_index_path: Path | None = None
    if config.dataset_adapter_kind == "residual_v1_formal" and not _is_prepared_benchmark_dataset(config.dataset_path):
        adapted_paths = adapt_residual_v1_formal_dataset(
            config.dataset_path,
            Path(config.output_dir) / "adapted_dataset",
        )
        dataset_path = str(adapted_paths["dataset_path"])
        dataset_index_path = adapted_paths["dataset_index_path"]
    elif _is_prepared_benchmark_dataset(config.dataset_path):
        candidate_index_path = Path(config.dataset_path).with_name("adapted_benchmark_dataset_index.json")
        if candidate_index_path.exists():
            dataset_index_path = candidate_index_path

    dataset = load_hgnn_v1_benchmark_dataset(
        dataset_path,
        feature_field=config.pair_feature_field,
        target_names=config.target_names,
        auxiliary_fields=(),
        dataset_index_path=dataset_index_path,
        derived_target_context=config.derived_target_context,
    )
    return dataset, {
        "dataset_path": dataset.dataset_path,
        "dataset_index_path": dataset.dataset_index_path,
        "dataset_adapter_kind": config.dataset_adapter_kind,
    }


def _build_tensor_arrays(dataset: Any, config: HGNNTrainConfig) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    if "node_features" not in dataset.raw_arrays or "edge_index" not in dataset.raw_arrays:
        raise KeyError("Dataset must provide 'node_features' and 'edge_index' for HGNN training.")

    pair_features = np.asarray(dataset.raw_arrays[config.pair_feature_field], dtype=float)
    if pair_features.ndim == 2:
        pair_features = pair_features[..., None]
    if pair_features.ndim != 3:
        raise ValueError(f"Pair feature field must resolve to shape [sample, edge, feature], got {pair_features.shape}")
    background_pair_features = np.asarray(dataset.raw_arrays[config.background_pair_feature_field], dtype=float)
    if background_pair_features.ndim == 2:
        background_pair_features = background_pair_features[..., None]
    if background_pair_features.ndim != 3:
        raise ValueError(
            f"Background pair feature field must resolve to shape [sample, edge, feature], got {background_pair_features.shape}"
        )
    angular_pair_features = np.asarray(dataset.raw_arrays[config.angular_pair_feature_field], dtype=float)
    if angular_pair_features.ndim == 2:
        angular_pair_features = angular_pair_features[..., None]
    if angular_pair_features.ndim != 3:
        raise ValueError(
            f"Angular pair feature field must resolve to shape [sample, edge, feature], got {angular_pair_features.shape}"
        )
    angular_mode_features = np.asarray(dataset.raw_arrays[config.angular_mode_feature_field], dtype=float)
    if angular_mode_features.ndim != 3:
        raise ValueError(
            f"Angular mode feature field must resolve to shape [sample, frequency, feature], got {angular_mode_features.shape}"
        )
    directional_mode_features = np.asarray(dataset.raw_arrays[config.directional_mode_feature_field], dtype=float)
    if directional_mode_features.ndim != 3:
        raise ValueError(
            f"Directional mode feature field must resolve to shape [sample, frequency, feature], got {directional_mode_features.shape}"
        )
    anisotropy_features = np.asarray(dataset.raw_arrays[config.anisotropy_feature_field], dtype=float).reshape(pair_features.shape[0], -1)
    edge_feature_blocks = []
    for field_name in config.static_edge_feature_fields:
        block = np.asarray(dataset.raw_arrays[field_name], dtype=float)
        if block.ndim == 1:
            block = np.broadcast_to(block.reshape(1, block.shape[0], 1), (pair_features.shape[0], block.shape[0], 1)).copy()
        elif block.ndim == 2 and block.shape[0] != pair_features.shape[0]:
            block = np.broadcast_to(block.reshape(1, block.shape[0], block.shape[1]), (pair_features.shape[0],) + block.shape).copy()
        elif block.ndim == 2 and block.shape[0] == pair_features.shape[0]:
            block = block.reshape(block.shape[0], block.shape[1], 1)
        elif block.ndim != 3:
            raise ValueError(f"Unsupported static edge feature shape for '{field_name}': {block.shape}")
        edge_feature_blocks.append(block)
    edge_features = np.concatenate(
        [block.reshape(pair_features.shape[0], block.shape[1], -1) for block in edge_feature_blocks],
        axis=-1,
    )
    global_feature_blocks = []
    for field_name in config.global_feature_fields:
        block = np.asarray(dataset.raw_arrays[field_name], dtype=float)
        global_feature_blocks.append(block.reshape(block.shape[0], -1))
    global_features = np.concatenate(global_feature_blocks, axis=1) if global_feature_blocks else np.zeros((pair_features.shape[0], 0), dtype=float)
    angular_conditioning_blocks = []
    for field_name in config.angular_conditioning_feature_fields:
        block = np.asarray(dataset.raw_arrays[field_name], dtype=float)
        angular_conditioning_blocks.append(block.reshape(block.shape[0], -1))
    angular_conditioning_features = (
        np.concatenate(angular_conditioning_blocks, axis=1)
        if angular_conditioning_blocks
        else np.zeros((pair_features.shape[0], 0), dtype=float)
    )
    node_features = np.asarray(dataset.raw_arrays["node_features"], dtype=float)
    node_features = np.broadcast_to(node_features, (pair_features.shape[0],) + node_features.shape).copy()
    residual_node_features = np.asarray(dataset.raw_arrays[config.residual_node_feature_field], dtype=float)
    if residual_node_features.ndim != 3:
        raise ValueError(
            f"Residual node feature field must resolve to shape [sample, node, feature], got {residual_node_features.shape}"
        )
    residual_native_series = np.asarray(dataset.raw_arrays[config.residual_native_series_field], dtype=float)
    if residual_native_series.ndim == 3:
        residual_native_series = residual_native_series[..., None]
    if residual_native_series.ndim != 4:
        raise ValueError(
            f"Residual native field must resolve to shape [sample, node, sequence, channel], got {residual_native_series.shape}"
        )
    targets = np.asarray(dataset.target_matrix, dtype=float)

    if config.limit_samples is not None:
        limit = min(config.limit_samples, pair_features.shape[0])
        pair_features = pair_features[:limit]
        background_pair_features = background_pair_features[:limit]
        angular_pair_features = angular_pair_features[:limit]
        angular_mode_features = angular_mode_features[:limit]
        directional_mode_features = directional_mode_features[:limit]
        anisotropy_features = anisotropy_features[:limit]
        edge_features = edge_features[:limit]
        global_features = global_features[:limit]
        angular_conditioning_features = angular_conditioning_features[:limit]
        node_features = node_features[:limit]
        residual_node_features = residual_node_features[:limit]
        residual_native_series = residual_native_series[:limit]
        targets = targets[:limit]
        split_indices = make_reproducible_split_indices(
            limit,
            train_fraction=config.train_fraction,
            val_fraction=config.val_fraction,
            seed=config.seed,
            shuffle=config.shuffle,
        )
        splits = {name: dataset.subset(indices, name=name) for name, indices in split_indices.items()}
    else:
        splits = build_benchmark_splits(
            dataset,
            train_fraction=config.train_fraction,
            val_fraction=config.val_fraction,
            seed=config.seed,
            shuffle=config.shuffle,
        )
    arrays = {
        "pair_features": pair_features,
        "background_pair_features": background_pair_features,
        "angular_pair_features": angular_pair_features,
        "angular_mode_features": angular_mode_features,
        "directional_mode_features": directional_mode_features,
        "anisotropy_features": anisotropy_features,
        "edge_features": edge_features,
        "global_features": global_features,
        "angular_conditioning_features": angular_conditioning_features,
        "node_features": node_features,
        "residual_node_features": residual_node_features,
        "residual_native_series": residual_native_series,
        "targets": targets,
        "edge_index": np.asarray(dataset.raw_arrays["edge_index"], dtype=int),
    }
    return splits, arrays


def _make_loader(
    indices: np.ndarray,
    batch_size: int,
    shuffle: bool,
    *,
    sample_weights: np.ndarray | None = None,
    seed: int | None = None,
) -> DataLoader:
    dataset = TensorDataset(torch.as_tensor(indices, dtype=torch.long))
    if sample_weights is not None:
        generator = torch.Generator()
        generator.manual_seed(int(seed or 0))
        sampler = WeightedRandomSampler(
            weights=torch.as_tensor(sample_weights, dtype=torch.double),
            num_samples=int(len(sample_weights)),
            replacement=True,
            generator=generator,
        )
        return DataLoader(dataset, batch_size=batch_size, shuffle=False, sampler=sampler)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def _make_batch(
    indices: torch.Tensor,
    *,
    pair_tensor: torch.Tensor,
    background_pair_tensor: torch.Tensor,
    angular_pair_tensor: torch.Tensor,
    angular_mode_tensor: torch.Tensor,
    angular_conditioning_tensor: torch.Tensor | None = None,
    directional_mode_tensor: torch.Tensor,
    edge_tensor: torch.Tensor,
    node_tensor: torch.Tensor,
    residual_node_tensor: torch.Tensor,
    residual_native_tensor: torch.Tensor,
    global_tensor: torch.Tensor,
    anisotropy_tensor: torch.Tensor,
) -> HGNNBatch:
    return HGNNBatch(
        pair_features=pair_tensor[indices],
        background_pair_features=background_pair_tensor[indices],
        angular_pair_features=angular_pair_tensor[indices],
        angular_mode_features=angular_mode_tensor[indices],
        angular_conditioning_features=(
            angular_conditioning_tensor[indices] if angular_conditioning_tensor is not None else None
        ),
        directional_mode_features=directional_mode_tensor[indices],
        edge_features=edge_tensor[indices],
        node_features=node_tensor[indices],
        residual_node_features=residual_node_tensor[indices],
        residual_native_series=residual_native_tensor[indices],
        global_features=global_tensor[indices],
        anisotropy_features=anisotropy_tensor[indices],
    )


def _standardize_feature_arrays(
    arrays: dict[str, np.ndarray],
    normalization: dict[str, Any],
    *,
    include_targets: bool = True,
) -> dict[str, np.ndarray]:
    angular_pair_mean = np.asarray(normalization.get("angular_pair_mean", np.zeros(arrays["angular_pair_features"].shape[1:])), dtype=float)
    angular_pair_scale = np.asarray(normalization.get("angular_pair_scale", np.ones(arrays["angular_pair_features"].shape[1:])), dtype=float)
    angular_mode_mean = np.asarray(normalization.get("angular_mode_mean", np.zeros(arrays["angular_mode_features"].shape[1:])), dtype=float)
    angular_mode_scale = np.asarray(normalization.get("angular_mode_scale", np.ones(arrays["angular_mode_features"].shape[1:])), dtype=float)
    angular_conditioning_mean = np.asarray(
        normalization.get("angular_conditioning_mean", np.zeros(arrays["angular_conditioning_features"].shape[1:])),
        dtype=float,
    )
    angular_conditioning_scale = np.asarray(
        normalization.get("angular_conditioning_scale", np.ones(arrays["angular_conditioning_features"].shape[1:])),
        dtype=float,
    )
    directional_mode_mean = np.asarray(
        normalization.get("directional_mode_mean", np.zeros(arrays["directional_mode_features"].shape[1:])),
        dtype=float,
    )
    directional_mode_scale = np.asarray(
        normalization.get("directional_mode_scale", np.ones(arrays["directional_mode_features"].shape[1:])),
        dtype=float,
    )
    residual_node_mean = np.asarray(
        normalization.get("residual_node_mean", np.zeros(arrays["residual_node_features"].shape[1:])),
        dtype=float,
    )
    residual_node_scale = np.asarray(
        normalization.get("residual_node_scale", np.ones(arrays["residual_node_features"].shape[1:])),
        dtype=float,
    )
    residual_native_mean = np.asarray(
        normalization.get("residual_native_mean", np.zeros(arrays["residual_native_series"].shape[1:])),
        dtype=float,
    )
    residual_native_scale = np.asarray(
        normalization.get("residual_native_scale", np.ones(arrays["residual_native_series"].shape[1:])),
        dtype=float,
    )
    pair_features = _apply_standardization(
        arrays["pair_features"].reshape(arrays["pair_features"].shape[0], -1),
        np.asarray(normalization["pair_mean"], dtype=float),
        np.asarray(normalization["pair_scale"], dtype=float),
    ).reshape(arrays["pair_features"].shape)
    background_pair_features = _apply_standardization(
        arrays["background_pair_features"].reshape(arrays["background_pair_features"].shape[0], -1),
        np.asarray(normalization["background_pair_mean"], dtype=float),
        np.asarray(normalization["background_pair_scale"], dtype=float),
    ).reshape(arrays["background_pair_features"].shape)
    angular_pair_features = _apply_standardization(
        arrays["angular_pair_features"].reshape(arrays["angular_pair_features"].shape[0], -1),
        angular_pair_mean.reshape(-1),
        angular_pair_scale.reshape(-1),
    ).reshape(arrays["angular_pair_features"].shape)
    angular_mode_features = _apply_standardization(
        arrays["angular_mode_features"].reshape(arrays["angular_mode_features"].shape[0], -1),
        angular_mode_mean.reshape(-1),
        angular_mode_scale.reshape(-1),
    ).reshape(arrays["angular_mode_features"].shape)
    angular_conditioning_features = _apply_standardization(
        arrays["angular_conditioning_features"],
        angular_conditioning_mean.reshape(-1),
        angular_conditioning_scale.reshape(-1),
    )
    directional_mode_features = _apply_standardization(
        arrays["directional_mode_features"].reshape(arrays["directional_mode_features"].shape[0], -1),
        directional_mode_mean.reshape(-1),
        directional_mode_scale.reshape(-1),
    ).reshape(arrays["directional_mode_features"].shape)
    anisotropy_features = _apply_standardization(
        arrays["anisotropy_features"],
        np.asarray(normalization["anisotropy_mean"], dtype=float),
        np.asarray(normalization["anisotropy_scale"], dtype=float),
    )
    edge_features = _apply_standardization(
        arrays["edge_features"].reshape(arrays["edge_features"].shape[0], -1),
        np.asarray(normalization["edge_mean"], dtype=float),
        np.asarray(normalization["edge_scale"], dtype=float),
    ).reshape(arrays["edge_features"].shape)
    global_features = _apply_standardization(
        arrays["global_features"],
        np.asarray(normalization["global_mean"], dtype=float),
        np.asarray(normalization["global_scale"], dtype=float),
    )
    node_features = _apply_standardization(
        arrays["node_features"].reshape(arrays["node_features"].shape[0], -1),
        np.asarray(normalization["node_mean"], dtype=float),
        np.asarray(normalization["node_scale"], dtype=float),
    ).reshape(arrays["node_features"].shape)
    residual_node_features = _apply_standardization(
        arrays["residual_node_features"].reshape(arrays["residual_node_features"].shape[0], -1),
        residual_node_mean.reshape(-1),
        residual_node_scale.reshape(-1),
    ).reshape(arrays["residual_node_features"].shape)
    residual_native_series = _apply_standardization(
        arrays["residual_native_series"].reshape(arrays["residual_native_series"].shape[0], -1),
        residual_native_mean.reshape(-1),
        residual_native_scale.reshape(-1),
    ).reshape(arrays["residual_native_series"].shape)
    result = {
        "pair_features": pair_features,
        "background_pair_features": background_pair_features,
        "angular_pair_features": angular_pair_features,
        "angular_mode_features": angular_mode_features,
        "angular_conditioning_features": angular_conditioning_features,
        "directional_mode_features": directional_mode_features,
        "anisotropy_features": anisotropy_features,
        "edge_features": edge_features,
        "global_features": global_features,
        "node_features": node_features,
        "residual_node_features": residual_node_features,
        "residual_native_series": residual_native_series,
    }
    if include_targets:
        result["targets"] = _apply_standardization(
            arrays["targets"],
            np.asarray(normalization["target_mean"], dtype=float),
            np.asarray(normalization["target_scale"], dtype=float),
        )
    return result


def _build_regime_balanced_sampling(
    dataset: Any,
    arrays: dict[str, np.ndarray],
    train_indices: np.ndarray,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    if train_indices.size == 0:
        return None, {
            "strategy": "shuffled_train_indices",
            "regime_balanced_batches": False,
            "fallback_reason": "empty_train_split",
        }
    if "b_BH" not in dataset.target_names:
        return None, {
            "strategy": "shuffled_train_indices",
            "regime_balanced_batches": False,
            "fallback_reason": "b_BH_missing_from_targets",
        }
    raw_arrays = dataset.raw_arrays
    if "angular_physics_features" not in raw_arrays or "systematics_observable_features" not in raw_arrays:
        return None, {
            "strategy": "shuffled_train_indices",
            "regime_balanced_batches": False,
            "fallback_reason": "regime_observables_unavailable",
        }

    n_samples = int(arrays["targets"].shape[0])
    angular_physics = np.asarray(raw_arrays["angular_physics_features"], dtype=float)[:n_samples].reshape(n_samples, -1)
    systematics = np.asarray(raw_arrays["systematics_observable_features"], dtype=float)[:n_samples].reshape(n_samples, -1)
    anisotropy_strength = np.mean(angular_physics[:, [1, 2, 3, 7]], axis=1)
    systematics_strength = np.mean(systematics[:, [0, 2, 5]], axis=1)
    anisotropy_threshold = float(np.median(anisotropy_strength[train_indices]))
    systematics_threshold = float(np.median(systematics_strength[train_indices]))

    regime_names = np.full(n_samples, "fallback", dtype=object)
    high_anis_low_sys_mask = (anisotropy_strength >= anisotropy_threshold) & (systematics_strength <= systematics_threshold)
    low_anis_high_sys_mask = (anisotropy_strength < anisotropy_threshold) & (systematics_strength > systematics_threshold)
    regime_names[high_anis_low_sys_mask] = "high_anis_low_systematics"
    regime_names[low_anis_high_sys_mask] = "low_anis_high_systematics"

    b_index = dataset.target_names.index("b_BH")
    b_values = np.asarray(arrays["targets"][:, b_index], dtype=float)
    tertile_edges = np.quantile(b_values[train_indices], [1.0 / 3.0, 2.0 / 3.0])
    b_tertile = np.digitize(b_values, tertile_edges, right=False)
    regime_lookup = {
        "high_anis_low_systematics": 0,
        "low_anis_high_systematics": 1,
        "fallback": 2,
    }
    combined_bucket = np.asarray(
        [int(b_tertile[index]) * 3 + regime_lookup[str(regime_names[index])] for index in range(n_samples)],
        dtype=int,
    )
    train_bucket = combined_bucket[train_indices]
    bucket_counts = np.bincount(train_bucket, minlength=9)
    sample_weights = np.asarray(
        [1.0 / bucket_counts[bucket] if bucket_counts[bucket] > 0 else 0.0 for bucket in train_bucket],
        dtype=float,
    )
    nonzero = sample_weights > 0.0
    if np.any(nonzero):
        sample_weights[nonzero] = sample_weights[nonzero] / np.mean(sample_weights[nonzero])

    inverse_regime_lookup = {value: key for key, value in regime_lookup.items()}
    bucket_label_counts: dict[str, int] = {}
    for bucket_index, count in enumerate(bucket_counts.tolist()):
        tertile_index = bucket_index // 3
        regime_index = bucket_index % 3
        label = f"b_BH_tertile_{tertile_index}__{inverse_regime_lookup[regime_index]}"
        bucket_label_counts[label] = int(count)
    return sample_weights, {
        "strategy": "regime_balanced_weighted",
        "regime_balanced_batches": True,
        "anisotropy_threshold": anisotropy_threshold,
        "systematics_threshold": systematics_threshold,
        "b_BH_tertile_edges": [float(value) for value in tertile_edges.tolist()],
        "bucket_counts": bucket_label_counts,
    }


def _build_custom_weighted_sampling(
    dataset: Any,
    train_indices: np.ndarray,
    *,
    asset_path: str,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    candidate = Path(asset_path)
    if not candidate.is_file():
        raise FileNotFoundError(f"Sampling weight asset not found: {candidate}")
    with np.load(candidate, allow_pickle=True) as handle:
        if "sample_ids" not in handle.files or "sample_weights" not in handle.files:
            raise KeyError("Sampling weight asset must contain 'sample_ids' and 'sample_weights'.")
        asset_sample_ids = [str(item) for item in np.asarray(handle["sample_ids"]).tolist()]
        asset_weights = np.asarray(handle["sample_weights"], dtype=float).reshape(-1)
        if len(asset_sample_ids) != int(asset_weights.shape[0]):
            raise ValueError("Sampling weight asset must align sample_ids and sample_weights lengths.")
        asset_selected_mask = (
            np.asarray(handle["selected_mask"], dtype=int).astype(bool)
            if "selected_mask" in handle.files
            else np.zeros(asset_weights.shape[0], dtype=bool)
        )
    dataset_sample_ids = [str(item) for item in dataset.sample_ids]
    if len(dataset_sample_ids) != int(asset_weights.shape[0]):
        raise ValueError("Sampling weight asset sample count does not match dataset sample count.")
    index_by_sample_id = {sample_id: index for index, sample_id in enumerate(asset_sample_ids)}
    try:
        aligned_indices = np.asarray([index_by_sample_id[sample_id] for sample_id in dataset_sample_ids], dtype=int)
    except KeyError as exc:
        raise ValueError(f"Dataset sample_id not found in sampling weight asset: {exc}") from exc
    aligned_weights = asset_weights[aligned_indices]
    aligned_selected_mask = asset_selected_mask[aligned_indices]
    train_weights = np.asarray(aligned_weights[train_indices], dtype=float)
    positive = train_weights > 0.0
    if not np.any(positive):
        return None, {
            "strategy": "shuffled_train_indices",
            "regime_balanced_batches": False,
            "fallback_reason": "sampling_weight_asset_nonpositive",
        }
    train_weights = np.where(train_weights > 0.0, train_weights, np.min(train_weights[positive]))
    train_weights = train_weights / np.mean(train_weights)
    return train_weights, {
        "strategy": "custom_sample_weights",
        "regime_balanced_batches": False,
        "sampling_weight_asset_path": str(candidate),
        "selected_train_fraction": float(np.mean(aligned_selected_mask[train_indices])),
        "mean_weight": float(np.mean(train_weights)),
        "max_weight": float(np.max(train_weights)),
        "min_weight": float(np.min(train_weights)),
    }


def _evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray, target_names: tuple[str, ...]) -> dict[str, Any]:
    residual = y_pred - y_true
    mae_values = np.mean(np.abs(residual), axis=0)
    rmse_values = np.sqrt(np.mean(np.square(residual), axis=0))
    per_target: dict[str, Any] = {}
    for index, target_name in enumerate(target_names):
        truth = y_true[:, index]
        pred = y_pred[:, index]
        pearson_r = np.corrcoef(truth, pred)[0, 1] if truth.size > 1 and np.std(truth) > 0.0 and np.std(pred) > 0.0 else float("nan")
        threshold = float(np.median(truth))
        median_split_accuracy = float(np.mean((pred >= threshold) == (truth >= threshold)))
        per_target[target_name] = {
            "mae": float(mae_values[index]),
            "rmse": float(rmse_values[index]),
            "pearson_r": float(pearson_r),
            "median_split_accuracy": median_split_accuracy,
        }
    return {
        "aggregate": {
            "mean_mae": float(np.mean(mae_values)),
            "mean_rmse": float(np.mean(rmse_values)),
            "mean_abs_pearson_r": float(np.nanmean([abs(item["pearson_r"]) for item in per_target.values()])),
            "mean_median_split_accuracy": float(np.nanmean([item["median_split_accuracy"] for item in per_target.values()])),
        },
        "per_target": per_target,
    }


def run_hgnn_training(config: HGNNTrainConfig) -> dict[str, Any]:
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)

    dataset, dataset_metadata = _prepare_dataset(config)
    splits, arrays = _build_tensor_arrays(dataset, config)

    train_indices = splits["train"].indices
    pair_mean, pair_scale = _fit_standardization(arrays["pair_features"][train_indices].reshape(len(train_indices), -1))
    background_pair_mean, background_pair_scale = _fit_standardization(
        arrays["background_pair_features"][train_indices].reshape(len(train_indices), -1)
    )
    angular_pair_mean, angular_pair_scale = _fit_standardization(
        arrays["angular_pair_features"][train_indices].reshape(len(train_indices), -1)
    )
    angular_mode_mean, angular_mode_scale = _fit_standardization(
        arrays["angular_mode_features"][train_indices].reshape(len(train_indices), -1)
    )
    angular_conditioning_mean, angular_conditioning_scale = _fit_standardization(
        arrays["angular_conditioning_features"][train_indices].reshape(len(train_indices), -1)
    )
    directional_mode_mean, directional_mode_scale = _fit_standardization(
        arrays["directional_mode_features"][train_indices].reshape(len(train_indices), -1)
    )
    anisotropy_mean, anisotropy_scale = _fit_standardization(arrays["anisotropy_features"][train_indices])
    edge_mean, edge_scale = _fit_standardization(arrays["edge_features"][train_indices].reshape(len(train_indices), -1))
    global_mean, global_scale = _fit_standardization(arrays["global_features"][train_indices].reshape(len(train_indices), -1))
    node_mean, node_scale = _fit_standardization(arrays["node_features"][train_indices].reshape(len(train_indices), -1))
    residual_node_mean, residual_node_scale = _fit_standardization(
        arrays["residual_node_features"][train_indices].reshape(len(train_indices), -1)
    )
    residual_native_mean, residual_native_scale = _fit_standardization(
        arrays["residual_native_series"][train_indices].reshape(len(train_indices), -1)
    )
    target_mean, target_scale = _fit_standardization(arrays["targets"][train_indices])

    normalization = {
        "pair_mean": pair_mean,
        "pair_scale": pair_scale,
        "background_pair_mean": background_pair_mean,
        "background_pair_scale": background_pair_scale,
        "angular_pair_mean": angular_pair_mean,
        "angular_pair_scale": angular_pair_scale,
        "angular_mode_mean": angular_mode_mean,
        "angular_mode_scale": angular_mode_scale,
        "angular_conditioning_mean": angular_conditioning_mean,
        "angular_conditioning_scale": angular_conditioning_scale,
        "directional_mode_mean": directional_mode_mean,
        "directional_mode_scale": directional_mode_scale,
        "anisotropy_mean": anisotropy_mean,
        "anisotropy_scale": anisotropy_scale,
        "edge_mean": edge_mean,
        "edge_scale": edge_scale,
        "global_mean": global_mean,
        "global_scale": global_scale,
        "node_mean": node_mean,
        "node_scale": node_scale,
        "residual_node_mean": residual_node_mean,
        "residual_node_scale": residual_node_scale,
        "residual_native_mean": residual_native_mean,
        "residual_native_scale": residual_native_scale,
        "target_mean": target_mean,
        "target_scale": target_scale,
    }
    standardized_arrays = _standardize_feature_arrays(arrays, normalization)
    pair_features = standardized_arrays["pair_features"]
    background_pair_features = standardized_arrays["background_pair_features"]
    angular_pair_features = standardized_arrays["angular_pair_features"]
    angular_mode_features = standardized_arrays["angular_mode_features"]
    angular_conditioning_features = standardized_arrays["angular_conditioning_features"]
    directional_mode_features = standardized_arrays["directional_mode_features"]
    anisotropy_features = standardized_arrays["anisotropy_features"]
    edge_features = standardized_arrays["edge_features"]
    global_features = standardized_arrays["global_features"]
    node_features = standardized_arrays["node_features"]
    residual_node_features = standardized_arrays["residual_node_features"]
    residual_native_series = standardized_arrays["residual_native_series"]
    targets = standardized_arrays["targets"]

    device = torch.device(config.device)
    model = HGNNRegressor(
        node_feature_dim=node_features.shape[-1],
        pair_feature_dim=pair_features.shape[-1],
        static_edge_feature_dim=edge_features.shape[-1],
        global_feature_dim=global_features.shape[-1],
        background_pair_feature_dim=background_pair_features.shape[-1],
        anisotropy_feature_dim=anisotropy_features.shape[-1],
        angular_pair_feature_dim=angular_pair_features.shape[-1],
        angular_mode_feature_dim=angular_mode_features.shape[-1],
        angular_conditioning_dim=angular_conditioning_features.shape[-1],
        angular_conditioning_mode=config.angular_conditioning_mode,
        directional_mode_feature_dim=directional_mode_features.shape[-1],
        residual_node_feature_dim=residual_node_features.shape[-1],
        residual_native_channels=residual_native_series.shape[-1],
        hidden_dim=config.hidden_dim,
        num_message_passing_steps=config.num_message_passing_steps,
        output_dim=targets.shape[-1],
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    loss_fn = nn.MSELoss()

    pair_tensor = torch.as_tensor(pair_features, dtype=torch.float32, device=device)
    background_pair_tensor = torch.as_tensor(background_pair_features, dtype=torch.float32, device=device)
    angular_pair_tensor = torch.as_tensor(angular_pair_features, dtype=torch.float32, device=device)
    angular_mode_tensor = torch.as_tensor(angular_mode_features, dtype=torch.float32, device=device)
    angular_conditioning_tensor = torch.as_tensor(angular_conditioning_features, dtype=torch.float32, device=device)
    directional_mode_tensor = torch.as_tensor(directional_mode_features, dtype=torch.float32, device=device)
    anisotropy_tensor = torch.as_tensor(anisotropy_features, dtype=torch.float32, device=device)
    edge_tensor = torch.as_tensor(edge_features, dtype=torch.float32, device=device)
    global_tensor = torch.as_tensor(global_features, dtype=torch.float32, device=device)
    node_tensor = torch.as_tensor(node_features, dtype=torch.float32, device=device)
    residual_node_tensor = torch.as_tensor(residual_node_features, dtype=torch.float32, device=device)
    residual_native_tensor = torch.as_tensor(residual_native_series, dtype=torch.float32, device=device)
    target_tensor = torch.as_tensor(targets, dtype=torch.float32, device=device)
    edge_index = torch.as_tensor(arrays["edge_index"], dtype=torch.long, device=device)

    if config.angular_conditioning_mode != "none" and angular_conditioning_features.shape[-1] == 0:
        raise ValueError(
            f"angular_conditioning_mode={config.angular_conditioning_mode!r} requires non-empty angular_conditioning_feature_fields."
        )
    train_sample_weights = None
    batch_sampling: dict[str, Any] = {
        "strategy": "shuffled_train_indices",
        "regime_balanced_batches": False,
    }
    if config.sampling_weight_asset_path and config.regime_balanced_batches:
        raise ValueError("sampling_weight_asset_path and regime_balanced_batches cannot be enabled together.")
    if config.sampling_weight_asset_path:
        train_sample_weights, batch_sampling = _build_custom_weighted_sampling(
            dataset,
            train_indices,
            asset_path=str(config.sampling_weight_asset_path),
        )
    elif config.regime_balanced_batches:
        train_sample_weights, batch_sampling = _build_regime_balanced_sampling(dataset, arrays, train_indices)
    train_loader = _make_loader(
        train_indices,
        config.batch_size,
        shuffle=train_sample_weights is None,
        sample_weights=train_sample_weights,
        seed=config.seed,
    )
    eval_splits = {name: split.indices for name, split in splits.items()}
    selection_split = "val" if "val" in eval_splits and eval_splits["val"].size > 0 else "test"

    history: list[dict[str, float]] = []
    best_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None

    for epoch in range(1, config.max_epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0
        for (batch_indices,) in train_loader:
            batch_indices = batch_indices.to(device)
            predictions = model(
                _make_batch(
                    batch_indices,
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
                ),
                edge_index,
            )
            loss = loss_fn(predictions, target_tensor[batch_indices])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            batch_size = int(batch_indices.shape[0])
            running_loss += float(loss.item()) * batch_size
            seen += batch_size

        epoch_record: dict[str, float] = {"epoch": float(epoch), "train_loss": running_loss / max(seen, 1)}
        model.eval()
        with torch.no_grad():
            for split_name, split_indices in eval_splits.items():
                split_idx = torch.as_tensor(split_indices, dtype=torch.long, device=device)
                predictions = model(
                    _make_batch(
                        split_idx,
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
                    ),
                    edge_index,
                )
                epoch_record[f"{split_name}_loss"] = float(loss_fn(predictions, target_tensor[split_idx]).item())
        history.append(epoch_record)

        if epoch_record[f"{selection_split}_loss"] < best_loss:
            best_loss = epoch_record[f"{selection_split}_loss"]
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    results: dict[str, Any] = {}
    model.eval()
    with torch.no_grad():
        for split_name, split_indices in eval_splits.items():
            split_idx = torch.as_tensor(split_indices, dtype=torch.long, device=device)
            predictions = model(
                _make_batch(
                    split_idx,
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
                ),
                edge_index,
            ).cpu().numpy()
            predictions = _invert_standardization(predictions, target_mean, target_scale)
            truth = arrays["targets"][split_indices]
            results[split_name] = _evaluate_predictions(truth, predictions, dataset.target_names)
            results[split_name]["n_samples"] = int(len(split_indices))

    return {
        "model_name": "minimal_hgnn_regressor",
        "dataset": {
            **dataset_metadata,
            "n_samples": int(arrays["targets"].shape[0]),
            "pair_feature_field": config.pair_feature_field,
            "background_pair_feature_field": config.background_pair_feature_field,
            "anisotropy_feature_field": config.anisotropy_feature_field,
            "static_edge_feature_fields": list(config.static_edge_feature_fields),
            "global_feature_fields": list(config.global_feature_fields),
            "angular_conditioning_feature_fields": list(config.angular_conditioning_feature_fields),
            "target_names": list(dataset.target_names),
        },
        "training": {
            "seed": config.seed,
            "device": str(device),
            "batch_size": config.batch_size,
            "regime_balanced_batches": bool(config.regime_balanced_batches),
            "sampling_weight_asset_path": config.sampling_weight_asset_path,
            "batch_sampling": batch_sampling,
            "max_epochs": config.max_epochs,
            "learning_rate": config.learning_rate,
            "weight_decay": config.weight_decay,
            "hidden_dim": config.hidden_dim,
            "angular_conditioning_mode": config.angular_conditioning_mode,
            "num_message_passing_steps": config.num_message_passing_steps,
            "best_selection_split": selection_split,
            "best_selection_loss": best_loss,
            "history": history,
        },
        "split": {
            "train_fraction": config.train_fraction,
            "val_fraction": config.val_fraction,
            "shuffle": config.shuffle,
            "n_train": int(len(eval_splits["train"])),
            "n_val": int(len(eval_splits.get("val", np.asarray([], dtype=int)))),
            "n_test": int(len(eval_splits["test"])),
        },
        "results": results,
        "normalization": normalization,
        "model_hyperparameters": {
            "node_feature_dim": int(node_features.shape[-1]),
            "pair_feature_dim": int(pair_features.shape[-1]),
            "static_edge_feature_dim": int(edge_features.shape[-1]),
            "global_feature_dim": int(global_features.shape[-1]),
            "background_pair_feature_dim": int(background_pair_features.shape[-1]),
            "anisotropy_feature_dim": int(anisotropy_features.shape[-1]),
            "angular_pair_feature_dim": int(angular_pair_features.shape[-1]),
            "angular_mode_feature_dim": int(angular_mode_features.shape[-1]),
            "angular_conditioning_dim": int(angular_conditioning_features.shape[-1]),
            "angular_conditioning_mode": str(config.angular_conditioning_mode),
            "directional_mode_feature_dim": int(directional_mode_features.shape[-1]),
            "residual_node_feature_dim": int(residual_node_features.shape[-1]),
            "residual_native_channels": int(residual_native_series.shape[-1]),
            "hidden_dim": int(config.hidden_dim),
            "num_message_passing_steps": int(config.num_message_passing_steps),
            "output_dim": int(targets.shape[-1]),
        },
        "checkpoint_payload": {
            "model_state_dict": {name: value.detach().cpu() for name, value in model.state_dict().items()},
        },
    }


def _build_summary_markdown(result: dict[str, Any]) -> str:
    dataset = result["dataset"]
    training = result["training"]
    split = result["split"]
    lines = [
        "# HGNN training summary",
        "",
        f"- dataset: `{Path(dataset['dataset_path']).as_posix()}`",
        f"- adapter: `{dataset['dataset_adapter_kind']}`",
        f"- pair_feature_field: `{dataset['pair_feature_field']}`",
        f"- static_edge_feature_fields: {', '.join(dataset['static_edge_feature_fields'])}",
        f"- targets: {', '.join(dataset['target_names'])}",
        f"- angular_conditioning_mode: `{training.get('angular_conditioning_mode', 'none')}`",
        f"- regime_balanced_batches: {int(training.get('regime_balanced_batches', False))}",
        f"- n_samples: {dataset['n_samples']}",
        f"- device: `{training['device']}`",
        f"- epochs: {training['max_epochs']}",
        f"- splits: train={split['n_train']}, val={split['n_val']}, test={split['n_test']}",
        "",
    ]
    for split_name in ("train", "val", "test"):
        if split_name not in result["results"]:
            continue
        aggregate = result["results"][split_name]["aggregate"]
        lines.extend(
            [
                f"## {split_name}",
                "",
                f"- mean_mae: {aggregate['mean_mae']:.6e}",
                f"- mean_rmse: {aggregate['mean_rmse']:.6e}",
                f"- mean_abs_pearson_r: {aggregate['mean_abs_pearson_r']:.4f}",
                f"- mean_median_split_accuracy: {aggregate['mean_median_split_accuracy']:.4f}",
                "",
            ]
        )
    return "\n".join(lines) + "\n"


def save_hgnn_training_outputs(result: dict[str, Any], config: HGNNTrainConfig) -> dict[str, Path]:
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "hgnn_encoder_checkpoint.pt"
    checkpoint_payload = result.pop("checkpoint_payload")
    checkpoint_payload.update(
        {
            "normalization": result["normalization"],
            "dataset": result["dataset"],
            "training": result["training"],
            "model_hyperparameters": result["model_hyperparameters"],
        }
    )
    torch.save(checkpoint_payload, checkpoint_path)
    json_path = write_output(result, str(output_dir), config.output_filename)
    summary_path = output_dir / config.summary_filename
    summary_path.write_text(_build_summary_markdown(result), encoding="utf-8")
    return {"result_json_path": json_path, "summary_markdown_path": summary_path, "checkpoint_path": checkpoint_path}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train a minimal HGNN regressor on adapted PTA benchmark data.")
    parser.add_argument("--config", default="configs/hgnn_train_residual_formal.yaml")
    args = parser.parse_args(argv)
    config = load_hgnn_train_config(args.config)
    result = run_hgnn_training(config)
    output_paths = save_hgnn_training_outputs(result, config)
    print(json.dumps({key: str(value) for key, value in output_paths.items()}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
