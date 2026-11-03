from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from .hgnn_model import HGNNBatch, HGNNRegressor


def load_hgnn_checkpoint(checkpoint_path: str | Path, device: str | torch.device = "cpu") -> tuple[HGNNRegressor, dict[str, Any]]:
    resolved_device = torch.device(device)
    payload = torch.load(Path(checkpoint_path), map_location=resolved_device)
    model = HGNNRegressor(**payload["model_hyperparameters"]).to(resolved_device)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    return model, payload


def _reshape_pair_feature(block: np.ndarray) -> np.ndarray:
    array = np.asarray(block, dtype=float)
    if array.ndim == 2:
        array = array[..., None]
    if array.ndim != 3:
        raise ValueError(f"Expected pair feature block with ndim 2 or 3, got shape {array.shape}")
    return array


def _reshape_edge_feature(block: np.ndarray, n_samples: int) -> np.ndarray:
    array = np.asarray(block, dtype=float)
    if array.ndim == 1:
        return np.broadcast_to(array.reshape(1, array.shape[0], 1), (n_samples, array.shape[0], 1)).copy()
    if array.ndim == 2 and array.shape[0] != n_samples:
        return np.broadcast_to(array.reshape(1, array.shape[0], array.shape[1]), (n_samples,) + array.shape).copy()
    if array.ndim == 2 and array.shape[0] == n_samples:
        return array.reshape(array.shape[0], array.shape[1], 1)
    if array.ndim == 3:
        return array
    raise ValueError(f"Unsupported edge feature shape {array.shape}")


def prepare_encoder_inputs(raw_arrays: dict[str, np.ndarray], dataset_metadata: dict[str, Any]) -> dict[str, np.ndarray]:
    pair_features = _reshape_pair_feature(raw_arrays[dataset_metadata["pair_feature_field"]])
    background_pair_features = _reshape_pair_feature(raw_arrays[dataset_metadata["background_pair_feature_field"]])
    anisotropy_features = np.asarray(raw_arrays[dataset_metadata["anisotropy_feature_field"]], dtype=float).reshape(pair_features.shape[0], -1)

    edge_blocks = [
        _reshape_edge_feature(raw_arrays[field_name], pair_features.shape[0])
        for field_name in dataset_metadata["static_edge_feature_fields"]
    ]
    edge_features = np.concatenate([block.reshape(pair_features.shape[0], block.shape[1], -1) for block in edge_blocks], axis=-1)

    global_blocks = [np.asarray(raw_arrays[field_name], dtype=float).reshape(pair_features.shape[0], -1) for field_name in dataset_metadata["global_feature_fields"]]
    global_features = np.concatenate(global_blocks, axis=1) if global_blocks else np.zeros((pair_features.shape[0], 0), dtype=float)
    angular_conditioning_fields = tuple(dataset_metadata.get("angular_conditioning_feature_fields", ()))
    angular_conditioning_blocks = [
        np.asarray(raw_arrays[field_name], dtype=float).reshape(pair_features.shape[0], -1)
        for field_name in angular_conditioning_fields
    ]
    angular_conditioning_features = (
        np.concatenate(angular_conditioning_blocks, axis=1)
        if angular_conditioning_blocks
        else np.zeros((pair_features.shape[0], 0), dtype=float)
    )

    node_features = np.asarray(raw_arrays["node_features"], dtype=float)
    node_features = np.broadcast_to(node_features, (pair_features.shape[0],) + node_features.shape).copy()
    edge_index = np.asarray(raw_arrays["edge_index"], dtype=int)

    return {
        "pair_features": pair_features,
        "background_pair_features": background_pair_features,
        "anisotropy_features": anisotropy_features,
        "edge_features": edge_features,
        "global_features": global_features,
        "angular_conditioning_features": angular_conditioning_features,
        "node_features": node_features,
        "edge_index": edge_index,
    }


def apply_checkpoint_normalization(inputs: dict[str, np.ndarray], normalization: dict[str, Any]) -> dict[str, np.ndarray]:
    def standardize(values: np.ndarray, mean_key: str, scale_key: str) -> np.ndarray:
        mean = np.asarray(normalization[mean_key], dtype=float)
        scale = np.asarray(normalization[scale_key], dtype=float)
        return (values - mean) / scale

    pair = standardize(inputs["pair_features"].reshape(inputs["pair_features"].shape[0], -1), "pair_mean", "pair_scale").reshape(inputs["pair_features"].shape)
    background_pair = standardize(
        inputs["background_pair_features"].reshape(inputs["background_pair_features"].shape[0], -1),
        "background_pair_mean",
        "background_pair_scale",
    ).reshape(inputs["background_pair_features"].shape)
    angular_conditioning = standardize(
        inputs["angular_conditioning_features"],
        "angular_conditioning_mean",
        "angular_conditioning_scale",
    ) if "angular_conditioning_mean" in normalization and "angular_conditioning_scale" in normalization else inputs["angular_conditioning_features"]
    anisotropy = standardize(inputs["anisotropy_features"], "anisotropy_mean", "anisotropy_scale")
    edge = standardize(inputs["edge_features"].reshape(inputs["edge_features"].shape[0], -1), "edge_mean", "edge_scale").reshape(inputs["edge_features"].shape)
    global_features = standardize(inputs["global_features"], "global_mean", "global_scale")
    node = standardize(inputs["node_features"].reshape(inputs["node_features"].shape[0], -1), "node_mean", "node_scale").reshape(inputs["node_features"].shape)
    return {
        "pair_features": pair,
        "background_pair_features": background_pair,
        "angular_conditioning_features": angular_conditioning,
        "anisotropy_features": anisotropy,
        "edge_features": edge,
        "global_features": global_features,
        "node_features": node,
        "edge_index": inputs["edge_index"],
    }


def encode_with_model(
    model: HGNNRegressor,
    normalized_inputs: dict[str, np.ndarray],
    *,
    batch_size: int = 512,
    device: str | torch.device = "cpu",
) -> np.ndarray:
    resolved_device = torch.device(device)
    edge_index = torch.as_tensor(normalized_inputs["edge_index"], dtype=torch.long, device=resolved_device)
    pair_tensor = torch.as_tensor(normalized_inputs["pair_features"], dtype=torch.float32, device=resolved_device)
    background_pair_tensor = torch.as_tensor(normalized_inputs["background_pair_features"], dtype=torch.float32, device=resolved_device)
    anisotropy_tensor = torch.as_tensor(normalized_inputs["anisotropy_features"], dtype=torch.float32, device=resolved_device)
    edge_tensor = torch.as_tensor(normalized_inputs["edge_features"], dtype=torch.float32, device=resolved_device)
    global_tensor = torch.as_tensor(normalized_inputs["global_features"], dtype=torch.float32, device=resolved_device)
    angular_conditioning_tensor = torch.as_tensor(normalized_inputs["angular_conditioning_features"], dtype=torch.float32, device=resolved_device)
    node_tensor = torch.as_tensor(normalized_inputs["node_features"], dtype=torch.float32, device=resolved_device)

    outputs: list[np.ndarray] = []
    model.eval()
    with torch.no_grad():
        for start in range(0, pair_tensor.shape[0], batch_size):
            stop = min(start + batch_size, pair_tensor.shape[0])
            batch = HGNNBatch(
                pair_features=pair_tensor[start:stop],
                background_pair_features=background_pair_tensor[start:stop],
                edge_features=edge_tensor[start:stop],
                node_features=node_tensor[start:stop],
                global_features=global_tensor[start:stop],
                angular_conditioning_features=angular_conditioning_tensor[start:stop],
                anisotropy_features=anisotropy_tensor[start:stop],
            )
            outputs.append(model.encode(batch, edge_index).cpu().numpy())
    return np.concatenate(outputs, axis=0)
