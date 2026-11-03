from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from .hgnn_model import HGNNRegressor


def load_hgnn_encoder_checkpoint(checkpoint_path: str | Path, device: str | torch.device) -> tuple[HGNNRegressor, dict[str, Any]]:
    resolved_path = Path(checkpoint_path)
    payload = torch.load(resolved_path, map_location=device)
    hyper = dict(payload["model_hyperparameters"])
    model = HGNNRegressor(
        node_feature_dim=int(hyper["node_feature_dim"]),
        pair_feature_dim=int(hyper["pair_feature_dim"]),
        static_edge_feature_dim=int(hyper["static_edge_feature_dim"]),
        global_feature_dim=int(hyper["global_feature_dim"]),
        background_pair_feature_dim=int(hyper["background_pair_feature_dim"]),
        anisotropy_feature_dim=int(hyper["anisotropy_feature_dim"]),
        angular_pair_feature_dim=int(hyper.get("angular_pair_feature_dim", 0)),
        angular_mode_feature_dim=int(hyper.get("angular_mode_feature_dim", 0)),
        angular_conditioning_dim=int(hyper.get("angular_conditioning_dim", 0)),
        angular_conditioning_mode=str(hyper.get("angular_conditioning_mode", "none")),
        directional_mode_feature_dim=int(hyper.get("directional_mode_feature_dim", 0)),
        residual_node_feature_dim=int(hyper.get("residual_node_feature_dim", 0)),
        residual_native_channels=int(hyper.get("residual_native_channels", 0)),
        hidden_dim=int(hyper["hidden_dim"]),
        num_message_passing_steps=int(hyper["num_message_passing_steps"]),
        output_dim=int(hyper["output_dim"]),
    ).to(device)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    return model, payload


def align_feature_arrays_to_checkpoint(
    arrays: dict[str, np.ndarray],
    checkpoint_payload: dict[str, Any],
) -> dict[str, np.ndarray]:
    hyper = dict(checkpoint_payload.get("model_hyperparameters", {}))
    aligned = dict(arrays)

    angular_mode_dim = int(hyper.get("angular_mode_feature_dim", 0))
    if angular_mode_dim > 0 and "angular_mode_features" in aligned:
        values = np.asarray(aligned["angular_mode_features"], dtype=float)
        if values.ndim != 3:
            raise ValueError(f"Expected angular_mode_features to have shape [sample, frequency, feature], got {values.shape}.")
        if values.shape[-1] < angular_mode_dim:
            raise ValueError(
                f"Checkpoint expects angular_mode_feature_dim={angular_mode_dim}, but dataset only provides {values.shape[-1]}."
            )
        if values.shape[-1] != angular_mode_dim:
            aligned["angular_mode_features"] = values[..., :angular_mode_dim]

    angular_conditioning_dim = int(hyper.get("angular_conditioning_dim", 0))
    if "angular_conditioning_features" in aligned:
        values = np.asarray(aligned["angular_conditioning_features"], dtype=float)
        if values.ndim != 2:
            raise ValueError(
                f"Expected angular_conditioning_features to have shape [sample, feature], got {values.shape}."
            )
        if angular_conditioning_dim == 0:
            aligned["angular_conditioning_features"] = values[:, :0]
        else:
            if values.shape[-1] < angular_conditioning_dim:
                raise ValueError(
                    f"Checkpoint expects angular_conditioning_dim={angular_conditioning_dim}, but dataset only provides {values.shape[-1]}."
                )
            if values.shape[-1] != angular_conditioning_dim:
                aligned["angular_conditioning_features"] = values[:, :angular_conditioning_dim]

    directional_mode_dim = int(hyper.get("directional_mode_feature_dim", 0))
    if directional_mode_dim > 0 and "directional_mode_features" in aligned:
        values = np.asarray(aligned["directional_mode_features"], dtype=float)
        if values.ndim != 3:
            raise ValueError(f"Expected directional_mode_features to have shape [sample, frequency, feature], got {values.shape}.")
        if values.shape[-1] < directional_mode_dim:
            raise ValueError(
                f"Checkpoint expects directional_mode_feature_dim={directional_mode_dim}, but dataset only provides {values.shape[-1]}."
            )
        if values.shape[-1] != directional_mode_dim:
            aligned["directional_mode_features"] = values[..., :directional_mode_dim]

    residual_node_dim = int(hyper.get("residual_node_feature_dim", 0))
    if residual_node_dim > 0 and "residual_node_features" in aligned:
        values = np.asarray(aligned["residual_node_features"], dtype=float)
        if values.ndim != 3:
            raise ValueError(f"Expected residual_node_features to have shape [sample, node, feature], got {values.shape}.")
        if values.shape[-1] < residual_node_dim:
            raise ValueError(
                f"Checkpoint expects residual_node_feature_dim={residual_node_dim}, but dataset only provides {values.shape[-1]}."
            )
        if values.shape[-1] != residual_node_dim:
            aligned["residual_node_features"] = values[..., :residual_node_dim]

    residual_native_channels = int(hyper.get("residual_native_channels", 0))
    if residual_native_channels == 0 and "residual_native_series" in aligned:
        values = np.asarray(aligned["residual_native_series"], dtype=float)
        if values.ndim == 4:
            aligned["residual_native_series"] = values[..., :0]

    return aligned
