from __future__ import annotations

import numpy as np

import plot_result
from pta_sbi_hgnn.hgnn_checkpoint import align_feature_arrays_to_checkpoint
from pta_sbi_hgnn.sbi_4d import _bridge_summary_labels, _build_bridge_summary


def test_angular_systematics_bridge_summary_extends_base_labels():
    n_samples = 4
    raw_arrays = {
        "split_foreground_power_total": np.asarray([[1.0, 1.2], [1.1, 1.3], [1.2, 1.4], [1.3, 1.5]], dtype=float),
        "split_background_power_total": np.asarray([[2.0, 2.2], [2.1, 2.3], [2.2, 2.4], [2.3, 2.5]], dtype=float),
        "split_foreground_fourth_total": np.asarray([[3.0, 3.2], [3.1, 3.3], [3.2, 3.4], [3.3, 3.5]], dtype=float),
        "angular_physics_features": np.asarray(
            [
                [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
                [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
                [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1],
                [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2],
            ],
            dtype=float,
        ),
        "systematics_observable_features": np.asarray(
            [
                np.linspace(0.1, 1.5, 15, dtype=float),
                np.linspace(0.2, 1.6, 15, dtype=float),
                np.linspace(0.3, 1.7, 15, dtype=float),
                np.linspace(0.4, 1.8, 15, dtype=float),
            ]
        ),
    }

    base = _build_bridge_summary(raw_arrays, "cross_block_v1")
    angular_systematics = _build_bridge_summary(raw_arrays, "angular_systematics_v1")

    base_labels = _bridge_summary_labels("cross_block_v1")
    angular_systematics_labels = _bridge_summary_labels("angular_systematics_v1")

    assert base.shape == (n_samples, 9)
    assert angular_systematics.shape == (n_samples, 38)
    assert len(base_labels) == 9
    assert len(angular_systematics_labels) == 38
    assert angular_systematics_labels[:9] == base_labels
    assert "dipole_ratio_mean" in angular_systematics_labels
    assert "cadence_std" in angular_systematics_labels
    assert "dipole_ratio_mean__x__cadence_std" in angular_systematics_labels


def test_plot_result_build_embeddings_handles_aux_bridge_and_eight_return_values(monkeypatch):
    captured: dict[str, object] = {}

    def fake_load_artifact(path, device="cpu"):
        return {
            "training_metadata": {
                "seed": 2026,
                "artifact_metadata": {
                    "encoder_checkpoint": "checkpoint.pt",
                    "target_names": ["phi_star", "M_BH_max", "beta", "b_BH"],
                    "dataset_adapter_kind": "residual_v1_formal",
                    "global_feature_fields": ["split_foreground_power_total"],
                    "systematics_feature_field": "systematics_observable_features",
                    "auxiliary_bridge_feature_field": "foreground_bridge_physical_summary",
                    "bridge_summary_strategy": "angular_systematics_v1",
                    "embedding_strategy": "physical_split_joint_4d",
                },
            },
            "preprocessing": {
                "embedding_standardizer": {"mean": np.zeros(2, dtype=float), "scale": np.ones(2, dtype=float)},
                "conditional_standardizer": {"mean": np.zeros(1, dtype=float), "scale": np.ones(1, dtype=float)},
                "systematics_standardizer": {"mean": np.zeros(1, dtype=float), "scale": np.ones(1, dtype=float)},
                "bridge_standardizer": {"mean": np.zeros(1, dtype=float), "scale": np.ones(1, dtype=float)},
                "auxiliary_bridge_standardizer": {"mean": np.zeros(1, dtype=float), "scale": np.ones(1, dtype=float)},
            },
        }

    def fake_build_embedding_blocks(config):
        captured["config"] = config
        return (
            np.zeros((2, 2), dtype=float),
            np.zeros((2, 4), dtype=float),
            {"population_head": ["graph"]},
            np.zeros((2, 1), dtype=float),
            np.zeros((2, 1), dtype=float),
            np.zeros((2, 1), dtype=float),
            np.zeros((2, 1), dtype=float),
            {"population_head": (0, 2)},
        )

    def fake_assemble_embedding_matrix(base_embeddings, **kwargs):
        captured["assemble_kwargs"] = kwargs
        return np.ones((2, 3), dtype=float)

    monkeypatch.setattr(plot_result, "load_sbi_4d_posterior_artifact", fake_load_artifact)
    monkeypatch.setattr(plot_result, "_build_embedding_blocks", fake_build_embedding_blocks)
    monkeypatch.setattr(plot_result, "_assemble_embedding_matrix", fake_assemble_embedding_matrix)

    artifact, embeddings, targets = plot_result._build_embeddings_from_artifact(
        "artifact.pt",
        "dataset.npz",
        device="cpu",
    )

    assert artifact["training_metadata"]["artifact_metadata"]["bridge_summary_strategy"] == "angular_systematics_v1"
    assert embeddings.shape == (2, 3)
    assert targets.shape == (2, 4)
    assert captured["config"].auxiliary_bridge_feature_field == "foreground_bridge_physical_summary"
    assert captured["assemble_kwargs"]["bridge_summary_strategy"] == "angular_systematics_v1"
    assert captured["assemble_kwargs"]["auxiliary_bridge_summary"].shape == (2, 1)


def test_checkpoint_alignment_trims_mode_feature_dims():
    arrays = {
        "angular_mode_features": np.zeros((3, 2, 11), dtype=float),
        "angular_conditioning_features": np.zeros((3, 21), dtype=float),
        "directional_mode_features": np.zeros((3, 2, 17), dtype=float),
        "residual_node_features": np.zeros((3, 4, 9), dtype=float),
        "residual_native_series": np.zeros((3, 4, 8, 4), dtype=float),
    }
    checkpoint_payload = {
        "model_hyperparameters": {
            "angular_mode_feature_dim": 7,
            "angular_conditioning_dim": 13,
            "directional_mode_feature_dim": 12,
            "residual_node_feature_dim": 6,
            "residual_native_channels": 4,
        }
    }

    aligned = align_feature_arrays_to_checkpoint(arrays, checkpoint_payload)

    assert aligned["angular_mode_features"].shape == (3, 2, 7)
    assert aligned["angular_conditioning_features"].shape == (3, 13)
    assert aligned["directional_mode_features"].shape == (3, 2, 12)
    assert aligned["residual_node_features"].shape == (3, 4, 6)
