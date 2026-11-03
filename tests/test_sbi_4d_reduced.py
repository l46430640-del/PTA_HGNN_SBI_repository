from __future__ import annotations

import textwrap

import numpy as np

from pta_sbi_hgnn.sbi_4d import _coverage_selection_metrics, _pair_names, load_sbi_4d_config, save_sbi_4d_outputs


def test_load_sbi_4d_config_supports_three_targets(tmp_path):
    config_path = tmp_path / "sbi_reduced.yaml"
    config_path.write_text(
        textwrap.dedent(
            """
            dataset_path: outputs/residual_v1_realism_wsl_16384/residual_v1_pilot_dataset_merged.npz
            encoder_checkpoint: outputs/hgnn_train_residual_realism_wsl_16384_formal/hgnn_encoder_checkpoint.pt
            target_names:
              - beta
              - phi_star
              - m_eff
            output:
              directory: outputs/sbi_reduced_tmp
            """
        ).strip(),
        encoding="utf-8",
    )

    config = load_sbi_4d_config(config_path)

    assert config.target_names == ("beta", "phi_star", "m_eff")


def test_pair_names_supports_reduced_targets():
    assert _pair_names(("beta", "phi_star", "m_eff")) == [
        (0, 1, "beta__phi_star"),
        (0, 2, "beta__m_eff"),
        (1, 2, "phi_star__m_eff"),
    ]


def test_coverage_selection_metrics_supports_reduced_targets():
    evaluation = {
        "posterior_cdf_mean": np.asarray([0.52, 0.48, 0.50], dtype=float),
        "truth": np.asarray([[0.0, 1.0, 2.0], [0.1, 1.1, 2.1]], dtype=float),
        "posterior_mean": np.asarray([[0.0, 1.1, 1.8], [0.2, 1.0, 2.2]], dtype=float),
        "posterior_std": np.asarray([[0.5, 0.5, 0.5], [0.5, 0.5, 0.5]], dtype=float),
        "posterior_cdf_at_truth": np.asarray([[0.45, 0.55, 0.50], [0.50, 0.60, 0.40]], dtype=float),
        "empirical_coverage": {
            "0.5": np.asarray([0.5, 0.5, 0.5], dtype=float),
            "0.8": np.asarray([0.8, 0.8, 0.8], dtype=float),
            "0.9": np.asarray([0.9, 0.9, 0.9], dtype=float),
        },
        "pairwise_joint_diagnostics": {
            "beta__phi_star": {"coverage_80": 0.8, "coverage_90": 0.9},
            "beta__m_eff": {"coverage_80": 0.8, "coverage_90": 0.9},
            "phi_star__m_eff": {"coverage_80": 0.8, "coverage_90": 0.9},
        },
        "posterior_std_mean": np.asarray([0.5, 0.5, 0.5], dtype=float),
        "posterior_mean_mae": np.asarray([0.05, 0.10, 0.15], dtype=float),
    }

    metrics = _coverage_selection_metrics(evaluation, target_names=("beta", "phi_star", "m_eff"))

    assert "beta_zscore_q90" in metrics
    assert "phi_star_zscore_q90" in metrics
    assert "m_eff_zscore_q90" in metrics
    assert "b_BH_zscore_q90" not in metrics


def test_save_sbi_4d_outputs_uses_dynamic_dimension_heading(tmp_path):
    class _Config:
        output_dir = str(tmp_path)
        output_filename = "result.json"
        summary_filename = "summary.md"
        posterior_artifact_filename = "artifact.pt"

    result = {
        "target_names": ["beta", "phi_star", "m_eff"],
        "training": {
            "n_train": 10,
            "n_calibration_evaluated": 3,
            "n_test_evaluated": 2,
        },
        "posterior_training": {
            "selected_candidate_index": 0,
            "selected_hyperparameters": {
                "target_transform": "standardize",
                "max_num_epochs": 6,
                "training_batch_size": 64,
                "posterior_hidden_features": 96,
                "posterior_num_transforms": 4,
            },
            "selected_selection_metrics": {
                "selection_score": 0.1,
                "cdf_mean_abs_error_mean": 0.2,
                "zscore_mean_abs_mean": 0.3,
            },
            "selection_cdf_weight": 0.25,
            "selection_zscore_weight": 0.01,
            "selection_regime_metric_weight": 0.0,
            "selection_regime_stratified": False,
            "selection_split": "validation",
        },
        "results": {
            "posterior_mean_mae": [0.1, 0.2, 0.3],
            "posterior_mean_rmse": [0.1, 0.2, 0.3],
            "posterior_std_mean": [0.1, 0.2, 0.3],
            "empirical_coverage": {
                "0.5": [0.5, 0.5, 0.5],
                "0.8": [0.8, 0.8, 0.8],
                "0.9": [0.9, 0.9, 0.9],
            },
            "pairwise_joint_diagnostics": {},
        },
    }

    output_paths = save_sbi_4d_outputs(result, _Config())
    summary_text = output_paths["summary_markdown_path"].read_text(encoding="utf-8")

    assert "# 3D SBI summary" in summary_text
