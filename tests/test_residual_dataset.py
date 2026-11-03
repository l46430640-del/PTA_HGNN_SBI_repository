from __future__ import annotations

import sys

import json
import os
from pathlib import Path
import subprocess

import numpy as np

from pta_sbi_hgnn.config import save_config
from pta_sbi_hgnn.residual_dataset import (
    _background_anisotropy_metrics,
    _foreground_dominance_metrics,
    generate_residual_v1_small_dataset,
)



def test_generate_residual_v1_small_dataset_writes_expected_artifacts(small_config, tmp_path):
    output_dir = tmp_path / "residual_v1_small"

    result = generate_residual_v1_small_dataset(small_config, output_dir)

    dataset_path = Path(result["dataset_path"])
    index_path = Path(result["dataset_index_path"])
    config_snapshots_path = Path(result["config_snapshots_path"])
    run_environment_path = Path(result["run_environment_path"])
    validation_summary_path = Path(result["validation_summary_path"])
    validation_report_path = Path(result["validation_report_path"])

    assert dataset_path.exists()
    assert index_path.exists()
    assert config_snapshots_path.exists()
    assert run_environment_path.exists()
    assert validation_summary_path.exists()
    assert validation_report_path.exists()

    with np.load(dataset_path, allow_pickle=False) as dataset:
        assert dataset["sample_ids"].shape == (14,)
        assert dataset["core_parameters"].shape == (14, 6)
        assert dataset["toa_counts"].shape == (14, len(small_config.pulsars))
        assert dataset["observing_frequency_mhz"].shape == dataset["total_postfit"].shape
        assert dataset["total_postfit"].shape[0] == 14
        assert dataset["total_postfit"].shape[1] == len(small_config.pulsars)
        assert dataset["gw_background_earth_postfit"].shape == dataset["total_postfit"].shape
        assert dataset["gw_background_pulsar_postfit"].shape == dataset["total_postfit"].shape
        assert dataset["white_noise_postfit"].shape == dataset["total_postfit"].shape
        assert dataset["red_noise_postfit"].shape == dataset["total_postfit"].shape
        assert dataset["dm_noise_postfit"].shape == dataset["total_postfit"].shape
        assert dataset["backend_noise_postfit"].shape == dataset["total_postfit"].shape
        assert dataset["toa_valid_mask"].shape == dataset["total_postfit"].shape
        assert dataset["pulsar_direction_unit_vector"].shape == (14, len(small_config.pulsars), 3)
        assert dataset["split_foreground_mean_map"].shape[0] == 14
        assert dataset["split_foreground_total"].shape == dataset["split_background_total"].shape
        assert dataset["split_foreground_power_total"].shape == dataset["split_foreground_total"].shape
        assert dataset["split_foreground_fourth_total"].shape == dataset["split_foreground_total"].shape
        assert dataset["split_background_power_total"].shape == dataset["split_background_total"].shape
        assert dataset["background_cross_power"].shape[0] == 14
        assert dataset["foreground_cross_power"].shape == dataset["background_cross_power"].shape
        assert dataset["anisotropy_contrast_per_frequency"].shape == dataset["split_background_power_total"].shape
        assert set(dataset["sample_background_pulsar_term_mode"].tolist()) == {"shared_sky_delayed_realization"}
        assert dataset["sample_ids"].tolist()[-2:] == ["hd_control", "no_noise_gw_control"]

    run_environment = json.loads(run_environment_path.read_text(encoding="utf-8"))
    assert "python_executable" in run_environment
    assert "healpy_imported" in run_environment

    summary = json.loads(validation_summary_path.read_text(encoding="utf-8"))
    assert summary["dataset_version"] == "residual_v1_small"
    assert summary["n_samples"] == 14
    assert "runtime_healpy_route" in summary["checks"]
    assert "earth_term_hd_trend" in summary["checks"]
    assert "pulsar_term_decoherence" in summary["checks"]
    assert "timing_fit_and_closure" in summary["checks"]
    assert "mbh_bright_source_dominance" in summary["checks"]
    assert summary["checks"]["mbh_bright_source_dominance"]["low_metrics"]["expected_foreground_fourth_total"] >= 0.0
    assert summary["checks"]["mbh_bright_source_dominance"]["high_metrics"]["expected_power_weighted_inverse_neff"] >= 0.0
    assert "comparison_to_reference" in summary
    assert "recommendation" in summary



def test_residual_dataset_cli_smoke_supports_skip_validation(small_config, tmp_path):
    config_path = tmp_path / "prototype.yaml"
    output_dir = tmp_path / "cli_residual_v1_small"
    save_config(small_config, config_path)

    workspace_root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    pythonpath_entries = [str(workspace_root / "src")]
    if env.get("PYTHONPATH"):
        pythonpath_entries.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(pythonpath_entries)

    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "pta_sbi_hgnn.residual_dataset",
            "--config",
            str(config_path),
            "--output",
            str(output_dir),
            "--limit-samples",
            "2",
            "--skip-validation",
        ],
        check=True,
        capture_output=True,
        text=True,
        cwd=workspace_root,
        env=env,
    )

    dataset_path = output_dir / "residual_v1_small_dataset.npz"
    run_environment_path = output_dir / "run_environment.json"
    validation_summary_path = output_dir / "validation_summary.json"
    assert dataset_path.exists()
    assert run_environment_path.exists()
    assert not validation_summary_path.exists()
    assert completed.stdout.strip().endswith("residual_v1_small_dataset.npz")



def test_foreground_dominance_metrics_use_split_expectation_when_realization_is_empty():
    dataset = {
        "toa_valid_mask": np.ones((1, 2, 3), dtype=bool),
        "gw_foreground_earth_postfit": np.zeros((1, 2, 3), dtype=float),
        "gw_foreground_pulsar_postfit": np.zeros((1, 2, 3), dtype=float),
        "gw_total_postfit": np.ones((1, 2, 3), dtype=float),
        "split_foreground_mean_map": np.asarray([[[3.0, 0.5], [0.0, 0.0]]], dtype=float),
        "split_foreground_total": np.asarray([[3.0, 0.5]], dtype=float),
        "split_foreground_power_total": np.asarray([[2.0, 0.5]], dtype=float),
        "split_foreground_fourth_total": np.asarray([[4.0, 0.5]], dtype=float),
        "split_background_total": np.asarray([[1.0, 1.0]], dtype=float),
        "sample_foreground_source_count": np.asarray([0], dtype=int),
    }

    metrics = _foreground_dominance_metrics(dataset, 0)

    assert metrics["foreground_fraction_of_gw_rms"] == 0.0
    assert metrics["realized_foreground_source_count"] == 0.0
    assert metrics["expected_foreground_total"] > 0.0
    assert metrics["expected_foreground_fraction_of_gw_mean"] > 0.0
    assert metrics["expected_peak_fraction"] > 0.0
    assert metrics["expected_inverse_neff"] > 0.0
    assert metrics["expected_foreground_power_total"] > 0.0
    assert metrics["expected_foreground_fourth_total"] > 0.0
    assert metrics["expected_power_weighted_inverse_neff"] > 0.0
    assert metrics["expected_active_frequency_fraction"] == 1.0



def test_foreground_dominance_metrics_shot_noise_proxy_overrides_mean_map_direction_when_needed():
    base = {
        "toa_valid_mask": np.ones((2, 1, 2), dtype=bool),
        "gw_foreground_earth_postfit": np.zeros((2, 1, 2), dtype=float),
        "gw_foreground_pulsar_postfit": np.zeros((2, 1, 2), dtype=float),
        "gw_total_postfit": np.ones((2, 1, 2), dtype=float),
        "split_background_total": np.asarray([[2.0, 2.0], [2.0, 2.0]], dtype=float),
        "sample_foreground_source_count": np.asarray([0, 0], dtype=int),
    }
    dataset = {
        **base,
        "split_foreground_mean_map": np.asarray(
            [
                [[5.0, 0.0], [0.0, 0.0]],
                [[3.0, 3.0], [2.0, 2.0]],
            ],
            dtype=float,
        ),
        "split_foreground_total": np.asarray([[5.0, 0.0], [6.0, 4.0]], dtype=float),
        "split_foreground_power_total": np.asarray([[1.0, 1.0], [1.0, 9.0]], dtype=float),
        "split_foreground_fourth_total": np.asarray([[0.2, 0.2], [0.2, 81.0]], dtype=float),
    }

    low_metrics = _foreground_dominance_metrics(dataset, 0)
    high_metrics = _foreground_dominance_metrics(dataset, 1)

    assert high_metrics["expected_peak_fraction"] < low_metrics["expected_peak_fraction"]
    assert high_metrics["expected_inverse_neff"] < low_metrics["expected_inverse_neff"]
    assert high_metrics["expected_foreground_fourth_total"] > low_metrics["expected_foreground_fourth_total"]
    assert high_metrics["expected_power_weighted_inverse_neff"] > low_metrics["expected_power_weighted_inverse_neff"]
    assert high_metrics["expected_power_peak_fraction"] > low_metrics["expected_power_peak_fraction"]



def test_background_anisotropy_metrics_track_stronger_bias_response():
    hd_template = np.asarray(
        [
            [1.0, 0.5, 0.2],
            [0.5, 1.0, 0.3],
            [0.2, 0.3, 1.0],
        ],
        dtype=float,
    )
    low_cross = np.asarray(
        [
            [[1.0, 0.52, 0.18], [0.52, 1.0, 0.31], [0.18, 0.31, 1.0]],
            [[1.0, 0.49, 0.22], [0.49, 1.0, 0.29], [0.22, 0.29, 1.0]],
        ],
        dtype=float,
    )
    high_cross = np.asarray(
        [
            [[1.0, 1.10, -0.10], [1.10, 1.0, 0.70], [-0.10, 0.70, 1.0]],
            [[1.0, 0.95, -0.05], [0.95, 1.0, 0.62], [-0.05, 0.62, 1.0]],
        ],
        dtype=float,
    )
    dataset = {
        "hd_template_matrix": hd_template,
        "background_cross_power": np.stack([low_cross, high_cross], axis=0),
        "split_background_power_total": np.asarray([[1.0, 1.0], [1.0, 1.0]], dtype=float),
        "anisotropy_contrast_per_frequency": np.asarray([[0.10, 0.15], [0.45, 0.55]], dtype=float),
    }

    low_metrics = _background_anisotropy_metrics(dataset, 0)
    high_metrics = _background_anisotropy_metrics(dataset, 1)

    assert high_metrics["anisotropy_contrast_weighted_mean"] > low_metrics["anisotropy_contrast_weighted_mean"]
    assert high_metrics["hd_scatter_weighted_mean"] > low_metrics["hd_scatter_weighted_mean"]
    assert high_metrics["n_frequency_bins"] == 2.0
