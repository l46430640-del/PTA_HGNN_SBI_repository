from __future__ import annotations

import sys

import json
import os
from pathlib import Path
import subprocess

import numpy as np

from pta_sbi_hgnn.benchmark import load_benchmark_config, run_benchmark, save_benchmark_outputs
from pta_sbi_hgnn.benchmark_dataset import load_hgnn_v1_benchmark_dataset
from pta_sbi_hgnn.config import save_config
from pta_sbi_hgnn.dataset import default_hgnn_v1_sample_specs, generate_hgnn_v1_dataset
from pta_sbi_hgnn.hgnn_data_adapter import adapt_residual_v1_formal_dataset
from pta_sbi_hgnn.io import write_output


BENCHMARK_CONFIG_TEMPLATE = """dataset_path: {dataset_path}
seed: 2026
features:
  primary_field: total_cross_power_pairs
  auxiliary_fields:
    - hd_template_pairs
targets:
  names:
    - phi_star
    - beta
split:
  train_fraction: 0.7
  val_fraction: 0.0
  shuffle: true
output:
  directory: {output_dir}
  filename: benchmark_results.json
  summary_filename: benchmark_summary.md
"""


def test_run_benchmark_on_generated_hgnn_v1_dataset(small_config, tmp_path):
    dataset_dir = tmp_path / "hgnn_v1"
    benchmark_dir = tmp_path / "benchmark"
    generate_hgnn_v1_dataset(
        small_config,
        dataset_dir,
        sample_specs=default_hgnn_v1_sample_specs(small_config.seed)[:6],
    )

    config_path = tmp_path / "benchmark.yaml"
    config_path.write_text(
        BENCHMARK_CONFIG_TEMPLATE.format(
            dataset_path=(dataset_dir / "hgnn_v1_dataset.npz").as_posix(),
            output_dir=benchmark_dir.as_posix(),
        ),
        encoding="utf-8",
    )

    config = load_benchmark_config(config_path)
    result = run_benchmark(config)
    outputs = save_benchmark_outputs(result, config)

    assert Path(outputs["result_json_path"]).exists()
    assert Path(outputs["summary_markdown_path"]).exists()
    assert result["dataset"]["feature_field"] == "total_cross_power_pairs"
    assert result["dataset"]["target_names"] == ["phi_star", "beta"]
    assert result["split"]["n_train"] > 0
    assert result["split"]["n_test"] > 0
    assert "train" in result["results"]
    assert "test" in result["results"]
    assert "phi_star" in result["results"]["test"]["per_target"]


def test_load_benchmark_dataset_supports_mass_side_effective_target(tmp_path):
    dataset_dir = tmp_path / "derived_target_dataset"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        dataset_dir / "hgnn_v1_dataset.npz",
        sample_ids=np.asarray(["s0", "s1", "s2"], dtype=str),
        sample_notes=np.asarray(["", "", ""], dtype=str),
        core_parameter_names=np.asarray(["phi_star", "epsilon0", "M_BH_max", "beta", "gamma", "b_BH"], dtype=str),
        core_parameters=np.asarray(
            [
                [100.0, 0.1, 8.0e9, 2.0, 0.8, 0.4],
                [120.0, 0.1, 1.0e10, 2.2, 0.9, 0.6],
                [160.0, 0.1, 1.4e10, 2.8, 1.0, 1.2],
            ],
            dtype=float,
        ),
        total_cross_power_pairs=np.asarray([[1.0], [2.0], [3.0]], dtype=float),
    )

    dataset = load_hgnn_v1_benchmark_dataset(
        dataset_dir / "hgnn_v1_dataset.npz",
        target_names=("beta", "m_eff"),
    )
    assert dataset.target_names == ("beta", "m_eff")
    assert dataset.target_matrix.shape == (3, 2)
    assert np.all(np.isfinite(dataset.target_matrix[:, 1]))
    assert np.std(dataset.target_matrix[:, 1]) > 0.0


def test_benchmark_cli_smoke(small_config, tmp_path):
    dataset_dir = tmp_path / "cli_hgnn_v1"
    benchmark_dir = tmp_path / "cli_benchmark"
    prototype_config_path = tmp_path / "prototype.yaml"
    save_config(small_config, prototype_config_path)

    workspace_root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    pythonpath_entries = [str(workspace_root / "src")]
    if env.get("PYTHONPATH"):
        pythonpath_entries.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(pythonpath_entries)

    subprocess.run(
        [
            sys.executable,
            "-m",
            "pta_sbi_hgnn.dataset",
            "--config",
            str(prototype_config_path),
            "--output",
            str(dataset_dir),
            "--limit-samples",
            "6",
        ],
        check=True,
        capture_output=True,
        text=True,
        cwd=workspace_root,
        env=env,
    )

    benchmark_config_path = tmp_path / "benchmark.yaml"
    benchmark_config_path.write_text(
        BENCHMARK_CONFIG_TEMPLATE.format(
            dataset_path=(dataset_dir / "hgnn_v1_dataset.npz").as_posix(),
            output_dir=benchmark_dir.as_posix(),
        ),
        encoding="utf-8",
    )

    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "pta_sbi_hgnn.benchmark",
            "--config",
            str(benchmark_config_path),
        ],
        check=True,
        capture_output=True,
        text=True,
        cwd=workspace_root,
        env=env,
    )

    stdout_payload = json.loads(completed.stdout)
    assert Path(stdout_payload["result_json_path"]).exists()
    assert Path(stdout_payload["summary_markdown_path"]).exists()


def test_run_benchmark_reports_effective_target_definition(small_config, tmp_path):
    dataset_dir = tmp_path / "eff_hgnn_v1"
    benchmark_dir = tmp_path / "eff_benchmark"
    generate_hgnn_v1_dataset(
        small_config,
        dataset_dir,
        sample_specs=default_hgnn_v1_sample_specs(small_config.seed)[:6],
    )

    config_path = tmp_path / "benchmark_eff.yaml"
    config_path.write_text(
        f"""dataset_path: {(dataset_dir / 'hgnn_v1_dataset.npz').as_posix()}
seed: 2026
features:
  primary_field: total_cross_power_pairs
targets:
  names:
    - beta
    - m_eff
split:
  train_fraction: 0.7
  val_fraction: 0.0
  shuffle: true
output:
  directory: {benchmark_dir.as_posix()}
  filename: benchmark_results.json
  summary_filename: benchmark_summary.md
""",
        encoding="utf-8",
    )
    result = run_benchmark(load_benchmark_config(config_path))
    assert result["dataset"]["target_names"] == ["beta", "m_eff"]
    assert "m_eff" in result["dataset"]["effective_target_definitions"]


def test_run_benchmark_on_residual_formal_adapter(tmp_path):
    dataset_dir = tmp_path / "residual_formal"
    benchmark_dir = tmp_path / "residual_benchmark"
    dataset_dir.mkdir(parents=True, exist_ok=True)

    sample_ids = np.asarray(["s0", "s1", "s2", "s3"])
    sample_notes = np.asarray(["", "", "", ""])
    core_parameter_names = np.asarray(["phi_star", "epsilon0", "M_BH_max", "beta", "gamma", "b_BH"])
    core_parameters = np.asarray(
        [
            [100.0, 0.1, 8.0e9, 2.0, 0.8, 0.4],
            [120.0, 0.1, 9.0e9, 2.1, 0.8, 0.6],
            [150.0, 0.1, 1.2e10, 2.6, 0.8, 1.0],
            [180.0, 0.1, 1.5e10, 2.9, 0.8, 1.4],
        ],
        dtype=float,
    )
    pulsar_names = np.asarray(["p0", "p1", "p2"])
    pulsar_direction = np.asarray([[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]] * 4, dtype=float)
    pulsar_lon_deg = np.asarray([[0.0, 90.0, 180.0]] * 4, dtype=float)
    pulsar_lat_deg = np.asarray([[0.0, 10.0, -10.0]] * 4, dtype=float)
    hd_template_matrix = np.asarray(
        [
            [1.0, 0.2, 0.1],
            [0.2, 1.0, 0.3],
            [0.1, 0.3, 1.0],
        ],
        dtype=float,
    )
    pair_separation_deg = np.asarray(
        [
            [0.0, 30.0, 60.0],
            [30.0, 0.0, 45.0],
            [60.0, 45.0, 0.0],
        ],
        dtype=float,
    )
    toa_seconds = np.tile(np.asarray([[[0.0, 1.0, 2.0, 3.0]]], dtype=float), (4, 3, 1))
    toa_valid_mask = np.ones((4, 3, 4), dtype=bool)
    total_postfit = np.asarray(
        [
            [[0.1, 0.2, 0.3, 0.4], [0.0, 0.1, 0.2, 0.3], [0.2, 0.2, 0.1, 0.0]],
            [[0.2, 0.3, 0.4, 0.5], [0.1, 0.2, 0.3, 0.4], [0.3, 0.3, 0.2, 0.1]],
            [[0.4, 0.5, 0.7, 0.8], [0.2, 0.3, 0.4, 0.6], [0.5, 0.5, 0.4, 0.2]],
            [[0.5, 0.7, 0.8, 1.0], [0.3, 0.4, 0.6, 0.7], [0.6, 0.7, 0.5, 0.3]],
        ],
        dtype=float,
    )
    background_cross_power = np.asarray(
        [
            [
                [[1.0, 0.1, 0.05], [0.1, 1.0, 0.08], [0.05, 0.08, 1.0]],
                [[1.1, 0.12, 0.07], [0.12, 1.1, 0.1], [0.07, 0.1, 1.1]],
            ],
            [
                [[1.2, 0.15, 0.09], [0.15, 1.2, 0.12], [0.09, 0.12, 1.2]],
                [[1.3, 0.18, 0.11], [0.18, 1.3, 0.14], [0.11, 0.14, 1.3]],
            ],
            [
                [[1.4, 0.2, 0.15], [0.2, 1.4, 0.17], [0.15, 0.17, 1.4]],
                [[1.5, 0.24, 0.18], [0.24, 1.5, 0.2], [0.18, 0.2, 1.5]],
            ],
            [
                [[1.6, 0.28, 0.2], [0.28, 1.6, 0.24], [0.2, 0.24, 1.6]],
                [[1.7, 0.32, 0.24], [0.32, 1.7, 0.26], [0.24, 0.26, 1.7]],
            ],
        ],
        dtype=float,
    )
    foreground_cross_power = background_cross_power * np.asarray([0.15, 0.20, 0.28, 0.35], dtype=float)[:, None, None, None]
    anisotropy = np.asarray(
        [
            [0.1, 0.2],
            [0.2, 0.3],
            [0.4, 0.5],
            [0.5, 0.6],
        ],
        dtype=float,
    )
    split_foreground_total = np.asarray([[1.0, 1.2], [1.1, 1.3], [1.6, 1.8], [1.8, 2.0]], dtype=float)
    split_foreground_power_total = split_foreground_total * 0.5
    split_foreground_fourth_total = split_foreground_total * 0.25
    split_background_total = split_foreground_total * 0.8
    split_background_power_total = split_foreground_total * 0.4
    mean_cadence_days = np.asarray([[14.0, 15.0, 16.0]] * 4, dtype=float)
    span_days = np.asarray([[1000.0, 1000.0, 1000.0]] * 4, dtype=float)

    np.savez_compressed(
        dataset_dir / "residual_v1_pilot_dataset.npz",
        sample_ids=sample_ids,
        sample_notes=sample_notes,
        core_parameter_names=core_parameter_names,
        core_parameters=core_parameters,
        pulsar_names=pulsar_names,
        pulsar_direction_unit_vector=pulsar_direction,
        pulsar_lon_deg=pulsar_lon_deg,
        pulsar_lat_deg=pulsar_lat_deg,
        hd_template_matrix=hd_template_matrix,
        pair_separation_deg=pair_separation_deg,
        toa_seconds=toa_seconds,
        toa_valid_mask=toa_valid_mask,
        total_postfit=total_postfit,
        background_cross_power=background_cross_power,
        foreground_cross_power=foreground_cross_power,
        anisotropy_contrast_per_frequency=anisotropy,
        split_foreground_total=split_foreground_total,
        split_foreground_power_total=split_foreground_power_total,
        split_foreground_fourth_total=split_foreground_fourth_total,
        split_background_total=split_background_total,
        split_background_power_total=split_background_power_total,
        mean_cadence_days=mean_cadence_days,
        span_days=span_days,
    )
    write_output(
        {
            "sample_records": [
                {"sample_id": "s0", "sample_name": "sample-0"},
                {"sample_id": "s1", "sample_name": "sample-1"},
                {"sample_id": "s2", "sample_name": "sample-2"},
                {"sample_id": "s3", "sample_name": "sample-3"},
            ]
        },
        str(dataset_dir),
        "dataset_index.json",
    )

    config_path = tmp_path / "benchmark_residual.yaml"
    config_path.write_text(
        f"""dataset_path: {dataset_dir.as_posix()}
seed: 2026
dataset_adapter:
  kind: residual_v1_formal
features:
  primary_field: total_cross_power_pairs
  auxiliary_fields:
    - hd_template_pairs
    - edge_separation_deg
    - anisotropy_contrast_per_frequency
targets:
  names:
    - phi_star
    - beta
split:
  train_fraction: 0.5
  val_fraction: 0.0
  shuffle: true
output:
  directory: {benchmark_dir.as_posix()}
  filename: benchmark_results.json
  summary_filename: benchmark_summary.md
""",
        encoding="utf-8",
    )

    config = load_benchmark_config(config_path)
    result = run_benchmark(config)
    outputs = save_benchmark_outputs(result, config)

    assert Path(outputs["result_json_path"]).exists()
    assert Path(outputs["summary_markdown_path"]).exists()
    assert result["dataset"]["dataset_adapter_kind"] == "residual_v1_formal"
    assert result["dataset"]["feature_field"] == "total_cross_power_pairs"
    assert result["split"]["n_train"] > 0
    assert result["split"]["n_test"] > 0


def test_adapt_residual_formal_dataset_exports_foreground_bridge_fields(tmp_path):
    dataset_dir = tmp_path / "residual_formal_adapter"
    dataset_dir.mkdir(parents=True, exist_ok=True)

    sample_ids = np.asarray(["s0", "s1"])
    sample_notes = np.asarray(["", ""])
    core_parameter_names = np.asarray(["phi_star", "epsilon0", "M_BH_max", "beta", "gamma", "b_BH"])
    core_parameters = np.asarray(
        [
            [100.0, 0.1, 8.0e9, 2.0, 0.8, 0.4],
            [150.0, 0.1, 1.2e10, 2.6, 0.8, 1.0],
        ],
        dtype=float,
    )
    pulsar_names = np.asarray(["p0", "p1", "p2"])
    pulsar_direction = np.asarray([[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]] * 2, dtype=float)
    pulsar_lon_deg = np.asarray([[0.0, 90.0, 180.0]] * 2, dtype=float)
    pulsar_lat_deg = np.asarray([[0.0, 10.0, -10.0]] * 2, dtype=float)
    hd_template_matrix = np.asarray(
        [[1.0, 0.2, 0.1], [0.2, 1.0, 0.3], [0.1, 0.3, 1.0]],
        dtype=float,
    )
    pair_separation_deg = np.asarray(
        [[0.0, 30.0, 60.0], [30.0, 0.0, 45.0], [60.0, 45.0, 0.0]],
        dtype=float,
    )
    toa_seconds = np.tile(np.asarray([[[0.0, 1.0, 2.0, 3.0]]], dtype=float), (2, 3, 1))
    toa_valid_mask = np.ones((2, 3, 4), dtype=bool)
    total_postfit = np.asarray(
        [
            [[0.1, 0.2, 0.3, 0.4], [0.0, 0.1, 0.2, 0.3], [0.2, 0.2, 0.1, 0.0]],
            [[0.4, 0.5, 0.7, 0.8], [0.2, 0.3, 0.4, 0.6], [0.5, 0.5, 0.4, 0.2]],
        ],
        dtype=float,
    )
    background_cross_power = np.asarray(
        [
            [
                [[1.0, 0.1, 0.05], [0.1, 1.0, 0.08], [0.05, 0.08, 1.0]],
                [[1.1, 0.12, 0.07], [0.12, 1.1, 0.1], [0.07, 0.1, 1.1]],
            ],
            [
                [[1.4, 0.2, 0.15], [0.2, 1.4, 0.17], [0.15, 0.17, 1.4]],
                [[1.5, 0.24, 0.18], [0.24, 1.5, 0.2], [0.18, 0.2, 1.5]],
            ],
        ],
        dtype=float,
    )
    foreground_cross_power = background_cross_power * np.asarray([0.2, 0.35], dtype=float)[:, None, None, None]
    anisotropy = np.asarray([[0.1, 0.2], [0.4, 0.5]], dtype=float)
    split_foreground_total = np.asarray([[1.0, 1.2], [1.6, 1.8]], dtype=float)
    split_foreground_power_total = split_foreground_total * 0.5
    split_foreground_fourth_total = split_foreground_total * 0.25
    split_background_total = split_foreground_total * 0.8
    split_background_power_total = split_foreground_total * 0.4
    mean_cadence_days = np.asarray([[14.0, 15.0, 16.0]] * 2, dtype=float)
    span_days = np.asarray([[1000.0, 1000.0, 1000.0]] * 2, dtype=float)

    np.savez_compressed(
        dataset_dir / "residual_v1_pilot_dataset.npz",
        sample_ids=sample_ids,
        sample_notes=sample_notes,
        core_parameter_names=core_parameter_names,
        core_parameters=core_parameters,
        pulsar_names=pulsar_names,
        pulsar_direction_unit_vector=pulsar_direction,
        pulsar_lon_deg=pulsar_lon_deg,
        pulsar_lat_deg=pulsar_lat_deg,
        hd_template_matrix=hd_template_matrix,
        pair_separation_deg=pair_separation_deg,
        toa_seconds=toa_seconds,
        toa_valid_mask=toa_valid_mask,
        total_postfit=total_postfit,
        background_cross_power=background_cross_power,
        foreground_cross_power=foreground_cross_power,
        anisotropy_contrast_per_frequency=anisotropy,
        split_foreground_total=split_foreground_total,
        split_foreground_power_total=split_foreground_power_total,
        split_foreground_fourth_total=split_foreground_fourth_total,
        split_background_total=split_background_total,
        split_background_power_total=split_background_power_total,
        mean_cadence_days=mean_cadence_days,
        span_days=span_days,
    )

    adapted = adapt_residual_v1_formal_dataset(
        dataset_dir / "residual_v1_pilot_dataset.npz",
        dataset_dir / "adapted",
    )
    with np.load(adapted["dataset_path"], allow_pickle=False) as adapted_dataset:
        assert "foreground_cross_power_pairs" in adapted_dataset.files
        assert "foreground_bridge_features" in adapted_dataset.files
        assert "foreground_bridge_physical_summary" in adapted_dataset.files
        assert adapted_dataset["foreground_cross_power_pairs"].shape == adapted_dataset["background_cross_power_pairs"].shape
        assert adapted_dataset["foreground_bridge_features"].shape[:2] == adapted_dataset["directional_mode_features"].shape[:2]
        assert adapted_dataset["foreground_bridge_physical_summary"].shape == (2, 8)
        assert np.any(np.abs(adapted_dataset["foreground_bridge_features"]) > 0.0)
        assert np.any(np.abs(adapted_dataset["foreground_bridge_physical_summary"]) > 0.0)
