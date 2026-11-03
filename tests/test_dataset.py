from __future__ import annotations

import sys

import json
import os
from pathlib import Path
import subprocess

import numpy as np

from pta_sbi_hgnn.config import save_config
from pta_sbi_hgnn.dataset import default_hgnn_v1_sample_specs, generate_hgnn_v1_dataset



def test_generate_hgnn_v1_dataset_writes_expected_artifacts(small_config, tmp_path):
    output_dir = tmp_path / "hgnn_v1"

    result = generate_hgnn_v1_dataset(small_config, output_dir)

    dataset_path = Path(result["dataset_path"])
    index_path = Path(result["dataset_index_path"])
    config_snapshots_path = Path(result["config_snapshots_path"])
    validation_summary_path = Path(result["validation_summary_path"])
    validation_report_path = Path(result["validation_report_path"])

    assert dataset_path.exists()
    assert index_path.exists()
    assert config_snapshots_path.exists()
    assert validation_summary_path.exists()
    assert validation_report_path.exists()

    with np.load(dataset_path, allow_pickle=False) as dataset:
        assert dataset["total_cross_power"].shape == (
            len(default_hgnn_v1_sample_specs(small_config.seed)),
            small_config.frequency.n_bins,
            len(small_config.pulsars),
            len(small_config.pulsars),
        )
        assert dataset["total_cross_power_pairs"].shape == (
            len(default_hgnn_v1_sample_specs(small_config.seed)),
            small_config.frequency.n_bins,
            len(small_config.pulsars) * (len(small_config.pulsars) - 1) // 2,
        )
        assert dataset["node_features"].shape == (len(small_config.pulsars), 5)
        assert dataset["edge_index"].shape == (
            len(small_config.pulsars) * (len(small_config.pulsars) - 1) // 2,
            2,
        )
        assert dataset["core_parameters"].shape == (
            len(default_hgnn_v1_sample_specs(small_config.seed)),
            6,
        )
        assert "split_foreground_fraction" in dataset.files
        assert "anisotropy_contrast_per_frequency" in dataset.files

    summary = json.loads(validation_summary_path.read_text(encoding="utf-8"))
    assert summary["n_samples"] == len(default_hgnn_v1_sample_specs(small_config.seed))
    assert "cross_power_symmetry" in summary["checks"]
    assert "component_balance" in summary["checks"]
    assert "hellings_downs_reference" in summary["checks"]
    assert "parameter_sensitivity" in summary["checks"]
    assert "split_frequency_trend" in summary["checks"]



def test_dataset_cli_smoke(small_config, tmp_path):
    config_path = tmp_path / "prototype.yaml"
    output_dir = tmp_path / "cli_hgnn_v1"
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
            "pta_sbi_hgnn.dataset",
            "--config",
            str(config_path),
            "--output",
            str(output_dir),
        ],
        check=True,
        capture_output=True,
        text=True,
        cwd=workspace_root,
        env=env,
    )

    dataset_path = output_dir / "hgnn_v1_dataset.npz"
    validation_summary_path = output_dir / "validation_summary.json"
    assert dataset_path.exists()
    assert validation_summary_path.exists()
    assert completed.stdout.strip().endswith("hgnn_v1_dataset.npz")
