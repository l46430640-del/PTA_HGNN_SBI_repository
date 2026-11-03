from __future__ import annotations

from pathlib import Path

import numpy as np

from pta_sbi_hgnn.hgnn_train import load_hgnn_train_config, run_hgnn_training, save_hgnn_training_outputs
from pta_sbi_hgnn.io import write_output


def test_hgnn_training_on_residual_adapter(tmp_path):
    dataset_dir = tmp_path / "residual_formal"
    output_dir = tmp_path / "hgnn_train"
    dataset_dir.mkdir(parents=True, exist_ok=True)

    n_samples = 12
    sample_ids = np.asarray([f"s{i}" for i in range(n_samples)])
    sample_notes = np.asarray([""] * n_samples)
    core_parameter_names = np.asarray(["phi_star", "epsilon0", "M_BH_max", "beta", "gamma", "b_BH"])
    core_parameters = np.zeros((n_samples, 6), dtype=float)
    for i in range(n_samples):
        core_parameters[i] = [100.0 + 5.0 * i, 0.1, 8.0e9 + 1.0e8 * i, 2.0 + 0.02 * i, 0.8, 0.4 + 0.05 * i]

    pulsar_names = np.asarray(["p0", "p1", "p2"])
    pulsar_direction = np.asarray([[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]] * n_samples, dtype=float)
    pulsar_lon_deg = np.asarray([[0.0, 90.0, 180.0]] * n_samples, dtype=float)
    pulsar_lat_deg = np.asarray([[0.0, 10.0, -10.0]] * n_samples, dtype=float)
    hd_template_matrix = np.asarray([[1.0, 0.2, 0.1], [0.2, 1.0, 0.3], [0.1, 0.3, 1.0]], dtype=float)
    pair_separation_deg = np.asarray([[0.0, 30.0, 60.0], [30.0, 0.0, 45.0], [60.0, 45.0, 0.0]], dtype=float)
    toa_seconds = np.tile(np.asarray([[[0.0, 1.0, 2.0, 3.0]]], dtype=float), (n_samples, 3, 1))
    toa_valid_mask = np.ones((n_samples, 3, 4), dtype=bool)

    total_postfit = np.zeros((n_samples, 3, 4), dtype=float)
    background_cross_power = np.zeros((n_samples, 2, 3, 3), dtype=float)
    anisotropy = np.zeros((n_samples, 2), dtype=float)
    split_foreground_total = np.zeros((n_samples, 2), dtype=float)
    split_foreground_power_total = np.zeros((n_samples, 2), dtype=float)
    split_foreground_fourth_total = np.zeros((n_samples, 2), dtype=float)
    split_background_total = np.zeros((n_samples, 2), dtype=float)
    split_background_power_total = np.zeros((n_samples, 2), dtype=float)
    mean_cadence_days = np.asarray([[14.0, 15.0, 16.0]] * n_samples, dtype=float)
    span_days = np.asarray([[1000.0, 1000.0, 1000.0]] * n_samples, dtype=float)

    for i in range(n_samples):
        scale = 0.1 + 0.02 * i
        total_postfit[i] = np.asarray(
            [
                [scale, 2 * scale, 3 * scale, 4 * scale],
                [scale / 2, scale, 1.5 * scale, 2 * scale],
                [1.5 * scale, scale, scale / 2, 0.0],
            ],
            dtype=float,
        )
        anisotropy[i] = [0.1 + 0.01 * i, 0.2 + 0.01 * i]
        background_cross_power[i] = np.asarray(
            [
                [[1.0 + 0.05 * i, 0.1 + 0.01 * i, 0.05 + 0.01 * i], [0.1 + 0.01 * i, 1.0 + 0.05 * i, 0.08 + 0.01 * i], [0.05 + 0.01 * i, 0.08 + 0.01 * i, 1.0 + 0.05 * i]],
                [[1.1 + 0.05 * i, 0.12 + 0.01 * i, 0.07 + 0.01 * i], [0.12 + 0.01 * i, 1.1 + 0.05 * i, 0.1 + 0.01 * i], [0.07 + 0.01 * i, 0.1 + 0.01 * i, 1.1 + 0.05 * i]],
            ],
            dtype=float,
        )
        split_foreground_total[i] = [1.0 + 0.1 * i, 1.1 + 0.1 * i]
        split_foreground_power_total[i] = split_foreground_total[i] * 0.5
        split_foreground_fourth_total[i] = split_foreground_total[i] * 0.25
        split_background_total[i] = split_foreground_total[i] * 0.8
        split_background_power_total[i] = split_foreground_total[i] * 0.4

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
        {"sample_records": [{"sample_id": f"s{i}", "sample_name": f"sample-{i}"} for i in range(n_samples)]},
        str(dataset_dir),
        "dataset_index.json",
    )

    config_path = tmp_path / "hgnn_train.yaml"
    config_path.write_text(
        f"""dataset_path: {dataset_dir.as_posix()}
seed: 2026
dataset_adapter:
  kind: residual_v1_formal
pair_feature_field: total_cross_power_pairs
background_pair_feature_field: background_cross_power_pairs
anisotropy_feature_field: anisotropy_contrast_per_frequency
static_edge_feature_fields:
  - hd_template_pairs
  - edge_separation_deg
global_feature_fields:
  - split_foreground_power_total
  - split_background_power_total
  - split_foreground_fourth_total
  - total_residual_rms_per_pulsar
  - cadence_summary
target_names:
  - phi_star
  - beta
  - b_BH
split:
  train_fraction: 0.6
  val_fraction: 0.2
  shuffle: true
model:
  hidden_dim: 32
  num_message_passing_steps: 2
optimization:
  batch_size: 4
  regime_balanced_batches: true
  max_epochs: 3
  learning_rate: 0.001
  weight_decay: 0.0001
angular_conditioning:
  mode: angular_systematics_film_v1
  feature_fields:
    - systematics_observable_features
    - cadence_summary
device: cpu
output:
  directory: {output_dir.as_posix()}
  filename: hgnn_training_results.json
  summary_filename: hgnn_training_summary.md
""",
        encoding="utf-8",
    )

    config = load_hgnn_train_config(config_path)
    result = run_hgnn_training(config)
    outputs = save_hgnn_training_outputs(result, config)

    assert Path(outputs["result_json_path"]).exists()
    assert Path(outputs["summary_markdown_path"]).exists()
    assert result["dataset"]["dataset_adapter_kind"] == "residual_v1_formal"
    assert result["split"]["n_train"] > 0
    assert result["split"]["n_test"] > 0
    assert result["training"]["angular_conditioning_mode"] == "angular_systematics_film_v1"
    assert result["training"]["batch_sampling"]["strategy"] == "regime_balanced_weighted"
    assert "train" in result["results"]
    assert "test" in result["results"]
