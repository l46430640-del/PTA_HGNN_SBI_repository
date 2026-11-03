from __future__ import annotations

import numpy as np

from pta_sbi_hgnn.truth_shift_audit import (
    TARGET_PARAM_NAMES,
    compute_occupancy_metrics,
    extract_target_truth_matrix,
    resolve_record_failure_label,
)


def test_extract_target_truth_matrix_uses_parameter_names() -> None:
    raw_arrays = {
        "core_parameter_names": np.asarray(["beta", "b_BH", "phi_star", "M_BH_max"]),
        "core_parameters": np.asarray(
            [
                [2.1, 1.4, 40.0, 1.0e9],
                [2.4, 1.8, 55.0, 2.5e9],
            ],
            dtype=float,
        ),
    }

    truth = extract_target_truth_matrix(raw_arrays, target_names=TARGET_PARAM_NAMES)

    assert truth.shape == (2, 4)
    assert np.allclose(truth[0], [40.0, 1.0e9, 2.1, 1.4])
    assert np.allclose(truth[1], [55.0, 2.5e9, 2.4, 1.8])


def test_compute_occupancy_metrics_detects_shifted_cells() -> None:
    baseline = np.asarray(
        [
            [0.1, 0.1, 0.1, 0.1],
            [0.2, 0.2, 0.2, 0.2],
            [0.3, 0.3, 0.3, 0.3],
            [0.7, 0.7, 0.7, 0.7],
            [0.8, 0.8, 0.8, 0.8],
            [0.9, 0.9, 0.9, 0.9],
        ],
        dtype=float,
    )
    compare = np.asarray(
        [
            [0.85, 0.85, 0.85, 0.85],
            [0.87, 0.87, 0.87, 0.87],
            [0.89, 0.89, 0.89, 0.89],
            [0.91, 0.91, 0.91, 0.91],
            [0.93, 0.93, 0.93, 0.93],
            [0.95, 0.95, 0.95, 0.95],
        ],
        dtype=float,
    )

    metrics = compute_occupancy_metrics(baseline, compare)

    assert metrics["l1_drift"] > 0.0
    top_row = metrics["cell_rows"][0]
    assert top_row["compare_rate"] > top_row["base_rate"]
    assert top_row["cell_key"].startswith("phi_star")


def test_resolve_record_failure_label_prefers_explicit_then_source_map() -> None:
    source_map = {"sample_a": "b_BH_failure"}

    explicit_record = {"densification_failure_target": "mixed_failure", "source_sample_id": "sample_a"}
    source_record = {"source_sample_id": "sample_a"}
    missing_record = {"sample_id": "other"}

    assert resolve_record_failure_label(explicit_record, source_map) == "mixed_failure"
    assert resolve_record_failure_label(source_record, source_map) == "b_BH_failure"
    assert resolve_record_failure_label(missing_record, source_map) is None
