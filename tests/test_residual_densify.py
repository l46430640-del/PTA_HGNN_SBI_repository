from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from pta_sbi_hgnn.residual_densify import (
    ResidualDensifyConfig,
    _allocate_capped_counts,
    _build_cell_plan,
)


def test_allocate_capped_counts_respects_capacity() -> None:
    cells = [
        {"cell_key": "a", "selection_score": 10.0, "unsafe_count": 10},
        {"cell_key": "b", "selection_score": 2.0, "unsafe_count": 5},
        {"cell_key": "c", "selection_score": 1.0, "unsafe_count": 5},
    ]
    allocation = _allocate_capped_counts(
        8,
        cells,
        score_key="selection_score",
        fallback_key="unsafe_count",
        capacity_by_cell={"a": 3, "b": 3, "c": 3},
    )

    assert sum(allocation.values()) == 8
    assert allocation["a"] == 3
    assert max(allocation.values()) <= 3


def test_balanced_failure_v2_selects_multiple_failure_regimes(tmp_path: Path) -> None:
    sample_ids = np.asarray([f"s{i:02d}" for i in range(12)])
    truth = np.asarray(
        [[0.0, 0.0, 0.0, value] for value in ([0.9] * 3 + [0.5] * 3 + [0.1] * 3 + [0.2] * 3)],
        dtype=float,
    )
    abs_z = np.asarray(
        [
            [0.2, 0.1, 0.1, 2.6],
            [0.3, 0.2, 0.1, 2.4],
            [0.4, 0.1, 0.2, 2.5],
            [2.3, 1.9, 0.2, 0.3],
            [2.1, 1.6, 0.1, 0.2],
            [2.0, 1.8, 0.2, 0.4],
            [2.2, 0.4, 0.1, 2.1],
            [1.9, 0.3, 0.1, 2.4],
            [2.4, 0.2, 0.1, 2.0],
            [0.2, 0.2, 0.1, 0.2],
            [0.1, 0.3, 0.2, 0.1],
            [0.2, 0.1, 0.1, 0.3],
        ],
        dtype=float,
    )
    bridge_pairs = [(0.1, 0.9)] * 3 + [(0.1, 0.5)] * 3 + [(0.1, 0.1)] * 3 + [(0.9, 0.9)] * 3
    bridge_summary = np.asarray(
        [[0.0, 0.0, anis, 0.0, ctx] for anis, ctx in bridge_pairs],
        dtype=float,
    )
    cadence_summary = np.zeros((12, 13), dtype=float)
    cadence_summary[:3, 11] = 0.8
    cadence_summary[:3, 12] = 0.9
    cadence_summary[3:6, 11] = 0.5
    cadence_summary[3:6, 12] = 0.5
    cadence_summary[6:9, 11] = 0.1
    cadence_summary[6:9, 12] = 0.1
    cadence_summary[9:, 11] = 0.9
    cadence_summary[9:, 12] = 0.9

    b_failure = np.asarray([1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=int)
    head_failure = np.asarray([0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0], dtype=int)
    mixed_failure = np.asarray([0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0], dtype=int)
    unsafe_labels = (b_failure | head_failure | mixed_failure).astype(int)

    oof_asset_path = tmp_path / "oof_asset.npz"
    np.savez(
        oof_asset_path,
        sample_ids=sample_ids,
        truth=truth,
        abs_z=abs_z,
        bridge_summary=bridge_summary,
        cadence_summary=cadence_summary,
        unsafe_labels=unsafe_labels,
        b_BH_failure=b_failure,
        head_mass_failure=head_failure,
        mixed_failure=mixed_failure,
    )

    dataset_index_path = tmp_path / "dataset_index.json"
    dataset_index_path.write_text(
        json.dumps(
            {
                "sample_records": [
                    {
                        "sample_id": sample_id,
                        "core_parameters": {
                            "phi_star": 1.0,
                            "M_BH_max": 2.0,
                            "beta": 0.1,
                            "b_BH": float(truth[index, 3]),
                        },
                    }
                    for index, sample_id in enumerate(sample_ids.tolist())
                ]
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    config = ResidualDensifyConfig(
        oof_asset_path=str(oof_asset_path),
        dataset_index_path=str(dataset_index_path),
        config_snapshot_path=str(tmp_path / "unused.json"),
        output_dir=str(tmp_path / "out"),
        densified_sample_count=12,
        max_cells=3,
        allocation_strategy="balanced_failure_v2",
        max_cell_fraction=0.4,
        generate_dataset=False,
    )
    plan = _build_cell_plan(config)

    selected_cells = list(plan["selected_cells"])
    assert any(float(cell["b_failure_rate"]) > 0.2 for cell in selected_cells)
    assert any(float(cell["head_mass_failure_rate"]) > 0.2 for cell in selected_cells)
    assert any(float(cell["mixed_failure_rate"]) > 0.2 for cell in selected_cells)

    per_type = plan["allocation_by_failure_type"]
    assert sum(per_type["b_BH_failure"].values()) > 0
    assert sum(per_type["head_mass_failure"].values()) > 0
    assert sum(per_type["mixed_failure"].values()) > 0
    assert max(plan["allocation"].values()) <= 5
    assert len(plan["spec_manifest"]) == 12
