from __future__ import annotations

import numpy as np

from pta_sbi_hgnn.representative_joint_posterior_figure import select_representative_regimes


def test_select_representative_regimes_returns_unique_samples() -> None:
    truth = np.array(
        [
            [2.0, 80.0, -1.0],
            [2.1, 100.0, -0.8],
            [2.4, 150.0, 0.0],
            [2.6, 180.0, 0.2],
            [2.9, 130.0, 0.7],
            [3.0, 160.0, 1.0],
        ],
        dtype=float,
    )
    sample_ids = np.array([f"s{i}" for i in range(len(truth))], dtype=object)
    selections = select_representative_regimes(truth, sample_ids=sample_ids)
    assert len(selections) == 3
    assert {item["label"] for item in selections} == {
        "low_beta_low_mass",
        "high_phi_anchor",
        "high_beta_high_mass",
    }
    assert len({int(item["sample_index"]) for item in selections}) == 3
    for selection in selections:
        assert selection["sample_id"].startswith("s")
