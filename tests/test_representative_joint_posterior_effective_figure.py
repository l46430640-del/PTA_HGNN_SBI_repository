from __future__ import annotations

import numpy as np

from pta_sbi_hgnn.representative_joint_posterior_effective_figure import select_representative_regimes


def test_select_representative_regimes_returns_unique_samples():
    truth = np.array(
        [
            [2.0, -1.0, -1.0],
            [2.2, 0.8, 0.0],
            [3.1, 0.1, 1.0],
            [2.8, -0.4, 0.7],
        ],
        dtype=float,
    )
    z = np.array(
        [
            [1.5, 1.5, 1.5],
            [0.1, 0.2, 0.3],
            [0.2, 0.1, 0.2],
            [0.1, 0.1, 0.1],
        ],
        dtype=float,
    )
    ids = np.array(["a", "b", "c", "d"])
    notes = np.array(["na", "nb", "nc", "nd"])
    selections = select_representative_regimes(truth, z_score=z, sample_ids=ids, sample_notes=notes)
    assert len(selections) == 3
    assert len({item["sample_index"] for item in selections}) == 3
    assert all("sample_id" in item for item in selections)
