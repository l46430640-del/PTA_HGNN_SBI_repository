from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from pta_sbi_hgnn.sbi_4d_routed import (
    classify_failure_typology,
    select_routing_threshold,
    summarize_high_z_counts,
)


def test_failure_typology_matches_mainline_external_asset() -> None:
    results_path = Path(
        r"outputs\sbi_4d_external_test_wsl_256_bal_cdf0p25_z0p01\external_test_results.json"
    )
    payload = json.loads(results_path.read_text(encoding="utf-8"))
    truth = np.asarray(payload["posterior_examples"]["truth"], dtype=float)
    mean = np.asarray(payload["posterior_examples"]["posterior_mean"], dtype=float)
    std = np.asarray(payload["posterior_examples"]["posterior_std"], dtype=float)
    abs_z = np.abs((mean - truth) / np.clip(std, 1.0e-12, None))

    labels = classify_failure_typology(abs_z, failure_threshold=1.5, good_threshold=0.75)
    counts = {name: int(np.sum(mask)) for name, mask in labels.items() if name != "unsafe"}

    assert counts == {
        "good_sample": 19,
        "head_mass_failure": 36,
        "b_BH_failure": 49,
        "mixed_failure": 17,
        "beta_only_failure": 16,
        "other_or_intermediate": 119,
    }

    high_z_counts = summarize_high_z_counts(abs_z, threshold=1.0)
    assert high_z_counts == {
        "mixed_high_z_count": 62,
        "head_mass_high_z_count": 58,
        "any_high_z_count": 204,
    }


def test_select_routing_threshold_prefers_lowest_feasible_threshold() -> None:
    scores = np.asarray([0.1, 0.2, 0.35, 0.6, 0.8, 0.9], dtype=float)
    labels = np.asarray([0, 0, 1, 1, 1, 0], dtype=bool)

    threshold = select_routing_threshold(
        scores,
        labels,
        recall_target=2.0 / 3.0,
        safe_fpr_cap=1.0 / 3.0,
    )

    assert threshold is not None
    assert np.isclose(threshold["threshold"], 0.35)
    assert np.isclose(threshold["recall"], 1.0)
    assert np.isclose(threshold["safe_false_positive_rate"], 1.0 / 3.0)
