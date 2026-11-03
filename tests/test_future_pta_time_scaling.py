from __future__ import annotations

import numpy as np

from pta_sbi_hgnn.future_pta_time_scaling import (
    classify_scaled_distinguishability,
    information_gain,
)


def test_information_gain_uses_reference_time() -> None:
    gains = information_gain(np.asarray([15.0, 60.0]))
    np.testing.assert_allclose(gains, [1.0, 2.0])


def test_classify_scaled_distinguishability_matches_thresholds() -> None:
    score = np.asarray([1.6, 1.1, 0.8])
    bias = np.asarray([0.8, 1.2, 0.5])
    labels = classify_scaled_distinguishability(score, bias, 1.0)
    assert labels.tolist() == ["distinguishable", "boundary", "mixed"]


def test_classify_scaled_distinguishability_improves_with_gain() -> None:
    score = np.asarray([1.1])
    bias = np.asarray([1.2])
    assert classify_scaled_distinguishability(score, bias, 1.0)[0] == "boundary"
    assert classify_scaled_distinguishability(score, bias, 2.0)[0] == "distinguishable"
