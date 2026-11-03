import numpy as np

from pta_sbi_hgnn.observable_chain_audit import (
    _block_group_diagnostics,
    _centroid_auc,
    _flatten_feature_block,
    _toa_count_summary,
)


def test_toa_count_summary_uses_counts_and_mask() -> None:
    raw = {
        "toa_counts": np.asarray([[10, 12, 14], [8, 8, 8]], dtype=float),
        "toa_valid_mask": np.asarray(
            [
                [[True] * 5 + [False] * 5, [True] * 6 + [False] * 4, [True] * 7 + [False] * 3],
                [[True] * 8 + [False] * 2, [True] * 8 + [False] * 2, [True] * 8 + [False] * 2],
            ],
            dtype=bool,
        ),
    }
    summary = _toa_count_summary(raw)
    assert summary.shape == (2, 5)
    assert np.isclose(summary[0, 0], 12.0)
    assert np.isclose(summary[0, 1], 10.0)
    assert np.isclose(summary[0, 3], 4.0)
    assert np.isclose(summary[1, 4], 0.8)


def test_flatten_feature_block_flattens_trailing_dimensions() -> None:
    values = np.arange(24, dtype=float).reshape(2, 3, 4)
    flattened = _flatten_feature_block(values)
    assert flattened.shape == (2, 12)
    assert np.allclose(flattened[1], values[1].reshape(-1))


def test_centroid_auc_detects_simple_separation() -> None:
    good = np.asarray([[0.0], [0.1], [0.2], [0.0]], dtype=float)
    bad = np.asarray([[2.0], [2.1], [1.9], [2.2]], dtype=float)
    x = np.concatenate([good, bad], axis=0)
    good_mask = np.asarray([True] * len(good) + [False] * len(bad))
    group_mask = ~good_mask
    auc = _centroid_auc(x, good_mask, group_mask)
    assert auc > 0.95


def test_block_group_diagnostics_reports_shift_and_count() -> None:
    x = np.asarray([[0.0], [0.1], [0.2], [1.5], [1.6]], dtype=float)
    good_mask = np.asarray([True, True, True, False, False])
    group_mask = np.asarray([False, False, False, True, True])
    metrics = _block_group_diagnostics(x, good_mask, group_mask)
    assert metrics["count"] == 2
    assert metrics["centroid_auc"] > 0.9
    assert metrics["shift_norm"] > 5.0
