from __future__ import annotations

import numpy as np

from pta_sbi_hgnn.raw_vs_effective_degeneracy_figure import (
    RAW_PLOT_NAMES,
    _corr_summary,
    _prepare_raw_plot_matrix,
    _project_raw_samples_to_effective,
)


def test_prepare_raw_plot_matrix_uses_log_mass_coordinate() -> None:
    samples = np.array(
        [
            [100.0, 1.0e10, 2.0, 0.5],
            [120.0, 2.0e10, 2.5, 1.0],
        ]
    )
    truth = np.array([110.0, 1.0e11, 2.25, 0.75])

    matrix, truth_vector = _prepare_raw_plot_matrix(samples, truth, ("phi_star", "M_BH_max", "beta", "b_BH"))

    assert matrix.shape == (2, 4)
    assert tuple(RAW_PLOT_NAMES) == ("phi_star", "beta", "ell_M", "b_BH")
    np.testing.assert_allclose(matrix[:, 0], [100.0, 120.0])
    np.testing.assert_allclose(matrix[:, 1], [2.0, 2.5])
    np.testing.assert_allclose(matrix[:, 2], [0.0, np.log10(2.0)])
    np.testing.assert_allclose(matrix[:, 3], [0.5, 1.0])
    np.testing.assert_allclose(truth_vector, [110.0, 2.25, 1.0, 0.75])


def test_corr_summary_reports_strongest_pair_and_standardized_condition() -> None:
    x = np.linspace(-1.0, 1.0, 32)
    matrix = np.column_stack([x, -0.9 * x + 0.01, np.sin(x), np.cos(x)])

    summary = _corr_summary(matrix, ("a", "b", "c", "d"))

    assert summary["max_abs_corr_pair"] in {"a__b", "a__c", "b__c"}
    assert 0.8 <= summary["max_abs_corr"] <= 1.0
    assert np.isfinite(summary["covariance_condition_number"])
    assert len(summary["posterior_std"]) == 4


def test_project_raw_samples_to_effective_is_same_sample_count() -> None:
    samples = np.array(
        [
            [100.0, 1.0e10, 2.0, 0.5],
            [120.0, 2.0e10, 2.5, 1.0],
            [140.0, 1.5e10, 3.0, 1.5],
        ]
    )
    truth = np.array([110.0, 1.0e10, 2.25, 0.75])

    projected, projected_truth = _project_raw_samples_to_effective(
        samples,
        truth,
        ("phi_star", "M_BH_max", "beta", "b_BH"),
    )

    assert projected.shape == (3, 3)
    assert projected_truth.shape == (3,)
    np.testing.assert_allclose(projected[:, 0], samples[:, 2])
    assert np.all(np.isfinite(projected))
