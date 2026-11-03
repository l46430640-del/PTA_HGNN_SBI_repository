from __future__ import annotations

import numpy as np

from pta_sbi_hgnn.parameter_response_figure import MEffContext, m_eff_track_points, summarize_population_response


def test_m_eff_track_preserves_baseline_at_zero_delta() -> None:
    context = MEffContext(phi_mean=100.0, phi_std=20.0, logm_mean=0.1, logm_std=0.2)
    points = m_eff_track_points(
        baseline_phi_star=120.0,
        baseline_m_bh_max=1.0e10,
        context=context,
        delta_values=np.asarray([0.0], dtype=float),
    )
    point = points[0]
    assert abs(point["phi_star"] - 120.0) < 1.0e-10
    assert abs(point["M_BH_max"] - 1.0e10) / 1.0e10 < 1.0e-10


def test_summarize_population_response_extracts_expected_metrics() -> None:
    class DummyResult:
        diagnostics = {
            "second_moment_per_frequency": np.asarray([2.0, 1.0, 0.5], dtype=float),
            "dominant_fraction_iso_per_frequency": np.asarray([0.1, 0.2, 0.3], dtype=float),
            "expected_counts_total_on_sky": np.asarray([42.0], dtype=float),
        }

    summary = summarize_population_response(DummyResult())
    assert summary["integrated_strain_power"] == 3.5
    assert abs(summary["high_frequency_fraction"] - (0.5 / 3.5)) < 1.0e-12
    assert summary["bright_source_dominance"] == 0.3
    assert summary["expected_counts_total_on_sky"] == 42.0
