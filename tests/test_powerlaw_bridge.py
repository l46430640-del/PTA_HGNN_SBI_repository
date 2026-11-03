from __future__ import annotations

import numpy as np

from pta_sbi_hgnn.powerlaw_bridge import F_YR_HZ, fit_powerlaw_bridge


def test_fit_powerlaw_bridge_recovers_alpha_and_gamma() -> None:
    frequencies = F_YR_HZ * np.asarray([0.1, 0.2, 0.4, 0.8])
    expected_a = 2.0e-15
    expected_alpha = -2.0 / 3.0
    h_c = expected_a * (frequencies / F_YR_HZ) ** expected_alpha

    fit = fit_powerlaw_bridge(frequencies, h_c)

    assert abs(fit["A"] - expected_a) / expected_a < 1.0e-12
    assert abs(fit["alpha"] - expected_alpha) < 1.0e-12
    assert abs(fit["gamma_cp"] - 13.0 / 3.0) < 1.0e-12


def test_fit_powerlaw_bridge_rejects_nonpositive_only_inputs() -> None:
    frequencies = np.asarray([1.0, 2.0, 3.0])
    h_c = np.asarray([0.0, -1.0, 0.0])

    try:
        fit_powerlaw_bridge(frequencies, h_c)
    except ValueError as exc:
        assert "positive finite" in str(exc)
    else:
        raise AssertionError("Expected ValueError for nonpositive strain inputs.")
