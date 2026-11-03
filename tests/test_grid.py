from __future__ import annotations

from dataclasses import replace
import sys

import numpy as np
import pytest

from pta_sbi_hgnn.grid import build_grids


def test_grid_shapes_and_dimensions_are_consistent(small_config):
    grids = build_grids(small_config)
    assert grids.frequencies_hz.shape == (small_config.frequency.n_bins,)
    assert grids.redshifts.shape == (small_config.redshift.n_bins,)
    assert grids.masses_msun.shape == (small_config.mass.n_bins,)
    assert grids.sky.sky_dirs.shape == (12 * small_config.sky.nside**2, 3)
    assert grids.sky.pixel_indices.shape == (12 * small_config.sky.nside**2,)
    np.testing.assert_allclose(
        grids.frequency_bin_log_widths,
        np.full_like(grids.frequency_bin_log_widths, grids.frequency_bin_log_widths[0]),
    )
    np.testing.assert_allclose(
        grids.frequency_bin_log_widths,
        2.0 * np.arcsinh(grids.frequency_bin_widths_hz / (2.0 * grids.frequencies_hz)),
        rtol=1.0e-12,
        atol=1.0e-12,
    )
    np.testing.assert_allclose(np.linalg.norm(grids.sky.sky_dirs, axis=1), 1.0, atol=1.0e-12)


def test_require_healpy_rejects_fallback_grid(small_config, monkeypatch):
    config = replace(
        small_config,
        sky=replace(small_config.sky, use_healpy_if_available=True, require_healpy=True),
    )
    monkeypatch.setitem(sys.modules, "healpy", None)
    with pytest.raises(RuntimeError, match="healpy"):
        build_grids(config)
