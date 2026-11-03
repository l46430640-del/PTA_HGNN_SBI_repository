from __future__ import annotations

from dataclasses import replace

import numpy as np

from pta_sbi_hgnn.cosmology import build_cosmology_backend
from pta_sbi_hgnn.grid import build_grids
from pta_sbi_hgnn.lss_field import generate_lss_field



def test_lss_cl_and_cross_shell_diagnostics_are_self_consistent(small_config):
    grids = build_grids(small_config)
    backend = build_cosmology_backend(small_config.cosmology)
    lss = generate_lss_field(small_config, grids, np.random.default_rng(1234), backend)

    assert lss.delta.shape == (small_config.redshift.n_bins, grids.sky.pixel_indices.size)
    assert lss.total_delta.shape == (grids.sky.pixel_indices.size,)
    assert lss.cl_model.shape == (small_config.redshift.n_bins, small_config.lss.ell_max + 1)
    assert lss.cl_cross_model.shape == (
        small_config.redshift.n_bins,
        small_config.redshift.n_bins,
        small_config.lss.ell_max + 1,
    )
    assert lss.shell_correlation_matrix.shape == (small_config.redshift.n_bins, small_config.redshift.n_bins)
    assert np.all(lss.shell_comoving_widths_mpc > 0.0)
    np.testing.assert_allclose(lss.cl_cross_model[:, :, 1:], np.swapaxes(lss.cl_cross_model[:, :, 1:], 0, 1), atol=1.0e-12)
    np.testing.assert_allclose(
        np.diagonal(lss.cl_cross_model, axis1=0, axis2=1).T,
        lss.cl_model,
        rtol=1.0e-12,
        atol=1.0e-12,
    )
    assert np.all(np.linalg.eigvalsh(lss.shell_correlation_matrix) > -1.0e-8)
    assert "total_cl_model" in lss.diagnostics
    assert "realized_shell_correlation" in lss.diagnostics



def test_lss_amplitude_and_shell_correlation_width_change_model_predictions(small_config):
    grids = build_grids(small_config)
    backend = build_cosmology_backend(small_config.cosmology)

    low_amp = generate_lss_field(
        replace(small_config, lss=replace(small_config.lss, amplitude=0.25)),
        grids,
        np.random.default_rng(10),
        backend,
    )
    high_amp = generate_lss_field(
        replace(small_config, lss=replace(small_config.lss, amplitude=0.75)),
        grids,
        np.random.default_rng(10),
        backend,
    )
    narrow_corr = generate_lss_field(
        replace(small_config, lss=replace(small_config.lss, shell_correlation_width=0.4)),
        grids,
        np.random.default_rng(11),
        backend,
    )
    wide_corr = generate_lss_field(
        replace(small_config, lss=replace(small_config.lss, shell_correlation_width=1.5)),
        grids,
        np.random.default_rng(11),
        backend,
    )

    assert np.mean(high_amp.cl_model[:, 1:]) > np.mean(low_amp.cl_model[:, 1:])
    if small_config.redshift.n_bins > 1:
        assert wide_corr.shell_correlation_matrix[0, 1] > narrow_corr.shell_correlation_matrix[0, 1]
