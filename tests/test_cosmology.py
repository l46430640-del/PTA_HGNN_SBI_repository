from __future__ import annotations

import numpy as np

from pta_sbi_hgnn.config import CosmologyConfig
from pta_sbi_hgnn.cosmology import build_cosmology_backend



def test_flat_lcdm_backend_is_monotonic_and_finite():
    backend = build_cosmology_backend(CosmologyConfig())
    redshift = np.linspace(0.0, 2.0, 16)

    hubble = backend.hubble_km_s_mpc(redshift)
    comoving = backend.comoving_distance_mpc(redshift)
    luminosity = backend.luminosity_distance_mpc(redshift)
    volume = backend.differential_comoving_volume_mpc3_per_sr(redshift)
    growth = backend.growth_factor(redshift)

    assert np.all(np.isfinite(hubble))
    assert np.all(np.isfinite(comoving))
    assert np.all(np.isfinite(luminosity))
    assert np.all(np.isfinite(volume))
    assert np.all(np.isfinite(growth))
    assert np.all(np.diff(hubble) > 0.0)
    assert np.all(np.diff(comoving) > 0.0)
    assert np.all(np.diff(luminosity) > 0.0)
    assert np.all(volume[1:] > 0.0)
    assert abs(growth[0] - 1.0) < 5.0e-3
    assert np.all(np.diff(growth) < 0.0)



def test_matter_power_is_positive_and_growth_suppressed_at_high_redshift():
    backend = build_cosmology_backend(CosmologyConfig())
    k_mpc = np.logspace(-3.0, -0.2, 12)

    power_z0 = backend.matter_power_spectrum(k_mpc, 0.0)
    power_z1 = backend.matter_power_spectrum(k_mpc, 1.0)

    assert np.all(power_z0 > 0.0)
    assert np.all(power_z1 > 0.0)
    assert np.all(power_z1 < power_z0)
