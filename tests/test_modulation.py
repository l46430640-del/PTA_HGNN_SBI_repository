from __future__ import annotations

import numpy as np

from pta_sbi_hgnn.grid import build_grids
from pta_sbi_hgnn.modulation import apply_lss_modulation
from pta_sbi_hgnn.population_model import compute_population_terms



def test_zero_bias_recovers_isotropic_population(small_config):
    grids = build_grids(small_config)
    population = compute_population_terms(small_config, grids)
    delta = np.linspace(-0.2, 0.2, grids.redshifts.size * grids.sky.pixel_indices.size).reshape(
        grids.redshifts.size,
        grids.sky.pixel_indices.size,
    )
    modulated = apply_lss_modulation(population.expected_counts_iso, delta, b_BH=0.0)
    reference = np.repeat(population.expected_counts_iso[:, :, :, None], grids.sky.pixel_indices.size, axis=3)
    np.testing.assert_allclose(modulated, reference, rtol=0.0, atol=0.0)
