from __future__ import annotations

from dataclasses import replace

import numpy as np

from pta_sbi_hgnn.cosmology import build_cosmology_backend
from pta_sbi_hgnn.grid import build_grids
from pta_sbi_hgnn.lss_field import generate_lss_field
from pta_sbi_hgnn.modulation import apply_lss_modulation
from pta_sbi_hgnn.population_model import compute_population_terms



def test_beta_gamma_mass_cutoff_and_chirp_mass_drive_population_shifts(small_config):
    grids = build_grids(small_config)
    backend = build_cosmology_backend(small_config.cosmology)

    baseline = compute_population_terms(small_config, grids, backend)
    steeper_beta = compute_population_terms(
        replace(small_config, population=replace(small_config.population, beta=small_config.population.beta + 1.0)),
        grids,
        backend,
    )
    stronger_gamma = compute_population_terms(
        replace(small_config, population=replace(small_config.population, gamma=small_config.population.gamma + 1.2)),
        grids,
        backend,
    )
    tighter_cutoff = compute_population_terms(
        replace(small_config, population=replace(small_config.population, M_BH_max=3.0e9)),
        grids,
        backend,
    )
    larger_chirp = compute_population_terms(
        replace(
            small_config,
            population=replace(small_config.population, chirp_mass_fraction=0.7),
        ),
        grids,
        backend,
    )

    baseline_counts = np.sum(baseline.expected_counts_iso, axis=(1, 2))
    beta_counts = np.sum(steeper_beta.expected_counts_iso, axis=(1, 2))
    assert beta_counts[-1] < baseline_counts[-1]

    baseline_low_z = np.sum(baseline.expected_counts_iso[:, 0, :])
    baseline_high_z = np.sum(baseline.expected_counts_iso[:, -1, :])
    stronger_low_z = np.sum(stronger_gamma.expected_counts_iso[:, 0, :])
    stronger_high_z = np.sum(stronger_gamma.expected_counts_iso[:, -1, :])
    assert stronger_low_z / stronger_high_z > baseline_low_z / baseline_high_z

    baseline_high_mass_power = np.sum(baseline.second_moment_iso[:, :, -1])
    cutoff_high_mass_power = np.sum(tighter_cutoff.second_moment_iso[:, :, -1])
    assert cutoff_high_mass_power < baseline_high_mass_power

    assert np.sum(larger_chirp.source_power) > np.sum(baseline.source_power)
    assert "chirp_mass_msun" in baseline.diagnostics
    assert "effective_source_count_iso_per_frequency" in baseline.diagnostics



def test_bias_parameter_controls_angular_modulation_strength(small_config):
    grids = build_grids(small_config)
    backend = build_cosmology_backend(small_config.cosmology)
    population = compute_population_terms(small_config, grids, backend)
    lss = generate_lss_field(small_config, grids, np.random.default_rng(1234), backend)

    low_bias = apply_lss_modulation(population.expected_counts_iso, lss.delta, b_BH=0.1)
    high_bias = apply_lss_modulation(population.expected_counts_iso, lss.delta, b_BH=2.0)

    low_pixel_std = np.std(np.sum(low_bias, axis=(1, 2)), axis=1)
    high_pixel_std = np.std(np.sum(high_bias, axis=(1, 2)), axis=1)
    assert np.all(high_pixel_std >= low_pixel_std)
