from __future__ import annotations

from dataclasses import replace

import numpy as np

from pta_sbi_hgnn.config import (
    ArrayHeterogeneityConfig,
    CommonModeSystematicsConfig,
    DMNoiseConfig,
    RedNoiseConfig,
    ResidualBasisConfig,
    WhiteNoiseConfig,
)
from pta_sbi_hgnn.noise import (
    red_noise_power_spectral_density,
    sample_noise_residuals,
    white_noise_std_seconds,
)
from pta_sbi_hgnn.observation import (
    build_observation_schedules,
    build_pulsar_metadata,
    build_residual_fourier_bases,
)



def _single_pulsar_noise_inputs(
    small_config,
    *,
    n_frequencies: int = 16,
    mean_cadence_days: float = 2.0,
    min_observations: int = 512,
):
    config = replace(
        small_config,
        pulsars=[replace(small_config.pulsars[0], name="P1")],
        observation=replace(
            small_config.observation,
            mean_cadence_days=mean_cadence_days,
            cadence_jitter_fraction=0.1,
            seasonal_gap_duration_days=0.0,
            min_observations=min_observations,
        ),
        residual_basis=ResidualBasisConfig(n_frequencies=n_frequencies),
    )
    rng = np.random.default_rng(config.seed)
    pulsars = build_pulsar_metadata(config.pulsars, config, rng)
    schedules = build_observation_schedules(pulsars, config, rng)
    bases = build_residual_fourier_bases(schedules, config.residual_basis)
    return pulsars, schedules, bases



def test_white_noise_statistics_track_efac_and_equad(small_config):
    pulsars, schedules, bases = _single_pulsar_noise_inputs(small_config)
    quiet_red = RedNoiseConfig(A_red=0.0, gamma_red=4.0, n_red_modes=8)
    baseline_white = WhiteNoiseConfig(sigma_toa=2.0e-7, efac=1.0, equad=0.0)
    boosted_white = WhiteNoiseConfig(sigma_toa=2.0e-7, efac=1.8, equad=3.0e-7)

    baseline = sample_noise_residuals(
        pulsars,
        schedules,
        bases,
        baseline_white,
        quiet_red,
        DMNoiseConfig(enabled=False),
        ArrayHeterogeneityConfig(enabled=False),
        CommonModeSystematicsConfig(),
        np.random.default_rng(1001),
        np.random.default_rng(2001),
    )
    boosted = sample_noise_residuals(
        pulsars,
        schedules,
        bases,
        boosted_white,
        quiet_red,
        DMNoiseConfig(enabled=False),
        ArrayHeterogeneityConfig(enabled=False),
        CommonModeSystematicsConfig(),
        np.random.default_rng(1002),
        np.random.default_rng(2002),
    )

    baseline_expected = white_noise_std_seconds(
        baseline_white.sigma_toa,
        baseline_white.efac,
        baseline_white.equad,
    )
    boosted_expected = white_noise_std_seconds(
        boosted_white.sigma_toa,
        boosted_white.efac,
        boosted_white.equad,
    )
    baseline_observed = np.std(baseline.white_noise[0].residual_seconds, ddof=1)
    boosted_observed = np.std(boosted.white_noise[0].residual_seconds, ddof=1)

    assert boosted_expected > baseline_expected
    assert boosted_observed > baseline_observed
    assert baseline.diagnostics["white_noise_std_seconds_per_pulsar"][0] == baseline_expected
    assert boosted.diagnostics["white_noise_std_seconds_per_pulsar"][0] == boosted_expected
    assert abs(baseline_observed - baseline_expected) / baseline_expected < 0.15
    assert abs(boosted_observed - boosted_expected) / boosted_expected < 0.15



def test_red_noise_is_low_frequency_enhanced_and_seed_reproducible(small_config):
    pulsars, schedules, bases = _single_pulsar_noise_inputs(small_config, n_frequencies=20)
    quiet_white = WhiteNoiseConfig(sigma_toa=1.0e-12, efac=1.0, equad=0.0)
    red_config = RedNoiseConfig(A_red=8.0e-14, gamma_red=4.5, n_red_modes=12)

    draw_a = sample_noise_residuals(
        pulsars,
        schedules,
        bases,
        quiet_white,
        red_config,
        DMNoiseConfig(enabled=False),
        ArrayHeterogeneityConfig(enabled=False),
        CommonModeSystematicsConfig(),
        np.random.default_rng(3210),
        np.random.default_rng(4210),
    )
    draw_b = sample_noise_residuals(
        pulsars,
        schedules,
        bases,
        quiet_white,
        red_config,
        DMNoiseConfig(enabled=False),
        ArrayHeterogeneityConfig(enabled=False),
        CommonModeSystematicsConfig(),
        np.random.default_rng(3210),
        np.random.default_rng(4210),
    )

    np.testing.assert_allclose(draw_a.red_noise[0].residual_seconds, draw_b.red_noise[0].residual_seconds)
    np.testing.assert_allclose(
        draw_a.diagnostics["red_noise_coefficients_seconds"],
        draw_b.diagnostics["red_noise_coefficients_seconds"],
    )

    sampled_psd = draw_a.diagnostics["red_noise_psd_seconds3"][0][: red_config.n_red_modes]
    assert np.all(sampled_psd[:-1] > sampled_psd[1:])

    frequencies_hz = bases[0].frequencies_hz[: red_config.n_red_modes]
    shallow_psd = red_noise_power_spectral_density(
        frequencies_hz,
        A_red=red_config.A_red,
        gamma_red=2.0,
    )
    steep_psd = red_noise_power_spectral_density(
        frequencies_hz,
        A_red=red_config.A_red,
        gamma_red=5.0,
    )
    shallow_ratio = shallow_psd[0] / shallow_psd[-1]
    steep_ratio = steep_psd[0] / steep_psd[-1]

    assert steep_ratio > shallow_ratio > 1.0
    assert np.std(draw_a.red_noise[0].residual_seconds, ddof=1) > 0.0


def test_dm_noise_is_chromatic_and_reproducible(small_config):
    pulsars, schedules, bases = _single_pulsar_noise_inputs(small_config, n_frequencies=20)
    quiet_white = WhiteNoiseConfig(sigma_toa=1.0e-12, efac=1.0, equad=0.0)
    quiet_red = RedNoiseConfig(A_red=0.0, gamma_red=4.0, n_red_modes=8)
    dm_config = DMNoiseConfig(
        enabled=True,
        A_dm=5.0e-14,
        gamma_dm=2.8,
        n_dm_modes=10,
        reference_frequency_mhz=1400.0,
        A_dm_log10_scatter=0.0,
        gamma_dm_scatter=0.0,
    )

    draw_a = sample_noise_residuals(
        pulsars,
        schedules,
        bases,
        quiet_white,
        quiet_red,
        dm_config,
        ArrayHeterogeneityConfig(enabled=False),
        CommonModeSystematicsConfig(),
        np.random.default_rng(5550),
        np.random.default_rng(6550),
    )
    draw_b = sample_noise_residuals(
        pulsars,
        schedules,
        bases,
        quiet_white,
        quiet_red,
        dm_config,
        ArrayHeterogeneityConfig(enabled=False),
        CommonModeSystematicsConfig(),
        np.random.default_rng(5550),
        np.random.default_rng(6550),
    )

    np.testing.assert_allclose(draw_a.dm_noise[0].residual_seconds, draw_b.dm_noise[0].residual_seconds)
    np.testing.assert_allclose(
        draw_a.diagnostics["dm_noise_coefficients_seconds"],
        draw_b.diagnostics["dm_noise_coefficients_seconds"],
    )
    assert np.std(draw_a.dm_noise[0].residual_seconds, ddof=1) > 0.0

    chromatic_weight = schedules[0].observing_frequency_mhz ** -2.0
    correlation = np.corrcoef(np.abs(draw_a.dm_noise[0].residual_seconds), chromatic_weight)[0, 1]
    assert correlation > 0.15
    assert draw_a.diagnostics["dm_noise_slow_rms_seconds_per_pulsar"][0] > 0.0
    assert draw_a.diagnostics["dm_noise_fast_rms_seconds_per_pulsar"][0] > 0.0
    assert draw_a.diagnostics["dm_solar_wind_rms_seconds_per_pulsar"][0] > 0.0


def test_dm_events_and_jumps_create_nonstationary_chromatic_structure(small_config):
    pulsars, schedules, bases = _single_pulsar_noise_inputs(
        small_config,
        n_frequencies=20,
        mean_cadence_days=5.0,
        min_observations=256,
    )
    quiet_white = WhiteNoiseConfig(sigma_toa=1.0e-12, efac=1.0, equad=0.0)
    quiet_red = RedNoiseConfig(A_red=0.0, gamma_red=4.0, n_red_modes=8)
    dm_config = DMNoiseConfig(
        enabled=True,
        A_dm=0.0,
        gamma_dm=2.8,
        n_dm_modes=8,
        A_dm_slow=0.0,
        gamma_dm_slow=3.4,
        n_dm_modes_slow=6,
        A_dm_fast=0.0,
        gamma_dm_fast=1.7,
        n_dm_modes_fast=6,
        solar_wind_enabled=True,
        solar_wind_amplitude_seconds=2.0e-7,
        dm_event_rate_per_year=0.8,
        dm_event_amplitude_seconds=4.0e-7,
        dm_event_duration_days=35.0,
        dm_jump_rate_per_year=0.5,
        dm_jump_amplitude_seconds=2.5e-7,
        A_dm_log10_scatter=0.0,
        gamma_dm_scatter=0.0,
    )

    draw = sample_noise_residuals(
        pulsars,
        schedules,
        bases,
        quiet_white,
        quiet_red,
        dm_config,
        ArrayHeterogeneityConfig(enabled=False),
        CommonModeSystematicsConfig(),
        np.random.default_rng(7770),
        np.random.default_rng(8770),
    )

    dm_series = draw.dm_noise[0].residual_seconds
    frequency_weight = schedules[0].observing_frequency_mhz ** -2.0
    correlation = np.corrcoef(np.abs(dm_series), frequency_weight)[0, 1]

    assert correlation > 0.10
    assert draw.diagnostics["dm_solar_wind_rms_seconds_per_pulsar"][0] > 0.0
    assert draw.diagnostics["dm_event_rms_seconds_per_pulsar"][0] > 0.0
    assert draw.diagnostics["dm_jump_rms_seconds_per_pulsar"][0] > 0.0
    assert np.max(np.abs(np.diff(dm_series))) > 0.0


def test_common_mode_systematics_include_backend_and_visibility_coupling(small_config):
    config = replace(
        small_config,
        pulsars=[
            replace(small_config.pulsars[0], name="LowLat", lon_deg=20.0, lat_deg=6.0),
            replace(small_config.pulsars[1], name="HighLat", lon_deg=120.0, lat_deg=82.0),
        ],
        observation=replace(
            small_config.observation,
            multi_band_epoch_fraction=0.9,
            max_bands_per_epoch=3,
            interband_offset_days=1.0,
            min_observations=128,
        ),
        residual_basis=ResidualBasisConfig(n_frequencies=20),
    )
    rng = np.random.default_rng(config.seed)
    pulsars = build_pulsar_metadata(config.pulsars, config, rng)
    schedules = build_observation_schedules(pulsars, config, rng)
    bases = build_residual_fourier_bases(schedules, config.residual_basis)
    quiet_white = WhiteNoiseConfig(sigma_toa=1.0e-12, efac=1.0, equad=0.0)
    quiet_red = RedNoiseConfig(A_red=0.0, gamma_red=4.0, n_red_modes=8)
    common_config = CommonModeSystematicsConfig(
        clock_enabled=True,
        clock_A_red=8.0e-15,
        clock_gamma_red=4.3,
        clock_n_modes=10,
        ephemeris_enabled=True,
        ephemeris_A_red=7.0e-15,
        ephemeris_gamma_red=4.3,
        ephemeris_n_modes=10,
        ephemeris_velocity_A_red=5.0e-15,
        ephemeris_velocity_gamma_red=4.3,
        ephemeris_velocity_n_modes=8,
        ephemeris_acceleration_A_red=3.0e-15,
        ephemeris_acceleration_gamma_red=4.3,
        ephemeris_acceleration_n_modes=6,
        ephemeris_orbital_amplitude_seconds=1.0e-7,
        ephemeris_jupiter_amplitude_seconds=7.0e-8,
        ephemeris_saturn_amplitude_seconds=4.0e-8,
        ephemeris_uranus_amplitude_seconds=2.5e-8,
        ephemeris_neptune_amplitude_seconds=2.0e-8,
        ephemeris_ssb_breathing_amplitude_seconds=3.0e-8,
        ephemeris_planet_drift_fraction=0.12,
        ephemeris_earth_orbit_sideband_ratio=0.2,
        backend_enabled=True,
        backend_A_red=7.0e-15,
        backend_gamma_red=3.5,
        backend_n_modes=8,
        backend_step_amplitude_seconds=1.5e-7,
        backend_drift_amplitude_seconds=1.0e-7,
        backend_segment_drift_amplitude_seconds=8.0e-8,
        backend_band_event_amplitude_seconds=7.0e-8,
        backend_switch_rate_per_year=0.4,
        backend_band_scaling_power=1.2,
        backend_crossband_coupling_fraction=0.25,
        backend_history_regularization_years=0.7,
        backend_era_overlap_fraction=0.3,
        band_common_chromatic_enabled=True,
        band_common_chromatic_amplitude_seconds=6.0e-8,
        band_common_chromatic_spectral_index=2.0,
        band_common_chromatic_drift_amplitude_seconds=3.0e-8,
        visibility_sampling_irregularity_power=0.8,
        visibility_history_power=0.9,
        visibility_floor=0.1,
    )

    draw = sample_noise_residuals(
        pulsars,
        schedules,
        bases,
        quiet_white,
        quiet_red,
        DMNoiseConfig(enabled=False),
        ArrayHeterogeneityConfig(enabled=False),
        common_config,
        np.random.default_rng(9010),
        np.random.default_rng(10010),
    )

    assert np.std(draw.ephemeris_noise[0].residual_seconds, ddof=1) > 0.0
    assert np.std(draw.backend_noise[0].residual_seconds, ddof=1) > 0.0
    assert draw.diagnostics["backend_band_centers_mhz"].shape[0] >= 2
    assert draw.diagnostics["backend_noise_coefficients_seconds"].shape[1] == draw.diagnostics["backend_band_centers_mhz"].shape[0]
    assert draw.diagnostics["ephemeris_acceleration_noise_coefficients_seconds"].shape[0] == 3
    assert draw.diagnostics["systematics_visibility_weight_per_pulsar"][0] != draw.diagnostics["systematics_visibility_weight_per_pulsar"][1]
    assert draw.diagnostics["backend_noise_rms_seconds_per_pulsar"][0] != draw.diagnostics["backend_noise_rms_seconds_per_pulsar"][1]
    assert np.all(draw.diagnostics["backend_history_rms_seconds_per_pulsar"] > 0.0)
    assert np.all(draw.diagnostics["backend_era_history_rms_seconds_per_pulsar"] > 0.0)
    assert np.all(draw.diagnostics["band_common_chromatic_rms_seconds_per_pulsar"] > 0.0)
    assert np.all(draw.diagnostics["band_common_chromatic_drift_rms_seconds_per_pulsar"] > 0.0)
    assert draw.diagnostics["band_common_chromatic_enabled"]
    assert draw.diagnostics["backend_crossband_coupling_fraction"] > 0.0
    assert draw.diagnostics["ephemeris_planet_drift_fraction"] > 0.0
    assert draw.diagnostics["ephemeris_earth_orbit_sideband_ratio"] > 0.0
    assert draw.diagnostics["systematics_era_edges_mjd"].shape[0] >= 2


def test_backend_history_and_band_common_chromatic_track_band_and_sampling_structure(small_config):
    config = replace(
        small_config,
        pulsars=[
            replace(small_config.pulsars[0], name="DenseLowLat", lon_deg=15.0, lat_deg=5.0),
            replace(small_config.pulsars[1], name="SparseHighLat", lon_deg=120.0, lat_deg=80.0),
        ],
        observation=replace(
            small_config.observation,
            multi_band_epoch_fraction=0.95,
            max_bands_per_epoch=3,
            interband_offset_days=1.5,
            mean_cadence_days=18.0,
            min_observations=128,
        ),
        array_heterogeneity=ArrayHeterogeneityConfig(
            enabled=True,
            cadence_fractional_scatter=0.45,
            cadence_jitter_scatter=0.25,
            seasonal_gap_start_scatter_days=25.0,
            seasonal_gap_duration_scatter_days=18.0,
            sigma_toa_log10_scatter=0.0,
            equad_log10_scatter=0.0,
            A_red_log10_scatter=0.0,
            gamma_red_scatter=0.0,
        ),
        residual_basis=ResidualBasisConfig(n_frequencies=20),
    )
    rng = np.random.default_rng(config.seed)
    pulsars = build_pulsar_metadata(config.pulsars, config, rng)
    schedules = build_observation_schedules(pulsars, config, rng)
    bases = build_residual_fourier_bases(schedules, config.residual_basis)
    common_config = CommonModeSystematicsConfig(
        clock_enabled=False,
        ephemeris_enabled=False,
        backend_enabled=True,
        backend_A_red=8.0e-15,
        backend_gamma_red=3.4,
        backend_n_modes=10,
        backend_step_amplitude_seconds=1.2e-7,
        backend_drift_amplitude_seconds=9.0e-8,
        backend_segment_drift_amplitude_seconds=9.0e-8,
        backend_band_event_amplitude_seconds=1.0e-7,
        backend_switch_rate_per_year=0.6,
        backend_band_scaling_power=1.4,
        backend_crossband_coupling_fraction=0.3,
        backend_history_regularization_years=0.5,
        backend_era_overlap_fraction=0.35,
        band_common_chromatic_enabled=True,
        band_common_chromatic_amplitude_seconds=7.0e-8,
        band_common_chromatic_spectral_index=2.3,
        band_common_chromatic_drift_amplitude_seconds=4.0e-8,
        visibility_floor=0.1,
        visibility_sampling_irregularity_power=1.0,
        visibility_history_power=1.0,
    )

    draw = sample_noise_residuals(
        pulsars,
        schedules,
        bases,
        WhiteNoiseConfig(sigma_toa=1.0e-12, efac=1.0, equad=0.0),
        RedNoiseConfig(A_red=0.0, gamma_red=4.0, n_red_modes=8),
        DMNoiseConfig(enabled=False),
        config.array_heterogeneity,
        common_config,
        np.random.default_rng(11010),
        np.random.default_rng(12010),
    )

    backend_rms = draw.diagnostics["backend_noise_rms_seconds_per_pulsar"]
    visibility = draw.diagnostics["systematics_visibility_weight_per_pulsar"]
    band_chromatic_rms = draw.diagnostics["band_common_chromatic_rms_seconds_per_pulsar"]

    assert np.all(backend_rms > 0.0)
    assert np.all(band_chromatic_rms > 0.0)
    assert visibility[0] != visibility[1]
    assert backend_rms[0] != backend_rms[1]
    assert draw.diagnostics["backend_band_centers_mhz"].shape[0] >= 2
    assert draw.diagnostics["backend_history_regularization_years"] == common_config.backend_history_regularization_years
    assert draw.diagnostics["backend_era_overlap_fraction"] == common_config.backend_era_overlap_fraction
    assert draw.diagnostics["band_common_chromatic_spectral_index"] == common_config.band_common_chromatic_spectral_index
    assert np.all(draw.diagnostics["backend_era_history_rms_seconds_per_pulsar"] > 0.0)
    assert np.all(draw.diagnostics["band_common_chromatic_drift_rms_seconds_per_pulsar"] > 0.0)
