from __future__ import annotations

from dataclasses import replace

import numpy as np

from pta_sbi_hgnn.background_sampler import _residual_variance_per_pixel, sample_background_residuals
from pta_sbi_hgnn.config import OutputConfig, PrototypeConfig, ResidualBasisConfig, WhiteNoiseConfig, load_config
from pta_sbi_hgnn.grid import build_grids, unit_vector_from_lonlat
from pta_sbi_hgnn.residuals import (
    interpolate_frequency_series,
    project_complex_sky_coefficients,
    sample_complex_gaussian_coefficients,
    shared_residual_frequency_grid,
)
from pta_sbi_hgnn.observation import (
    build_observation_schedules,
    build_pulsar_metadata,
    build_residual_fourier_bases,
)
from pta_sbi_hgnn.pipeline import residual_cross_statistic, run_pipeline
from pta_sbi_hgnn.pta_response import hellings_downs_matrix, project_background_map
from pta_sbi_hgnn.timing_model import build_timing_model, build_timing_models, project_post_fit_component, project_post_fit_residual
from pta_sbi_hgnn.types import ResidualTimeseries



def _legacy_independent_earth_pulsar_cross_proxy(
    background_map,
    source_frequencies_hz,
    bases,
    pulsars,
    sky_dirs,
    rng,
):
    residual_frequencies_hz = shared_residual_frequency_grid(bases)
    variance_per_pixel = _residual_variance_per_pixel(
        background_map,
        source_frequencies_hz,
        residual_frequencies_hz,
    )
    pulsar_dirs = np.stack([pulsar.direction_unit_vector for pulsar in pulsars], axis=0)
    earth_plus = sample_complex_gaussian_coefficients(variance_per_pixel, rng)
    earth_cross = sample_complex_gaussian_coefficients(variance_per_pixel, rng)
    earth_coefficients = project_complex_sky_coefficients(earth_plus, earth_cross, pulsar_dirs, sky_dirs)

    propagation_dirs = -np.asarray(sky_dirs, dtype=float)
    pulsar_coefficients = np.zeros_like(earth_coefficients)
    for index, pulsar in enumerate(pulsars):
        pulsar_plus = sample_complex_gaussian_coefficients(variance_per_pixel, rng)
        pulsar_cross = sample_complex_gaussian_coefficients(variance_per_pixel, rng)
        delays = pulsar.distance_seconds * np.maximum(1.0 + propagation_dirs @ pulsar.direction_unit_vector, 0.0)
        delay_phase = np.exp(-1j * 2.0 * np.pi * residual_frequencies_hz[:, None] * delays[None, :])
        pulsar_coefficients[:, index] = project_complex_sky_coefficients(
            pulsar_plus * delay_phase,
            pulsar_cross * delay_phase,
            pulsar.direction_unit_vector[None, :],
            sky_dirs,
        )[:, 0]
    return np.einsum("fi,fj->fij", earth_coefficients, np.conjugate(pulsar_coefficients)).real


def _series_cross_statistic(component):
    n_pulsars = len(component)
    max_toas = max((item.residual_seconds.size for item in component), default=0)
    values = np.zeros((n_pulsars, max_toas), dtype=float)
    toa_seconds = np.zeros((n_pulsars, max_toas), dtype=float)
    valid_mask = np.zeros((n_pulsars, max_toas), dtype=bool)
    for index, item in enumerate(component):
        n_toas = item.residual_seconds.size
        values[index, :n_toas] = item.residual_seconds
        toa_seconds[index, :n_toas] = item.toa_seconds
        valid_mask[index, :n_toas] = True
    return residual_cross_statistic(values, toa_seconds, valid_mask)


def test_residual_frequency_grid_is_distinct_from_source_grid(small_config):
    config = replace(
        small_config,
        residual_basis=ResidualBasisConfig(n_frequencies=5),
    )
    rng = np.random.default_rng(config.seed)
    pulsars = build_pulsar_metadata(config.pulsars, config, rng)
    schedules = build_observation_schedules(pulsars, config, rng)
    bases = build_residual_fourier_bases(schedules, config.residual_basis)

    source_grid = config.frequency.min_hz * (
        config.frequency.max_hz / config.frequency.min_hz
    ) ** (np.arange(config.frequency.n_bins) / (config.frequency.n_bins - 1))
    assert bases[0].frequencies_hz.shape == (config.residual_basis.n_frequencies,)
    assert not np.array_equal(source_grid, bases[0].frequencies_hz)
    overlap = min(source_grid.size, bases[0].frequencies_hz.size)
    assert not np.allclose(
        source_grid[:overlap],
        bases[0].frequencies_hz[:overlap],
        rtol=1.0e-12,
        atol=0.0,
    )



def test_observation_schedules_are_reproducible_monotonic_and_reasonable(small_config):
    config = replace(
        small_config,
        observation=replace(
            small_config.observation,
            multi_band_epoch_fraction=0.7,
            max_bands_per_epoch=2,
            interband_offset_days=1.2,
        ),
    )
    rng_a = np.random.default_rng(config.seed)
    rng_b = np.random.default_rng(config.seed)

    pulsars_a = build_pulsar_metadata(config.pulsars, config, rng_a)
    pulsars_b = build_pulsar_metadata(config.pulsars, config, rng_b)
    schedules_a = build_observation_schedules(pulsars_a, config, rng_a)
    schedules_b = build_observation_schedules(pulsars_b, config, rng_b)

    assert len(schedules_a) == len(config.pulsars)
    for schedule_a, schedule_b in zip(schedules_a, schedules_b, strict=True):
        np.testing.assert_allclose(schedule_a.toa_mjd, schedule_b.toa_mjd)
        assert schedule_a.toa_mjd.size >= config.observation.min_observations
        assert np.all(np.diff(schedule_a.toa_mjd) > 0.0)
        assert schedule_a.toa_mjd[0] >= config.observation.start_mjd
        assert schedule_a.toa_mjd[-1] <= config.observation.end_mjd
        assert schedule_a.observing_frequency_mhz.shape == schedule_a.toa_mjd.shape
        assert np.all(schedule_a.observing_frequency_mhz > 0.0)
        assert schedule_a.toa_mjd.size >= config.observation.min_observations
        assert np.unique(schedule_a.observing_frequency_mhz.round(0)).size >= 2
        assert np.min(np.diff(schedule_a.toa_mjd)) < config.observation.mean_cadence_days * 0.25



def test_timing_projector_removes_quadratic_polynomial_components(small_config):
    rng = np.random.default_rng(small_config.seed)
    pulsar = build_pulsar_metadata(small_config.pulsars[:1], small_config, rng)[0]
    schedule = build_observation_schedules([pulsar], small_config, rng)[0]
    timing_model = build_timing_model(schedule, pulsar, small_config.timing_model)

    dt_years = timing_model.design_matrix[:, 1]
    polynomial = 3.0 - 1.5 * dt_years + 0.75 * dt_years**2
    projected = project_post_fit_residual(polynomial, timing_model)

    assert np.linalg.norm(projected) < 1.0e-10
    assert np.linalg.norm(timing_model.projector @ timing_model.design_matrix) < 1.0e-10


def test_timing_projector_removes_annual_and_dm_basis_components(small_config):
    config = replace(
        small_config,
        observation=replace(
            small_config.observation,
            multi_band_epoch_fraction=0.9,
            max_bands_per_epoch=3,
            interband_offset_days=1.0,
        ),
        timing_model=replace(
            small_config.timing_model,
            model_mismatch_enabled=False,
        ),
    )
    rng = np.random.default_rng(config.seed)
    pulsar = build_pulsar_metadata(config.pulsars[:1], config, rng)[0]
    schedule = build_observation_schedules([pulsar], config, rng)[0]
    timing_model = build_timing_model(schedule, pulsar, config.timing_model)

    dt_years = (schedule.toa_seconds - timing_model.reference_time_seconds) / (365.25 * 86400.0)
    annual = 2.0 * np.sin(2.0 * np.pi * dt_years) - 0.5 * np.cos(2.0 * np.pi * dt_years)
    chromatic = (schedule.observing_frequency_mhz / config.timing_model.dm_reference_frequency_mhz) ** -2.0
    dm_polynomial = chromatic * (1.2 - 0.3 * dt_years + 0.1 * dt_years**2)
    dm_annual = chromatic * (0.8 * np.sin(2.0 * np.pi * dt_years) + 0.4 * np.cos(2.0 * np.pi * dt_years))
    projected = project_post_fit_residual(annual + dm_polynomial + dm_annual, timing_model)

    assert np.linalg.norm(projected) < 1.0e-10



def test_timing_projector_reduces_but_does_not_annihilate_stochastic_structure(small_config):
    rng = np.random.default_rng(small_config.seed)
    pulsar = build_pulsar_metadata(small_config.pulsars[:1], small_config, rng)[0]
    schedule = build_observation_schedules([pulsar], small_config, rng)[0]
    timing_model = build_timing_model(schedule, pulsar, small_config.timing_model)

    stochastic = rng.normal(loc=0.0, scale=1.0, size=schedule.toa_seconds.size)
    projected = project_post_fit_residual(stochastic, timing_model)
    ratio = np.linalg.norm(projected) / np.linalg.norm(stochastic)

    assert 0.5 < ratio < 1.0


def test_timing_model_complexity_varies_across_pulsars_and_tracks_geometry(small_config):
    config = replace(
        small_config,
        pulsars=[
            replace(small_config.pulsars[0], name="LowLat", lon_deg=15.0, lat_deg=5.0),
            replace(small_config.pulsars[1], name="HighLat", lon_deg=120.0, lat_deg=82.0),
        ],
        observation=replace(
            small_config.observation,
            start_mjd=53000.0,
            end_mjd=57500.0,
            multi_band_epoch_fraction=0.8,
            max_bands_per_epoch=3,
            interband_offset_days=1.0,
        ),
        timing_model=replace(
            small_config.timing_model,
            model_mismatch_enabled=False,
            proper_motion_min_span_years=2.0,
            parallax_min_span_years=1.0,
            parallax_geometry_floor=0.2,
        ),
    )
    rng = np.random.default_rng(config.seed)
    pulsars = build_pulsar_metadata(config.pulsars, config, rng)
    schedules = build_observation_schedules(pulsars, config, rng)
    models = [build_timing_model(schedule, pulsar, config.timing_model) for schedule, pulsar in zip(schedules, pulsars, strict=True)]

    assert models[0].design_matrix.shape[1] > models[1].design_matrix.shape[1]
    assert "parallax_sine_2annual" in models[0].basis_labels
    assert "parallax_sine_2annual" not in models[1].basis_labels


def test_timing_model_mismatch_leaves_expected_chromatic_annual_leakage(small_config):
    config = replace(
        small_config,
        observation=replace(
            small_config.observation,
            multi_band_epoch_fraction=0.9,
            max_bands_per_epoch=3,
            interband_offset_days=1.0,
        ),
        timing_model=replace(
            small_config.timing_model,
            model_mismatch_enabled=True,
            mismatch_drop_dm_annual_probability=1.0,
            mismatch_drop_position_probability=0.0,
            mismatch_drop_proper_motion_probability=0.0,
            mismatch_drop_parallax_probability=0.0,
        ),
    )
    rng = np.random.default_rng(config.seed)
    pulsar = build_pulsar_metadata(config.pulsars[:1], config, rng)[0]
    schedule = build_observation_schedules([pulsar], config, rng)[0]
    timing_model = build_timing_model(schedule, pulsar, config.timing_model)

    dt_years = (schedule.toa_seconds - timing_model.reference_time_seconds) / (365.25 * 86400.0)
    chromatic = (schedule.observing_frequency_mhz / config.timing_model.dm_reference_frequency_mhz) ** -2.0
    dm_annual = chromatic * (1.1 * np.sin(2.0 * np.pi * dt_years) - 0.6 * np.cos(2.0 * np.pi * dt_years))
    projected = project_post_fit_residual(dm_annual, timing_model)
    retention_ratio = np.linalg.norm(projected) / np.linalg.norm(dm_annual)

    assert "dm_annual_sine" in timing_model.omitted_basis_labels
    assert "dm_annual_cosine" in timing_model.omitted_basis_labels
    assert retention_ratio > 0.2


def test_single_band_schedule_does_not_trigger_dm_annual_fit(small_config):
    config = replace(
        small_config,
        observation=replace(
            small_config.observation,
            radio_band_centers_mhz=(1400.0,),
            multi_band_epoch_fraction=0.0,
            max_bands_per_epoch=1,
            interband_offset_days=0.0,
        ),
        timing_model=replace(
            small_config.timing_model,
            model_mismatch_enabled=False,
            dm_annual_min_band_count=2,
        ),
    )
    rng = np.random.default_rng(config.seed)
    pulsar = build_pulsar_metadata(config.pulsars[:1], config, rng)[0]
    schedule = build_observation_schedules([pulsar], config, rng)[0]
    timing_model = build_timing_model(schedule, pulsar, config.timing_model)

    assert schedule.nominal_band_count == 1
    assert "dm_annual_sine" not in timing_model.basis_labels


def test_timing_projector_removes_spin_cubic_and_binary_basis_components(small_config):
    config = replace(
        small_config,
        observation=replace(
            small_config.observation,
            start_mjd=53000.0,
            end_mjd=57500.0,
        ),
        timing_model=replace(
            small_config.timing_model,
            model_mismatch_enabled=False,
            fit_spin_second_derivative_terms=True,
            spin_second_derivative_min_span_years=1.0,
            fit_binary_orbital_terms=True,
            binary_min_span_years=0.1,
        ),
    )
    rng = np.random.default_rng(config.seed)
    pulsar = build_pulsar_metadata(config.pulsars[:1], config, rng)[0]
    schedule = build_observation_schedules([pulsar], config, rng)[0]
    timing_model = build_timing_model(schedule, pulsar, config.timing_model)

    coefficients = {
        "spin_frequency_second_derivative": 0.4,
        "binary_orbit_sine": -1.2,
        "binary_orbit_cosine": 0.9,
        "binary_ecc_sine_2phi": 0.5,
    }
    synthetic = np.zeros(schedule.toa_seconds.size, dtype=float)
    for label, amplitude in coefficients.items():
        column = timing_model.design_matrix[:, timing_model.basis_labels.index(label)]
        synthetic += amplitude * column

    projected = project_post_fit_residual(synthetic, timing_model)
    assert np.linalg.norm(projected) < 1.0e-10


def test_timing_model_includes_richer_binary_parameter_family(small_config):
    config = replace(
        small_config,
        observation=replace(small_config.observation, start_mjd=53000.0, end_mjd=59000.0),
        timing_model=replace(
            small_config.timing_model,
            model_mismatch_enabled=False,
            fit_binary_orbital_terms=True,
            fit_binary_eccentric_harmonic_terms=True,
            fit_binary_period_drift_terms=True,
            fit_binary_shapiro_harmonic_terms=True,
            fit_binary_annual_sideband_terms=True,
            binary_min_span_years=0.1,
            binary_period_drift_min_span_years=0.5,
            binary_sideband_min_span_years=0.5,
        ),
    )
    rng = np.random.default_rng(config.seed)
    pulsar = build_pulsar_metadata(config.pulsars[:1], config, rng)[0]
    schedule = build_observation_schedules([pulsar], config, rng)[0]
    timing_model = build_timing_model(schedule, pulsar, config.timing_model)

    for label in (
        "binary_orbit_sine_t",
        "binary_orbit_cosine_t",
        "binary_ecc_sine_2phi_t",
        "binary_ecc_cosine_2phi_t",
        "binary_shapiro_sine_3phi",
        "binary_shapiro_cosine_3phi",
        "binary_orbit_sine_plus_annual",
        "binary_orbit_cosine_plus_annual",
        "binary_orbit_sine_minus_annual",
        "binary_orbit_cosine_minus_annual",
    ):
        assert label in timing_model.basis_labels


def test_timing_model_astrometric_prior_has_offdiagonal_covariance_structure(small_config):
    config = replace(
        small_config,
        observation=replace(small_config.observation, start_mjd=53000.0, end_mjd=59000.0),
        timing_model=replace(
            small_config.timing_model,
            model_mismatch_enabled=False,
            prior_strength=1.0,
            astrometric_correlation_strength=0.5,
            binary_correlation_strength=0.4,
            spin_correlation_strength=0.2,
            cross_family_correlation_strength=0.15,
            proper_motion_min_span_years=1.0,
            parallax_min_span_years=0.5,
            parallax_geometry_floor=0.0,
            binary_min_span_years=0.1,
            binary_period_drift_min_span_years=0.5,
            binary_sideband_min_span_years=0.5,
        ),
    )
    rng = np.random.default_rng(config.seed)
    pulsar = build_pulsar_metadata(config.pulsars[:1], config, rng)[0]
    schedule = build_observation_schedules([pulsar], config, rng)[0]
    timing_model = build_timing_model(schedule, pulsar, config.timing_model)
    index_map = {label: idx for idx, label in enumerate(timing_model.basis_labels)}

    assert abs(timing_model.prior_precision_matrix[index_map["position_error_sine"], index_map["proper_motion_sine_t"]]) > 0.0
    assert abs(timing_model.prior_precision_matrix[index_map["position_error_cosine"], index_map["proper_motion_cosine_t"]]) > 0.0
    assert abs(timing_model.prior_precision_matrix[index_map["proper_motion_sine_t"], index_map["parallax_sine_2annual"]]) > 0.0
    assert abs(timing_model.prior_precision_matrix[index_map["spin_down"], index_map["spin_frequency_second_derivative"]]) > 0.0
    assert timing_model.prior_precision_matrix[index_map["position_error_sine"], index_map["binary_orbit_sine_plus_annual"]] != 0.0


def test_timing_fit_weights_track_white_noise_hyperparameters(small_config):
    config = replace(
        small_config,
        observation=replace(
            small_config.observation,
            radio_band_centers_mhz=(700.0, 1400.0, 3100.0),
            multi_band_epoch_fraction=0.8,
            max_bands_per_epoch=3,
            interband_offset_days=1.0,
        ),
    )
    rng = np.random.default_rng(config.seed)
    pulsar = build_pulsar_metadata(config.pulsars[:1], config, rng)[0]
    schedule = build_observation_schedules([pulsar], config, rng)[0]
    quiet = build_timing_model(schedule, pulsar, config.timing_model, WhiteNoiseConfig(sigma_toa=2.0e-7, efac=1.0, equad=0.0))
    loud = build_timing_model(schedule, pulsar, config.timing_model, WhiteNoiseConfig(sigma_toa=2.0e-7, efac=2.0, equad=5.0e-7))

    assert np.median(quiet.fit_weight_diagonal) > np.median(loud.fit_weight_diagonal)


def test_astrometric_basis_bias_can_leave_leakage_without_dropping_block(small_config):
    matched_config = replace(
        small_config,
        observation=replace(small_config.observation, start_mjd=53000.0, end_mjd=59000.0),
        timing_model=replace(
            small_config.timing_model,
            model_mismatch_enabled=False,
            proper_motion_min_span_years=0.5,
            parallax_min_span_years=0.5,
            parallax_geometry_floor=0.0,
        ),
    )
    mismatched_config = replace(
        matched_config,
        timing_model=replace(
            matched_config.timing_model,
            model_mismatch_enabled=True,
            mismatch_drop_position_probability=0.0,
            mismatch_drop_proper_motion_probability=0.0,
            mismatch_drop_parallax_probability=0.0,
            mismatch_astrometric_phase_bias_radians=0.7,
            mismatch_astrometric_frequency_bias_fraction=0.2,
            mismatch_astrometric_mix_fraction=0.4,
        ),
    )
    rng_true = np.random.default_rng(matched_config.seed)
    pulsar = build_pulsar_metadata(matched_config.pulsars[:1], matched_config, rng_true)[0]
    schedule = build_observation_schedules([pulsar], matched_config, rng_true)[0]
    matched_model = build_timing_model(schedule, pulsar, matched_config.timing_model)
    mismatched_model = build_timing_model(schedule, pulsar, mismatched_config.timing_model)

    astrometric = np.zeros(schedule.toa_seconds.size, dtype=float)
    for label, amplitude in (
        ("position_error_sine", 1.0),
        ("proper_motion_sine_t", -0.5),
        ("parallax_sine_2annual", 0.35),
    ):
        column = matched_model.physical_design_matrix[:, matched_model.physical_basis_labels.index(label)]
        astrometric += amplitude * column

    matched_ratio = np.linalg.norm(project_post_fit_residual(astrometric, matched_model)) / np.linalg.norm(astrometric)
    mismatched_ratio = np.linalg.norm(project_post_fit_residual(astrometric, mismatched_model)) / np.linalg.norm(astrometric)

    assert "position_error_sine" not in mismatched_model.omitted_basis_labels
    assert matched_ratio < 1.0e-8
    assert mismatched_ratio > 1.0e-3


def test_joint_array_timing_fit_absorbs_shared_ephemeris_like_modes(small_config):
    config = replace(
        small_config,
        pulsars=[
            replace(small_config.pulsars[0], name="P1", lon_deg=10.0, lat_deg=10.0),
            replace(small_config.pulsars[1], name="P2", lon_deg=120.0, lat_deg=-25.0),
        ],
        timing_model=replace(
            small_config.timing_model,
            model_mismatch_enabled=False,
            joint_array_fit_enabled=True,
            fit_global_ephemeris_annual_terms=True,
        ),
    )
    rng = np.random.default_rng(config.seed)
    pulsars = build_pulsar_metadata(config.pulsars, config, rng)
    schedules = build_observation_schedules(pulsars, config, rng)
    timing_models = build_timing_models(schedules, pulsars, config.timing_model)

    component = []
    for pulsar, schedule in zip(pulsars, schedules, strict=True):
        dt_years = (schedule.toa_seconds - np.mean(schedule.toa_seconds)) / (365.25 * 86400.0)
        annual = 1.7 * np.sin(2.0 * np.pi * dt_years) - 0.6 * np.cos(2.0 * np.pi * dt_years)
        residual = float(pulsar.direction_unit_vector[0]) * annual
        component.append(
            ResidualTimeseries(
                pulsar_name=pulsar.name,
                toa_mjd=schedule.toa_mjd,
                toa_seconds=schedule.toa_seconds,
                residual_seconds=residual,
            )
        )

    projected = project_post_fit_component(component, timing_models)
    joint_design = timing_models[0].joint_design_matrix
    joint_weight = timing_models[0].joint_weight_diagonal
    joint_covariance = timing_models[0].joint_parameter_covariance
    assert joint_design is not None and joint_weight is not None and joint_covariance is not None
    concatenated = np.concatenate([item.residual_seconds for item in component])
    explicit = (
        np.eye(len(concatenated))
        - joint_design @ joint_covariance @ (joint_weight[:, None] * joint_design).T
    ) @ concatenated
    np.testing.assert_allclose(np.concatenate(projected), explicit, rtol=1.0e-11, atol=1.0e-11)
    assert max(np.linalg.norm(item) for item in projected) < 1.0e-6
    assert len(timing_models[0].coupled_projector_row_blocks) == 2
    assert timing_models[0].joint_design_matrix is not None
    assert timing_models[0].joint_parameter_covariance is not None
    assert "global_ephemeris_x_annual_sine" in timing_models[0].shared_basis_labels


def test_timing_model_basis_bias_can_leave_binary_leakage_without_dropping_block(small_config):
    config = replace(
        small_config,
        observation=replace(small_config.observation, start_mjd=53000.0, end_mjd=57500.0),
        timing_model=replace(
            small_config.timing_model,
            model_mismatch_enabled=True,
            mismatch_drop_position_probability=0.0,
            mismatch_drop_proper_motion_probability=0.0,
            mismatch_drop_parallax_probability=0.0,
            mismatch_drop_spin_second_derivative_probability=0.0,
            mismatch_drop_binary_probability=0.0,
            mismatch_drop_dm_annual_probability=0.0,
            fit_binary_orbital_terms=True,
            binary_min_span_years=0.1,
            fit_binary_annual_sideband_terms=True,
            binary_sideband_min_span_years=0.5,
            mismatch_binary_period_bias_fraction=0.0,
            mismatch_binary_sideband_bias_fraction=0.2,
            mismatch_basis_contamination_fraction=0.18,
        ),
    )
    rng = np.random.default_rng(config.seed)
    pulsar = build_pulsar_metadata(config.pulsars[:1], config, rng)[0]
    schedule = build_observation_schedules([pulsar], config, rng)[0]
    timing_model = build_timing_model(schedule, pulsar, config.timing_model)

    true_binary = np.zeros(schedule.toa_seconds.size, dtype=float)
    for label, amplitude in (
        ("binary_orbit_sine", 1.0),
        ("binary_orbit_cosine", -0.6),
        ("binary_ecc_sine_2phi", 0.35),
        ("binary_orbit_sine_plus_annual", 0.25),
    ):
        column = timing_model.physical_design_matrix[:, timing_model.physical_basis_labels.index(label)]
        true_binary += amplitude * column
    projected = project_post_fit_residual(true_binary, timing_model)
    retention_ratio = np.linalg.norm(projected) / np.linalg.norm(true_binary)

    assert "binary_orbit_sine" not in timing_model.omitted_basis_labels
    assert retention_ratio > 1.0e-2



def test_residual_cross_statistic_interpolates_to_shared_overlap_for_asynchronous_toas():
    values = np.array(
        [
            [0.0, 1.0, 2.0],
            [0.5, 1.5, 0.0],
        ],
        dtype=float,
    )
    toa_seconds = np.array(
        [
            [0.0, 1.0, 2.0],
            [0.5, 1.5, 0.0],
        ],
        dtype=float,
    )
    valid_mask = np.array(
        [
            [True, True, True],
            [True, True, False],
        ],
        dtype=bool,
    )

    statistic = residual_cross_statistic(values, toa_seconds, valid_mask)
    expected_cross = (1.5**3 - 0.5**3) / (3.0 * (1.5 - 0.5))

    assert statistic.shape == (2, 2)
    np.testing.assert_allclose(statistic[0, 1], expected_cross, rtol=1.0e-12, atol=1.0e-12)
    np.testing.assert_allclose(statistic[1, 0], expected_cross, rtol=1.0e-12, atol=1.0e-12)



def test_background_earth_term_residual_cross_statistic_tracks_hd_template_in_isotropic_limit(small_config):
    pulsar_dirs = unit_vector_from_lonlat(
        np.array([0.0, 70.0, 150.0, 240.0], dtype=float),
        np.array([25.0, -15.0, 35.0, -20.0], dtype=float),
    )
    config = replace(
        small_config,
        seed=77,
        pulsars=[
            replace(small_config.pulsars[0], name="P1", lon_deg=0.0, lat_deg=25.0),
            replace(small_config.pulsars[1], name="P2", lon_deg=70.0, lat_deg=-15.0),
            replace(small_config.pulsars[2], name="P3", lon_deg=150.0, lat_deg=35.0),
            replace(small_config.pulsars[0], name="P4", lon_deg=240.0, lat_deg=-20.0),
        ],
        residual_basis=ResidualBasisConfig(n_frequencies=64),
    )
    rng = np.random.default_rng(config.seed)
    pulsars = build_pulsar_metadata(config.pulsars, config, rng)
    schedules = build_observation_schedules(pulsars, config, rng)
    bases = build_residual_fourier_bases(schedules, config.residual_basis)
    grids = build_grids(config)

    isotropic_background_map = np.ones((config.frequency.n_bins, grids.sky.sky_dirs.shape[0]), dtype=float)
    realizations = []
    for draw_index in range(48):
        draw_rng = np.random.default_rng(config.seed + draw_index)
        sampled = sample_background_residuals(
            isotropic_background_map,
            grids.frequencies_hz,
            bases,
            pulsars,
            schedules,
            grids.sky.sky_dirs,
            draw_rng,
        )
        earth = sampled["earth"]
        cross = _series_cross_statistic(earth)
        norm = np.sqrt(np.outer(np.diag(cross), np.diag(cross)))
        realizations.append(cross / np.maximum(norm, 1.0e-30))

    empirical = np.mean(np.stack(realizations, axis=0), axis=0)
    hd = hellings_downs_matrix(pulsar_dirs)
    power_cross = project_background_map(
        np.ones((1, grids.sky.sky_dirs.shape[0]), dtype=float),
        pulsar_dirs,
        grids.sky.sky_dirs,
    )[1][0]
    power_norm = power_cross / np.maximum(
        np.sqrt(np.outer(np.diag(power_cross), np.diag(power_cross))),
        1.0e-30,
    )
    mask = ~np.eye(empirical.shape[0], dtype=bool)

    assert np.corrcoef(empirical[mask], hd[mask])[0, 1] > 0.75
    assert np.corrcoef(empirical[mask], power_norm[mask])[0, 1] > 0.75



def test_background_sharedsky_pulsar_term_differs_from_legacy_independent_realizations(small_config):
    config = replace(
        small_config,
        seed=404,
        residual_basis=ResidualBasisConfig(n_frequencies=24),
        pulsars=[
            replace(small_config.pulsars[0], name="P1", lon_deg=10.0, lat_deg=5.0, distance_kpc=0.8),
            replace(small_config.pulsars[1], name="P2", lon_deg=120.0, lat_deg=-20.0, distance_kpc=1.7),
            replace(small_config.pulsars[2], name="P3", lon_deg=250.0, lat_deg=35.0, distance_kpc=3.1),
        ],
    )
    setup_rng = np.random.default_rng(config.seed)
    pulsars = build_pulsar_metadata(config.pulsars, config, setup_rng)
    schedules = build_observation_schedules(pulsars, config, setup_rng)
    bases = build_residual_fourier_bases(schedules, config.residual_basis)
    grids = build_grids(config)
    isotropic_background_map = np.ones((config.frequency.n_bins, grids.sky.sky_dirs.shape[0]), dtype=float)
    offdiag = ~np.eye(len(pulsars), dtype=bool)

    shared_draws = []
    legacy_draws = []
    for draw_index in range(24):
        shared = sample_background_residuals(
            isotropic_background_map,
            grids.frequencies_hz,
            bases,
            pulsars,
            schedules,
            grids.sky.sky_dirs,
            np.random.default_rng(7000 + draw_index),
        )
        shared_draws.append(shared["diagnostics"]["earth_pulsar_coefficient_cross_proxy"])
        legacy_draws.append(
            _legacy_independent_earth_pulsar_cross_proxy(
                isotropic_background_map,
                grids.frequencies_hz,
                bases,
                pulsars,
                grids.sky.sky_dirs,
                np.random.default_rng(7000 + draw_index),
            )
        )

    shared_mean = np.mean(np.stack(shared_draws, axis=0), axis=0)
    legacy_mean = np.mean(np.stack(legacy_draws, axis=0), axis=0)
    shared_offdiag = float(np.mean(np.abs(shared_mean[:, offdiag])))
    legacy_offdiag = float(np.mean(np.abs(legacy_mean[:, offdiag])))

    assert shared_offdiag > 1.3 * max(legacy_offdiag, 1.0e-30)


def test_background_sharedsky_pulsar_term_decoheres_total_relative_to_earth_only(small_config):
    pulsar_dirs = unit_vector_from_lonlat(
        np.array([0.0, 70.0, 150.0, 240.0], dtype=float),
        np.array([25.0, -15.0, 35.0, -20.0], dtype=float),
    )
    config = replace(
        small_config,
        seed=77,
        pulsars=[
            replace(small_config.pulsars[0], name="P1", lon_deg=0.0, lat_deg=25.0, distance_kpc=0.7),
            replace(small_config.pulsars[1], name="P2", lon_deg=70.0, lat_deg=-15.0, distance_kpc=1.3),
            replace(small_config.pulsars[2], name="P3", lon_deg=150.0, lat_deg=35.0, distance_kpc=2.1),
            replace(small_config.pulsars[0], name="P4", lon_deg=240.0, lat_deg=-20.0, distance_kpc=3.4),
        ],
        residual_basis=ResidualBasisConfig(n_frequencies=64),
    )
    rng = np.random.default_rng(config.seed)
    pulsars = build_pulsar_metadata(config.pulsars, config, rng)
    schedules = build_observation_schedules(pulsars, config, rng)
    bases = build_residual_fourier_bases(schedules, config.residual_basis)
    grids = build_grids(config)

    isotropic_background_map = np.ones((config.frequency.n_bins, grids.sky.sky_dirs.shape[0]), dtype=float)
    earth_realizations = []
    total_realizations = []
    earth_auto = []
    total_auto = []
    for draw_index in range(48):
        draw_rng = np.random.default_rng(config.seed + draw_index)
        sampled = sample_background_residuals(
            isotropic_background_map,
            grids.frequencies_hz,
            bases,
            pulsars,
            schedules,
            grids.sky.sky_dirs,
            draw_rng,
        )
        earth_cross = _series_cross_statistic(sampled["earth"])
        total_cross = _series_cross_statistic(sampled["total"])
        earth_auto.append(float(np.mean(np.diag(earth_cross))))
        total_auto.append(float(np.mean(np.diag(total_cross))))
        earth_norm = earth_cross / np.maximum(np.sqrt(np.outer(np.diag(earth_cross), np.diag(earth_cross))), 1.0e-30)
        total_norm = total_cross / np.maximum(np.sqrt(np.outer(np.diag(total_cross), np.diag(total_cross))), 1.0e-30)
        earth_realizations.append(earth_norm)
        total_realizations.append(total_norm)

    empirical_earth = np.mean(np.stack(earth_realizations, axis=0), axis=0)
    empirical_total = np.mean(np.stack(total_realizations, axis=0), axis=0)
    hd = hellings_downs_matrix(pulsar_dirs)
    mask = ~np.eye(empirical_earth.shape[0], dtype=bool)
    earth_corr = float(np.corrcoef(empirical_earth[mask], hd[mask])[0, 1])
    total_corr = float(np.corrcoef(empirical_total[mask], hd[mask])[0, 1])

    assert earth_corr > 0.75
    assert total_corr < earth_corr
    assert float(np.mean(total_auto)) > 0.5 * float(np.mean(earth_auto))


def test_background_sharedsky_component_sum_closure_and_mode_diagnostic(small_config):
    rng = np.random.default_rng(small_config.seed)
    pulsars = build_pulsar_metadata(small_config.pulsars, small_config, rng)
    schedules = build_observation_schedules(pulsars, small_config, rng)
    bases = build_residual_fourier_bases(schedules, small_config.residual_basis)
    grids = build_grids(small_config)
    isotropic_background_map = np.ones((small_config.frequency.n_bins, grids.sky.sky_dirs.shape[0]), dtype=float)

    sampled = sample_background_residuals(
        isotropic_background_map,
        grids.frequencies_hz,
        bases,
        pulsars,
        schedules,
        grids.sky.sky_dirs,
        np.random.default_rng(1234),
    )

    assert sampled["diagnostics"]["pulsar_term_realization_mode"] == "shared_sky_delayed_realization"
    for earth, pulsar, total in zip(sampled["earth"], sampled["pulsar"], sampled["total"], strict=True):
        np.testing.assert_allclose(total.residual_seconds, earth.residual_seconds + pulsar.residual_seconds)



def test_interpolate_frequency_series_preserves_exact_zero_columns():
    source = np.array([1.0, 2.0, 4.0], dtype=float)
    values = np.array(
        [
            [0.0, 1.0],
            [0.0, 4.0],
            [0.0, 16.0],
        ],
        dtype=float,
    )
    target = np.array([1.5, 3.0], dtype=float)

    interpolated = interpolate_frequency_series(source, values, target)

    np.testing.assert_allclose(interpolated[:, 0], 0.0)
    np.testing.assert_allclose(interpolated[:, 1], np.array([2.25, 9.0]), rtol=1.0e-12, atol=1.0e-12)


def test_residual_variance_uses_pixel_integrated_power_without_extra_area():
    source_frequency = np.asarray([1.0, 2.0], dtype=float)
    residual_frequency = np.asarray([1.0, 2.0], dtype=float)
    for n_pix in (48, 192):
        pixel_area = 4.0 * np.pi / n_pix
        pixel_power = np.full((2, n_pix), pixel_area, dtype=float)
        variance = _residual_variance_per_pixel(pixel_power, source_frequency, residual_frequency)
        total = np.sum(variance, axis=1)
        expected = 4.0 * np.pi / (2.0 * np.pi * residual_frequency) ** 2
        np.testing.assert_allclose(total, expected, rtol=1.0e-12, atol=1.0e-12)



def test_zero_background_is_not_reinjected_by_interpolation_or_residual_sampler(small_config):
    rng = np.random.default_rng(small_config.seed)
    pulsars = build_pulsar_metadata(small_config.pulsars, small_config, rng)
    schedules = build_observation_schedules(pulsars, small_config, rng)
    bases = build_residual_fourier_bases(schedules, small_config.residual_basis)
    grids = build_grids(small_config)
    zero_background_map = np.zeros((small_config.frequency.n_bins, grids.sky.sky_dirs.shape[0]), dtype=float)

    residual_frequencies_hz = shared_residual_frequency_grid(bases)
    variance_per_pixel = _residual_variance_per_pixel(
        zero_background_map,
        grids.frequencies_hz,
        residual_frequencies_hz,
    )
    np.testing.assert_allclose(variance_per_pixel, 0.0)

    sampled = sample_background_residuals(
        zero_background_map,
        grids.frequencies_hz,
        bases,
        pulsars,
        schedules,
        grids.sky.sky_dirs,
        np.random.default_rng(12345),
    )

    np.testing.assert_allclose(sampled["diagnostics"]["variance_per_pixel"], 0.0)
    for component_name in ("earth", "pulsar", "total"):
        for series in sampled[component_name]:
            np.testing.assert_allclose(series.residual_seconds, 0.0)


def test_pipeline_emits_residual_backbone_from_default_config(tmp_path):
    config = load_config("configs/prototype.yaml")
    run_config = replace(
        config,
        output=OutputConfig(directory=str(tmp_path / "prototype_output"), filename="prototype.json"),
    )

    result = run_pipeline(run_config)
    backbone = result["residual_backbone"]

    assert len(backbone["pulsars"]) == len(run_config.pulsars)
    assert len(backbone["observation_schedules"]) == len(run_config.pulsars)
    assert len(backbone["residual_fourier_basis"]) == len(run_config.pulsars)
    assert len(backbone["timing_model"]) == len(run_config.pulsars)
    assert backbone["diagnostics"]["source_frequency_grid_hz"].shape == (run_config.frequency.n_bins,)
    assert backbone["residual_fourier_basis"][0]["frequencies_hz"].shape == (
        run_config.residual_basis.n_frequencies,
    )
    assert backbone["timing_model"][0]["design_matrix"].shape[1] >= 3
    assert backbone["pulsars"][0]["distance_kpc"] > 0.0

    gw_residuals = result["gw_residuals"]
    assert len(gw_residuals["prefit"]["gw_total_prefit"]) == len(run_config.pulsars)
    assert len(gw_residuals["postfit"]["gw_total_postfit"]) == len(run_config.pulsars)
    assert gw_residuals["diagnostics"]["component_sum_closure_max_abs_prefit"][0] < 1.0e-18
    assert gw_residuals["diagnostics"]["component_sum_closure_max_abs_postfit"][0] < 1.0e-18
    assert (
        gw_residuals["diagnostics"]["background_sampler"]["pulsar_term_realization_mode"]
        == "shared_sky_delayed_realization"
    )

    residual_v1 = result["residual_v1"]
    assert len(residual_v1["noise_parameters"]) == len(run_config.pulsars)
    assert len(residual_v1["prefit"]["white_noise_prefit"]) == len(run_config.pulsars)
    assert len(residual_v1["prefit"]["red_noise_prefit"]) == len(run_config.pulsars)
    assert len(residual_v1["prefit"]["dm_noise_prefit"]) == len(run_config.pulsars)
    assert len(residual_v1["prefit"]["backend_noise_prefit"]) == len(run_config.pulsars)
    assert len(residual_v1["prefit"]["total_prefit"]) == len(run_config.pulsars)
    assert len(residual_v1["postfit"]["white_noise_postfit"]) == len(run_config.pulsars)
    assert len(residual_v1["postfit"]["red_noise_postfit"]) == len(run_config.pulsars)
    assert len(residual_v1["postfit"]["dm_noise_postfit"]) == len(run_config.pulsars)
    assert len(residual_v1["postfit"]["backend_noise_postfit"]) == len(run_config.pulsars)
    assert len(residual_v1["postfit"]["total_postfit"]) == len(run_config.pulsars)
    assert residual_v1["diagnostics"]["component_sum_closure_max_abs_prefit"][0] < 1.0e-18
    assert residual_v1["diagnostics"]["component_sum_closure_max_abs_postfit"][0] < 1.0e-18
    assert residual_v1["diagnostics"]["red_noise_psd_frequencies_hz"].shape == (
        run_config.residual_basis.n_frequencies,
    )
    assert residual_v1["diagnostics"]["noise_components"]["dm_noise_slow_rms_seconds_per_pulsar"].shape == (
        len(run_config.pulsars),
    )
    assert residual_v1["diagnostics"]["noise_components"]["dm_solar_wind_rms_seconds_per_pulsar"].shape == (
        len(run_config.pulsars),
    )
    assert residual_v1["diagnostics"]["noise_components"]["backend_noise_rms_seconds_per_pulsar"].shape == (
        len(run_config.pulsars),
    )
    assert np.all(residual_v1["diagnostics"]["white_noise_postfit_norm_ratio_per_pulsar"] < 1.05)
    assert np.all(residual_v1["diagnostics"]["red_noise_postfit_norm_ratio_per_pulsar"] < 1.0)
    assert np.all(residual_v1["diagnostics"]["dm_noise_postfit_norm_ratio_per_pulsar"] < 1.0)
    assert np.all(residual_v1["diagnostics"]["gw_postfit_norm_ratio_per_pulsar"] > 0.0)
    assert np.all(residual_v1["diagnostics"]["total_postfit_norm_ratio_per_pulsar"] > 0.0)
    assert np.all(residual_v1["diagnostics"]["white_noise"]["white_noise_rms_seconds_per_pulsar"] > 0.0)
    assert np.any(
        np.abs(residual_v1["prefit"]["total_prefit"][0]["residual_seconds"]) > 0.0
    )
