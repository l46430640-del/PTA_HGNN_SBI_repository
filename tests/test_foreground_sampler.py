from __future__ import annotations

import math

import numpy as np

from pta_sbi_hgnn.foreground_sampler import sample_foreground_catalog, sample_foreground_residuals
from pta_sbi_hgnn.grid import build_grids, unit_vector_from_lonlat
from pta_sbi_hgnn.types import ForegroundSource, ObservationSchedule, PulsarMetadata



def _serialize_catalog(catalog):
    return [
        (
            source.freq_index,
            source.redshift_index,
            source.mass_index,
            source.pixel_index,
            round(source.strain_amplitude, 12),
            round(source.frequency_hz, 18),
            tuple(round(value, 10) for value in source.direction_unit_vector),
            round(source.lon_deg, 10),
            round(source.lat_deg, 10),
            round(source.phase0, 10),
            round(source.polarization_angle, 10),
            round(source.cos_inclination, 10),
        )
        for source in catalog
    ]



def _test_pulsars() -> list[PulsarMetadata]:
    directions = unit_vector_from_lonlat(
        np.array([15.0, 140.0], dtype=float),
        np.array([10.0, -25.0], dtype=float),
    )
    return [
        PulsarMetadata(
            name="P1",
            lon_deg=15.0,
            lat_deg=10.0,
            direction_unit_vector=directions[0],
            distance_kpc=1.0,
            distance_seconds=1.0292712505435474e11,
            index=0,
        ),
        PulsarMetadata(
            name="P2",
            lon_deg=140.0,
            lat_deg=-25.0,
            direction_unit_vector=directions[1],
            distance_kpc=2.0,
            distance_seconds=2.0585425010870948e11,
            index=1,
        ),
    ]



def _test_schedules() -> list[ObservationSchedule]:
    toa_mjd = np.linspace(54000.0, 54200.0, 12, dtype=float)
    toa_seconds = toa_mjd * 86400.0
    return [
        ObservationSchedule(
            pulsar_name="P1",
            toa_mjd=toa_mjd,
            toa_seconds=toa_seconds,
            observing_frequency_mhz=np.full(toa_mjd.shape, 1400.0),
            toa_valid_mask=np.ones(toa_mjd.shape, dtype=bool),
            nominal_band_center_mhz=np.asarray([1400.0]),
            nominal_band_count=1,
            span_days=float(toa_mjd[-1] - toa_mjd[0]),
            mean_cadence_days=float(np.mean(np.diff(toa_mjd))),
            target_mean_cadence_days=float(np.mean(np.diff(toa_mjd))),
            cadence_jitter_fraction=0.0,
            seasonal_gap_start_day=0.0,
            seasonal_gap_duration_days=0.0,
            min_observations=12,
        ),
        ObservationSchedule(
            pulsar_name="P2",
            toa_mjd=toa_mjd,
            toa_seconds=toa_seconds,
            observing_frequency_mhz=np.full(toa_mjd.shape, 1400.0),
            toa_valid_mask=np.ones(toa_mjd.shape, dtype=bool),
            nominal_band_center_mhz=np.asarray([1400.0]),
            nominal_band_count=1,
            span_days=float(toa_mjd[-1] - toa_mjd[0]),
            mean_cadence_days=float(np.mean(np.diff(toa_mjd))),
            target_mean_cadence_days=float(np.mean(np.diff(toa_mjd))),
            cadence_jitter_fraction=0.0,
            seasonal_gap_start_day=0.0,
            seasonal_gap_duration_days=0.0,
            min_observations=12,
        ),
    ]



def test_poisson_sampling_is_reproducible_for_fixed_seed(small_config):
    grids = build_grids(small_config)
    local_expected = np.zeros((2, 2, 2, grids.sky.pixel_indices.size), dtype=float)
    local_expected[0, 1, 1, 2] = 3.5
    local_expected[1, 0, 1, 1] = 1.8
    source_power = np.full((2, 2, 2), 0.01, dtype=float)
    foreground_mask = np.zeros_like(local_expected, dtype=bool)
    foreground_mask[:, :, 1, :] = True

    rng1 = np.random.default_rng(1234)
    rng2 = np.random.default_rng(1234)

    catalog1 = sample_foreground_catalog(
        local_expected,
        source_power,
        foreground_mask,
        grids.sky,
        np.array([1.0e-9, 2.0e-9], dtype=float),
        rng1,
    )
    catalog2 = sample_foreground_catalog(
        local_expected,
        source_power,
        foreground_mask,
        grids.sky,
        np.array([1.0e-9, 2.0e-9], dtype=float),
        rng2,
    )

    assert _serialize_catalog(catalog1) == _serialize_catalog(catalog2)
    assert all(-90.0 <= source.lat_deg <= 90.0 for source in catalog1)
    assert all(0.0 <= source.lon_deg < 360.0 for source in catalog1)
    assert all(np.isclose(np.linalg.norm(source.direction_unit_vector), 1.0) for source in catalog1)



def test_foreground_residual_chain_reduces_to_earth_term_when_pulsar_term_disabled():
    pulsars = _test_pulsars()
    schedules = _test_schedules()
    source_direction = unit_vector_from_lonlat(np.array([220.0]), np.array([30.0]))[0]
    catalog = [
        ForegroundSource(
            freq_index=0,
            redshift_index=0,
            mass_index=0,
            pixel_index=0,
            strain_amplitude=2.5e-14,
            frequency_hz=3.0e-9,
            direction_unit_vector=source_direction,
            lon_deg=220.0,
            lat_deg=30.0,
            phase0=0.3,
            polarization_angle=0.2,
            cos_inclination=0.4,
        )
    ]

    no_pulsar = sample_foreground_residuals(catalog, pulsars, schedules, include_pulsar_term=False)

    for earth, pulsar, total in zip(
        no_pulsar["earth"],
        no_pulsar["pulsar"],
        no_pulsar["total"],
        strict=True,
    ):
        np.testing.assert_allclose(pulsar.residual_seconds, 0.0, atol=1.0e-30)
        np.testing.assert_allclose(total.residual_seconds, earth.residual_seconds, atol=1.0e-30)



def test_foreground_pulsar_term_breaks_per_pulsar_phase_lockstep():
    pulsars = _test_pulsars()
    schedules = _test_schedules()
    source_direction = unit_vector_from_lonlat(np.array([80.0]), np.array([-15.0]))[0]
    catalog = [
        ForegroundSource(
            freq_index=0,
            redshift_index=0,
            mass_index=0,
            pixel_index=0,
            strain_amplitude=4.0e-14,
            frequency_hz=5.0e-9,
            direction_unit_vector=source_direction,
            lon_deg=80.0,
            lat_deg=-15.0,
            phase0=0.5,
            polarization_angle=0.7,
            cos_inclination=-0.3,
        )
    ]

    earth_only = sample_foreground_residuals(catalog, pulsars, schedules, include_pulsar_term=False)
    with_pulsar = sample_foreground_residuals(catalog, pulsars, schedules, include_pulsar_term=True)

    earth_difference = (
        earth_only["earth"][0].residual_seconds - earth_only["earth"][1].residual_seconds
    )
    total_difference = with_pulsar["total"][0].residual_seconds - with_pulsar["total"][1].residual_seconds

    assert np.linalg.norm(with_pulsar["pulsar"][0].residual_seconds) > 0.0
    assert np.linalg.norm(with_pulsar["pulsar"][1].residual_seconds) > 0.0
    assert np.linalg.norm(total_difference) > np.linalg.norm(earth_difference)
    assert not np.allclose(
        with_pulsar["pulsar"][0].residual_seconds,
        with_pulsar["pulsar"][1].residual_seconds,
        atol=0.0,
        rtol=1.0e-12,
    )
    assert math.isfinite(with_pulsar["diagnostics"]["pulsar_rms_seconds_per_pulsar"][0])
