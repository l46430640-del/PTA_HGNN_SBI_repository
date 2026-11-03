from __future__ import annotations

import math

import numpy as np

from .residuals import (
    evaluate_complex_time_series,
    interpolate_frequency_series,
    project_complex_sky_coefficients,
    sample_complex_gaussian_coefficients,
    shared_residual_frequency_grid,
)
from .types import ObservationSchedule, PulsarMetadata, ResidualFourierBasis, ResidualTimeseries

_TWO_PI = 2.0 * math.pi



def sample_background_map(
    background_power_map: np.ndarray,
    background_fourth_moment_map: np.ndarray,
    rng: np.random.Generator,
    gaussian_fraction: float,
) -> np.ndarray:
    power_map = np.clip(np.asarray(background_power_map, dtype=float), 0.0, None)
    fourth_moment_map = np.clip(np.asarray(background_fourth_moment_map, dtype=float), 0.0, None)
    if power_map.shape != fourth_moment_map.shape:
        raise ValueError("background_power_map and background_fourth_moment_map must share the same shape.")
    if gaussian_fraction <= 0.0:
        return power_map.copy()

    fluctuation = rng.normal(
        loc=0.0,
        scale=gaussian_fraction * np.sqrt(fourth_moment_map),
        size=power_map.shape,
    )
    return np.clip(power_map + fluctuation, 0.0, None)



def _residual_variance_per_pixel(
    background_power_map: np.ndarray,
    source_frequencies_hz: np.ndarray,
    residual_frequencies_hz: np.ndarray,
) -> np.ndarray:
    interpolated_power_map = interpolate_frequency_series(
        source_frequencies_hz,
        background_power_map,
        residual_frequencies_hz,
    )
    residual_scale_squared = 1.0 / np.maximum(_TWO_PI * residual_frequencies_hz[:, None], 1.0e-30) ** 2
    return np.clip(interpolated_power_map, 0.0, None) * residual_scale_squared



def sample_background_residuals(
    background_power_map: np.ndarray,
    source_frequencies_hz: np.ndarray,
    residual_bases: list[ResidualFourierBasis],
    pulsars: list[PulsarMetadata],
    schedules: list[ObservationSchedule],
    sky_dirs: np.ndarray,
    rng: np.random.Generator,
) -> dict[str, object]:
    if len(pulsars) != len(schedules) or len(pulsars) != len(residual_bases):
        raise ValueError("pulsars, schedules, and residual_bases must have matching lengths.")

    residual_frequencies_hz = shared_residual_frequency_grid(residual_bases)
    variance_per_pixel = _residual_variance_per_pixel(
        background_power_map,
        source_frequencies_hz,
        residual_frequencies_hz,
    )

    pulsar_dirs = np.stack([pulsar.direction_unit_vector for pulsar in pulsars], axis=0)

    # Residual-v1 unresolved-background approximation boundary:
    # we still model each Fourier frequency / polarization / sky pixel as a Gaussian random mode
    # whose variance is set by the pixelized background PSD. The upgrade here is that Earth and
    # pulsar terms now sample the *same* complex sky realization. Each pulsar term is obtained by
    # applying its exact pixel-dependent propagation phase exp[-i 2 pi f L (1 + k·p)] to that shared
    # sky field before antenna-pattern projection, so the common-vs-delayed coherence is tied to a
    # single stochastic background field rather than independent per-pulsar realizations.
    shared_plus = sample_complex_gaussian_coefficients(variance_per_pixel, rng)
    shared_cross = sample_complex_gaussian_coefficients(variance_per_pixel, rng)
    earth_coefficients = project_complex_sky_coefficients(shared_plus, shared_cross, pulsar_dirs, sky_dirs)

    propagation_dirs = -np.asarray(sky_dirs, dtype=float)
    earth_timeseries: list[ResidualTimeseries] = []
    pulsar_timeseries: list[ResidualTimeseries] = []
    total_timeseries: list[ResidualTimeseries] = []
    pulsar_coefficients = np.zeros_like(earth_coefficients)

    for index, (pulsar, schedule) in enumerate(zip(pulsars, schedules, strict=True)):
        earth_series = evaluate_complex_time_series(
            residual_frequencies_hz,
            earth_coefficients[:, index],
            schedule.toa_seconds,
        )

        delays = pulsar.distance_seconds * np.maximum(1.0 + propagation_dirs @ pulsar.direction_unit_vector, 0.0)
        delay_phase = np.exp(-1j * _TWO_PI * residual_frequencies_hz[:, None] * delays[None, :])
        pulsar_mode = -project_complex_sky_coefficients(
            shared_plus * delay_phase,
            shared_cross * delay_phase,
            pulsar.direction_unit_vector[None, :],
            sky_dirs,
        )[:, 0]
        pulsar_coefficients[:, index] = pulsar_mode
        pulsar_series = evaluate_complex_time_series(
            residual_frequencies_hz,
            pulsar_mode,
            schedule.toa_seconds,
        )
        total_series = earth_series + pulsar_series

        earth_timeseries.append(
            ResidualTimeseries(
                pulsar_name=pulsar.name,
                toa_mjd=schedule.toa_mjd,
                toa_seconds=schedule.toa_seconds,
                residual_seconds=earth_series,
            )
        )
        pulsar_timeseries.append(
            ResidualTimeseries(
                pulsar_name=pulsar.name,
                toa_mjd=schedule.toa_mjd,
                toa_seconds=schedule.toa_seconds,
                residual_seconds=pulsar_series,
            )
        )
        total_timeseries.append(
            ResidualTimeseries(
                pulsar_name=pulsar.name,
                toa_mjd=schedule.toa_mjd,
                toa_seconds=schedule.toa_seconds,
                residual_seconds=total_series,
            )
        )

    return {
        "residual_frequencies_hz": residual_frequencies_hz,
        "earth": earth_timeseries,
        "pulsar": pulsar_timeseries,
        "total": total_timeseries,
        "diagnostics": {
            "earth_coefficient_covariance_proxy": np.einsum(
                "fi,fj->fij",
                earth_coefficients,
                np.conjugate(earth_coefficients),
            ).real,
            "pulsar_coefficient_covariance_proxy": np.einsum(
                "fi,fj->fij",
                pulsar_coefficients,
                np.conjugate(pulsar_coefficients),
            ).real,
            "earth_pulsar_coefficient_cross_proxy": np.einsum(
                "fi,fj->fij",
                earth_coefficients,
                np.conjugate(pulsar_coefficients),
            ).real,
            "pulsar_coefficient_auto_proxy": np.abs(pulsar_coefficients) ** 2,
            "variance_per_pixel": variance_per_pixel,
            "pulsar_term_realization_mode": "shared_sky_delayed_realization",
        },
    }
