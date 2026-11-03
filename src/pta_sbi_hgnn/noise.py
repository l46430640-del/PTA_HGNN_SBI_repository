from __future__ import annotations

import math

import numpy as np

from .config import (
    ArrayHeterogeneityConfig,
    CommonModeSystematicsConfig,
    DMNoiseConfig,
    RedNoiseConfig,
    WhiteNoiseConfig,
)
from .types import (
    NoiseResidualComponents,
    ObservationSchedule,
    PulsarMetadata,
    PulsarNoiseParameters,
    ResidualFourierBasis,
    ResidualTimeseries,
)

_ONE_YEAR_SECONDS = 365.25 * 86400.0
_RED_PSD_NORMALIZATION = 12.0 * math.pi**2


def white_noise_std_seconds(sigma_toa: float, efac: float, equad: float) -> float:
    sigma = float(sigma_toa)
    scale = float(efac)
    floor = float(equad)
    return math.sqrt((scale * sigma) ** 2 + floor**2)


def _scatter_positive_log10(value: float, log10_scatter: float, rng: np.random.Generator) -> float:
    if value <= 0.0 or log10_scatter <= 0.0:
        return float(value)
    return float(value * 10.0 ** rng.normal(0.0, log10_scatter))


def resolve_pulsar_noise_parameters(
    pulsars: list[PulsarMetadata],
    white_noise: WhiteNoiseConfig,
    red_noise: RedNoiseConfig,
    dm_noise: DMNoiseConfig,
    array_heterogeneity: ArrayHeterogeneityConfig,
    rng: np.random.Generator,
) -> list[PulsarNoiseParameters]:
    parameters: list[PulsarNoiseParameters] = []
    for pulsar in pulsars:
        sigma_toa = float(white_noise.sigma_toa)
        equad = float(white_noise.equad)
        a_red = float(red_noise.A_red)
        gamma_red = float(red_noise.gamma_red)
        a_dm = float(dm_noise.A_dm) if dm_noise.enabled else 0.0
        gamma_dm = float(dm_noise.gamma_dm)
        a_dm_slow = float(dm_noise.A_dm_slow) if dm_noise.enabled else 0.0
        gamma_dm_slow = float(dm_noise.gamma_dm_slow)
        a_dm_fast = float(dm_noise.A_dm_fast) if dm_noise.enabled else 0.0
        gamma_dm_fast = float(dm_noise.gamma_dm_fast)
        solar_wind_amplitude_seconds = (
            float(dm_noise.solar_wind_amplitude_seconds)
            if dm_noise.enabled and dm_noise.solar_wind_enabled
            else 0.0
        )
        dm_event_amplitude_seconds = float(dm_noise.dm_event_amplitude_seconds) if dm_noise.enabled else 0.0
        dm_jump_amplitude_seconds = float(dm_noise.dm_jump_amplitude_seconds) if dm_noise.enabled else 0.0
        if array_heterogeneity.enabled:
            sigma_toa = _scatter_positive_log10(
                sigma_toa,
                array_heterogeneity.sigma_toa_log10_scatter,
                rng,
            )
            equad = _scatter_positive_log10(
                equad,
                array_heterogeneity.equad_log10_scatter,
                rng,
            )
            a_red = _scatter_positive_log10(
                a_red,
                array_heterogeneity.A_red_log10_scatter,
                rng,
            )
            gamma_red = max(
                0.5,
                float(gamma_red + rng.normal(0.0, array_heterogeneity.gamma_red_scatter)),
            )
            if dm_noise.enabled:
                a_dm = _scatter_positive_log10(a_dm, dm_noise.A_dm_log10_scatter, rng)
                gamma_dm = max(0.5, float(gamma_dm + rng.normal(0.0, dm_noise.gamma_dm_scatter)))
                a_dm_slow = _scatter_positive_log10(a_dm_slow, dm_noise.A_dm_log10_scatter, rng)
                gamma_dm_slow = max(0.5, float(gamma_dm_slow + rng.normal(0.0, dm_noise.gamma_dm_scatter)))
                a_dm_fast = _scatter_positive_log10(a_dm_fast, dm_noise.A_dm_log10_scatter, rng)
                gamma_dm_fast = max(0.5, float(gamma_dm_fast + rng.normal(0.0, dm_noise.gamma_dm_scatter)))
                solar_wind_amplitude_seconds = _scatter_positive_log10(
                    solar_wind_amplitude_seconds,
                    dm_noise.A_dm_log10_scatter,
                    rng,
                )
                dm_event_amplitude_seconds = _scatter_positive_log10(
                    dm_event_amplitude_seconds,
                    dm_noise.A_dm_log10_scatter,
                    rng,
                )
                dm_jump_amplitude_seconds = _scatter_positive_log10(
                    dm_jump_amplitude_seconds,
                    dm_noise.A_dm_log10_scatter,
                    rng,
                )
        effective_white_std = white_noise_std_seconds(sigma_toa, white_noise.efac, equad)
        parameters.append(
            PulsarNoiseParameters(
                pulsar_name=pulsar.name,
                sigma_toa_seconds=sigma_toa,
                efac=float(white_noise.efac),
                equad_seconds=equad,
                white_noise_std_seconds=effective_white_std,
                A_red=a_red,
                gamma_red=gamma_red,
                n_red_modes=int(red_noise.n_red_modes),
                A_dm=a_dm,
                gamma_dm=gamma_dm,
                n_dm_modes=int(dm_noise.n_dm_modes),
                A_dm_slow=a_dm_slow,
                gamma_dm_slow=gamma_dm_slow,
                n_dm_modes_slow=int(dm_noise.n_dm_modes_slow),
                A_dm_fast=a_dm_fast,
                gamma_dm_fast=gamma_dm_fast,
                n_dm_modes_fast=int(dm_noise.n_dm_modes_fast),
                solar_wind_amplitude_seconds=solar_wind_amplitude_seconds,
                dm_event_amplitude_seconds=dm_event_amplitude_seconds,
                dm_jump_amplitude_seconds=dm_jump_amplitude_seconds,
            )
        )
    return parameters


def red_noise_power_spectral_density(
    frequencies_hz: np.ndarray,
    *,
    A_red: float,
    gamma_red: float,
) -> np.ndarray:
    frequencies = np.asarray(frequencies_hz, dtype=float)
    if frequencies.ndim != 1:
        raise ValueError("frequencies_hz must be one-dimensional.")
    if A_red <= 0.0:
        return np.zeros_like(frequencies, dtype=float)

    reference_frequency_hz = 1.0 / _ONE_YEAR_SECONDS
    safe_frequencies = np.maximum(frequencies, 1.0e-30)
    return (
        (float(A_red) ** 2) / _RED_PSD_NORMALIZATION
        * (safe_frequencies / reference_frequency_hz) ** (-float(gamma_red))
        * reference_frequency_hz ** (-3.0)
    )


def red_noise_coefficient_variances(
    frequencies_hz: np.ndarray,
    *,
    A_red: float,
    gamma_red: float,
) -> np.ndarray:
    frequencies = np.asarray(frequencies_hz, dtype=float)
    if frequencies.ndim != 1:
        raise ValueError("frequencies_hz must be one-dimensional.")
    if frequencies.size == 0:
        return np.zeros(0, dtype=float)

    delta_f = np.empty_like(frequencies, dtype=float)
    if frequencies.size == 1:
        delta_f[0] = max(float(frequencies[0]), 1.0 / _ONE_YEAR_SECONDS)
    else:
        delta_f[0] = frequencies[1] - frequencies[0]
        delta_f[-1] = frequencies[-1] - frequencies[-2]
        if frequencies.size > 2:
            delta_f[1:-1] = 0.5 * (frequencies[2:] - frequencies[:-2])
    delta_f = np.maximum(delta_f, 0.0)
    return red_noise_power_spectral_density(
        frequencies,
        A_red=A_red,
        gamma_red=gamma_red,
    ) * delta_f


def _as_timeseries(schedule: ObservationSchedule, residual_seconds: np.ndarray) -> ResidualTimeseries:
    return ResidualTimeseries(
        pulsar_name=schedule.pulsar_name,
        toa_mjd=schedule.toa_mjd,
        toa_seconds=schedule.toa_seconds,
        residual_seconds=np.asarray(residual_seconds, dtype=float),
    )


def _sample_red_noise_coefficients(
    basis: ResidualFourierBasis,
    noise_parameters: PulsarNoiseParameters,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_basis_modes = int(basis.frequencies_hz.size)
    n_active_modes = int(noise_parameters.n_red_modes)
    if n_active_modes > n_basis_modes:
        raise ValueError(
            f"Pulsar {noise_parameters.pulsar_name} requests n_red_modes={n_active_modes}, "
            f"but the residual basis only has {n_basis_modes} frequencies."
        )

    active_frequencies = basis.frequencies_hz[:n_active_modes]
    active_variances = red_noise_coefficient_variances(
        active_frequencies,
        A_red=noise_parameters.A_red,
        gamma_red=noise_parameters.gamma_red,
    )

    sin_coefficients = rng.normal(scale=np.sqrt(active_variances), size=n_active_modes)
    cos_coefficients = rng.normal(scale=np.sqrt(active_variances), size=n_active_modes)

    full_coefficients = np.zeros(2 * n_basis_modes, dtype=float)
    full_variances = np.zeros(2 * n_basis_modes, dtype=float)
    full_psd = np.zeros(n_basis_modes, dtype=float)

    full_coefficients[:n_active_modes] = sin_coefficients
    full_coefficients[n_basis_modes : n_basis_modes + n_active_modes] = cos_coefficients
    full_variances[:n_active_modes] = active_variances
    full_variances[n_basis_modes : n_basis_modes + n_active_modes] = active_variances
    full_psd[:n_active_modes] = red_noise_power_spectral_density(
        active_frequencies,
        A_red=noise_parameters.A_red,
        gamma_red=noise_parameters.gamma_red,
    )
    return full_coefficients, full_variances, full_psd


def _fourier_design_matrix(
    toa_seconds: np.ndarray,
    frequencies_hz: np.ndarray,
    reference_time_seconds: float,
) -> np.ndarray:
    phase = (np.asarray(toa_seconds, dtype=float) - float(reference_time_seconds))[:, None] * (
        2.0 * math.pi * np.asarray(frequencies_hz, dtype=float)[None, :]
    )
    return np.concatenate([np.sin(phase), np.cos(phase)], axis=1)


def _chromatic_dm_scaling(
    observing_frequency_mhz: np.ndarray,
    reference_frequency_mhz: float,
) -> np.ndarray:
    frequency_ratio = np.asarray(observing_frequency_mhz, dtype=float) / float(reference_frequency_mhz)
    return np.power(np.clip(frequency_ratio, 1.0e-12, None), -2.0)


def _sample_shared_red_process(
    frequencies_hz: np.ndarray,
    *,
    a_red: float,
    gamma_red: float,
    n_red_modes: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    frequencies = np.asarray(frequencies_hz, dtype=float)
    n_basis_modes = int(frequencies.size)
    n_active_modes = int(n_red_modes)
    if n_active_modes > n_basis_modes:
        raise ValueError("Shared red process requests more modes than the available common basis.")
    active_frequencies = frequencies[:n_active_modes]
    active_variances = red_noise_coefficient_variances(
        active_frequencies,
        A_red=float(a_red),
        gamma_red=float(gamma_red),
    )
    sin_coefficients = rng.normal(scale=np.sqrt(active_variances), size=n_active_modes)
    cos_coefficients = rng.normal(scale=np.sqrt(active_variances), size=n_active_modes)
    full_coefficients = np.zeros(2 * n_basis_modes, dtype=float)
    full_variances = np.zeros(2 * n_basis_modes, dtype=float)
    full_psd = np.zeros(n_basis_modes, dtype=float)
    full_coefficients[:n_active_modes] = sin_coefficients
    full_coefficients[n_basis_modes : n_basis_modes + n_active_modes] = cos_coefficients
    full_variances[:n_active_modes] = active_variances
    full_variances[n_basis_modes : n_basis_modes + n_active_modes] = active_variances
    full_psd[:n_active_modes] = red_noise_power_spectral_density(
        active_frequencies,
        A_red=float(a_red),
        gamma_red=float(gamma_red),
    )
    return full_coefficients, full_variances, full_psd


def _systematics_visibility_weight(
    pulsar: PulsarMetadata,
    schedule: ObservationSchedule,
    max_span_days: float,
    observation_band_count: int,
    common_mode_systematics: CommonModeSystematicsConfig,
) -> float:
    sky_visibility = float(np.clip(np.cos(np.deg2rad(pulsar.lat_deg)) ** 2, 0.0, 1.0))
    cadence_ratio = float(
        np.clip(
            schedule.nominal_band_count
            * max(schedule.target_mean_cadence_days, 1.0e-12)
            / max(schedule.mean_cadence_days, 1.0e-12),
            1.0e-6,
            None,
        )
    )
    cadence_visibility = float(np.clip(cadence_ratio, 0.0, 2.0) / 2.0)
    band_visibility = float(
        np.clip(
            schedule.nominal_band_count / max(int(observation_band_count), 1),
            0.0,
            1.0,
        )
    )
    span_visibility = float(np.clip(schedule.span_days / max(max_span_days, 1.0e-12), 0.0, 1.0))
    band_counts = np.asarray(
        [np.count_nonzero(np.isclose(schedule.nominal_band_center_mhz, center, atol=1.0e-6)) for center in np.unique(schedule.nominal_band_center_mhz)],
        dtype=float,
    )
    if band_counts.size == 0:
        band_occupancy = 0.0
    else:
        occupancy = band_counts / max(float(np.sum(band_counts)), 1.0)
        band_occupancy = float(np.clip(1.0 - np.sum(occupancy**2), 0.0, 1.0))
    sampling_irregularity = 0.0
    if schedule.toa_seconds.size > 2:
        spacing = np.diff(np.asarray(schedule.toa_seconds, dtype=float)) / 86400.0
        spacing_mean = max(float(np.mean(spacing)), 1.0e-12)
        sampling_irregularity = float(np.clip(np.std(spacing) / spacing_mean, 0.0, 2.0) / 2.0)
    history_visibility = 0.0
    if schedule.toa_seconds.size > 4:
        centered_time = np.asarray(schedule.toa_seconds, dtype=float) - float(np.mean(schedule.toa_seconds))
        first_half = centered_time <= 0.0
        second_half = centered_time > 0.0
        unique_bands = np.unique(schedule.nominal_band_center_mhz)
        if np.any(first_half) and np.any(second_half) and unique_bands.size > 0:
            first_counts = np.asarray(
                [np.count_nonzero(first_half & np.isclose(schedule.nominal_band_center_mhz, center, atol=1.0e-6)) for center in unique_bands],
                dtype=float,
            )
            second_counts = np.asarray(
                [np.count_nonzero(second_half & np.isclose(schedule.nominal_band_center_mhz, center, atol=1.0e-6)) for center in unique_bands],
                dtype=float,
            )
            first_fraction = first_counts / max(float(np.sum(first_counts)), 1.0)
            second_fraction = second_counts / max(float(np.sum(second_counts)), 1.0)
            history_visibility = float(np.clip(np.sum(np.abs(first_fraction - second_fraction)), 0.0, 2.0) / 2.0)
    weight = (
        sky_visibility ** float(common_mode_systematics.visibility_sky_power)
        * max(cadence_visibility, 1.0e-6) ** float(common_mode_systematics.visibility_cadence_power)
        * max(band_visibility, 1.0e-6) ** float(common_mode_systematics.visibility_band_power)
        * max(span_visibility, 1.0e-6) ** float(common_mode_systematics.visibility_span_power)
        * max(band_occupancy, 1.0e-6) ** float(common_mode_systematics.visibility_band_occupancy_power)
        * max(sampling_irregularity, 1.0e-6) ** float(common_mode_systematics.visibility_sampling_irregularity_power)
        * max(history_visibility, 1.0e-6) ** float(common_mode_systematics.visibility_history_power)
    )
    clipped = float(np.clip(weight, 0.0, 1.0))
    floor = float(common_mode_systematics.visibility_floor)
    return float(floor + (1.0 - floor) * clipped)


def _backend_band_scale(band_center_mhz: float, scaling_power: float) -> float:
    return (1400.0 / max(float(band_center_mhz), 100.0)) ** float(scaling_power)


def _array_era_edges_mjd(
    schedules: list[ObservationSchedule],
    history_regularization_years: float,
) -> np.ndarray:
    all_times = np.concatenate([np.asarray(schedule.toa_mjd, dtype=float) for schedule in schedules], axis=0)
    if all_times.size == 0:
        return np.zeros(2, dtype=float)
    span_years = max((float(np.max(all_times)) - float(np.min(all_times))) / 365.25, 1.0 / 365.25)
    n_eras = max(1, int(np.ceil(span_years / max(float(history_regularization_years), 1.0e-3))))
    return np.linspace(float(np.min(all_times)), float(np.max(all_times)), n_eras + 1, dtype=float)


def _sample_backend_era_history_component(
    schedule: ObservationSchedule,
    band_center_mhz: float,
    amplitude_seconds: float,
    scaling_power: float,
    era_edges_mjd: np.ndarray,
    overlap_fraction: float,
    rng: np.random.Generator,
) -> np.ndarray:
    if amplitude_seconds <= 0.0 or era_edges_mjd.size < 2:
        return np.zeros(schedule.toa_seconds.size, dtype=float)
    mask = np.isclose(schedule.nominal_band_center_mhz, float(band_center_mhz), atol=1.0e-6)
    if not np.any(mask):
        return np.zeros(schedule.toa_seconds.size, dtype=float)
    band_scale = _backend_band_scale(band_center_mhz, scaling_power)
    component = np.zeros(schedule.toa_seconds.size, dtype=float)
    centers = 0.5 * (era_edges_mjd[:-1] + era_edges_mjd[1:])
    levels = band_scale * float(amplitude_seconds) * rng.normal(0.0, 1.0, size=centers.size)
    widths = np.maximum(np.diff(era_edges_mjd), 1.0) * max(float(overlap_fraction), 1.0e-3)
    times_mjd = np.asarray(schedule.toa_mjd, dtype=float)
    for center, width, level in zip(centers, widths, levels, strict=True):
        logistic = 1.0 / (1.0 + np.exp(-(times_mjd - center) / max(width, 1.0e-3)))
        component += level * logistic
    component[~mask] = 0.0
    return component


def _sample_backend_step_component(
    schedule: ObservationSchedule,
    band_center_mhz: float,
    amplitude_seconds: float,
    rng: np.random.Generator,
) -> np.ndarray:
    if amplitude_seconds <= 0.0:
        return np.zeros(schedule.toa_seconds.size, dtype=float)
    mask = np.isclose(schedule.nominal_band_center_mhz, float(band_center_mhz), atol=1.0e-6)
    if not np.any(mask):
        return np.zeros(schedule.toa_seconds.size, dtype=float)
    component = np.zeros(schedule.toa_seconds.size, dtype=float)
    active_times = schedule.toa_mjd[mask]
    span_years = max(float(schedule.span_days) / 365.25, 1.0 / 365.25)
    n_steps = max(1, int(rng.poisson(0.35 * span_years)))
    for _ in range(n_steps):
        step_time = float(rng.choice(active_times))
        step_amplitude = float(rng.normal(0.0, amplitude_seconds))
        component[mask & (schedule.toa_mjd >= step_time)] += step_amplitude
    return component


def _sample_backend_drift_component(
    schedule: ObservationSchedule,
    band_center_mhz: float,
    amplitude_seconds: float,
    scaling_power: float,
    rng: np.random.Generator,
) -> np.ndarray:
    if amplitude_seconds <= 0.0:
        return np.zeros(schedule.toa_seconds.size, dtype=float)
    mask = np.isclose(schedule.nominal_band_center_mhz, float(band_center_mhz), atol=1.0e-6)
    if not np.any(mask):
        return np.zeros(schedule.toa_seconds.size, dtype=float)
    active_time = np.asarray(schedule.toa_seconds[mask], dtype=float)
    centered = active_time - float(np.mean(active_time))
    scale = max(float(np.max(np.abs(centered))), 1.0)
    normalized = centered / scale
    band_scale = _backend_band_scale(band_center_mhz, scaling_power)
    drift = band_scale * float(amplitude_seconds) * (
        float(rng.normal(0.0, 1.0)) * normalized
        + 0.5 * float(rng.normal(0.0, 1.0)) * normalized**2
    )
    component = np.zeros(schedule.toa_seconds.size, dtype=float)
    component[mask] = drift
    return component


def _sample_backend_switch_component(
    schedule: ObservationSchedule,
    band_center_mhz: float,
    amplitude_seconds: float,
    rate_per_year: float,
    scaling_power: float,
    rng: np.random.Generator,
) -> np.ndarray:
    if amplitude_seconds <= 0.0 or rate_per_year <= 0.0:
        return np.zeros(schedule.toa_seconds.size, dtype=float)
    mask = np.isclose(schedule.nominal_band_center_mhz, float(band_center_mhz), atol=1.0e-6)
    if not np.any(mask):
        return np.zeros(schedule.toa_seconds.size, dtype=float)
    span_years = max(float(schedule.span_days) / 365.25, 1.0 / 365.25)
    n_switches = int(rng.poisson(rate_per_year * span_years))
    if n_switches == 0:
        return np.zeros(schedule.toa_seconds.size, dtype=float)
    band_scale = _backend_band_scale(band_center_mhz, scaling_power)
    component = np.zeros(schedule.toa_seconds.size, dtype=float)
    active_times = np.asarray(schedule.toa_mjd[mask], dtype=float)
    for _ in range(n_switches):
        switch_time = float(rng.choice(active_times))
        signed_amplitude = band_scale * float(rng.normal(0.0, amplitude_seconds))
        component[mask & (schedule.toa_mjd >= switch_time)] += signed_amplitude
    return component


def _sample_backend_segment_drift_component(
    schedule: ObservationSchedule,
    band_center_mhz: float,
    amplitude_seconds: float,
    scaling_power: float,
    history_regularization_years: float,
    rng: np.random.Generator,
) -> np.ndarray:
    if amplitude_seconds <= 0.0:
        return np.zeros(schedule.toa_seconds.size, dtype=float)
    mask = np.isclose(schedule.nominal_band_center_mhz, float(band_center_mhz), atol=1.0e-6)
    if not np.any(mask):
        return np.zeros(schedule.toa_seconds.size, dtype=float)
    active_time = np.asarray(schedule.toa_seconds[mask], dtype=float)
    if active_time.size < 3:
        return np.zeros(schedule.toa_seconds.size, dtype=float)
    span_years = max(float(schedule.span_days) / 365.25, 1.0 / 365.25)
    n_segments = max(1, int(np.ceil(span_years / max(history_regularization_years, 1.0e-3))))
    segment_edges = np.linspace(float(active_time[0]), float(active_time[-1]), n_segments + 1, dtype=float)
    component = np.zeros(schedule.toa_seconds.size, dtype=float)
    band_scale = _backend_band_scale(band_center_mhz, scaling_power)
    for left, right in zip(segment_edges[:-1], segment_edges[1:], strict=True):
        segment_mask = mask & (schedule.toa_seconds >= left) & (schedule.toa_seconds <= right)
        if np.count_nonzero(segment_mask) < 2:
            continue
        segment_time = np.asarray(schedule.toa_seconds[segment_mask], dtype=float)
        centered = segment_time - float(np.mean(segment_time))
        scale = max(float(np.max(np.abs(centered))), 1.0)
        normalized = centered / scale
        slope = float(rng.normal(0.0, amplitude_seconds))
        curvature = 0.35 * float(rng.normal(0.0, amplitude_seconds))
        component[segment_mask] += band_scale * (slope * normalized + curvature * normalized**2)
    return component


def _sample_backend_band_event_component(
    schedule: ObservationSchedule,
    band_center_mhz: float,
    amplitude_seconds: float,
    scaling_power: float,
    rng: np.random.Generator,
) -> np.ndarray:
    if amplitude_seconds <= 0.0:
        return np.zeros(schedule.toa_seconds.size, dtype=float)
    mask = np.isclose(schedule.nominal_band_center_mhz, float(band_center_mhz), atol=1.0e-6)
    if not np.any(mask):
        return np.zeros(schedule.toa_seconds.size, dtype=float)
    active_times = np.asarray(schedule.toa_seconds[mask], dtype=float)
    event_time = float(rng.choice(active_times))
    width_days = max(float(schedule.mean_cadence_days), 1.0)
    width_seconds = width_days * 86400.0
    band_scale = _backend_band_scale(band_center_mhz, scaling_power)
    envelope = np.exp(-0.5 * ((np.asarray(schedule.toa_seconds, dtype=float) - event_time) / width_seconds) ** 2)
    return band_scale * float(rng.normal(0.0, amplitude_seconds)) * envelope


def _sample_band_common_chromatic_component(
    schedule: ObservationSchedule,
    amplitude_seconds: float,
    spectral_index: float,
    drift_amplitude_seconds: float,
    shared_coefficients: np.ndarray | None,
    common_design_matrix: np.ndarray | None,
    era_edges_mjd: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    if amplitude_seconds <= 0.0 and drift_amplitude_seconds <= 0.0:
        zeros = np.zeros(schedule.toa_seconds.size, dtype=float)
        return zeros, zeros
    if shared_coefficients is not None and common_design_matrix is not None:
        carrier = common_design_matrix @ np.asarray(shared_coefficients, dtype=float)
    else:
        phase = 2.0 * math.pi * np.asarray(schedule.toa_mjd - schedule.toa_mjd[0], dtype=float) / 365.25
        carrier = (
            float(rng.normal(0.0, 1.0)) * np.sin(phase)
            + 0.5 * float(rng.normal(0.0, 1.0)) * np.cos(2.0 * phase)
        )
    frequency_scale = np.power(
        np.clip(np.asarray(schedule.observing_frequency_mhz, dtype=float) / 1400.0, 1.0e-12, None),
        -float(spectral_index),
    )
    centered = np.asarray(schedule.toa_seconds, dtype=float) - float(np.mean(schedule.toa_seconds))
    normalized_time = centered / max(float(np.max(np.abs(centered))), 1.0)
    era_modulation = np.ones(schedule.toa_seconds.size, dtype=float)
    if era_edges_mjd.size >= 2:
        era_indices = np.clip(np.digitize(np.asarray(schedule.toa_mjd, dtype=float), era_edges_mjd[1:-1], right=False), 0, era_edges_mjd.size - 2)
        unique_eras = np.arange(era_edges_mjd.size - 1, dtype=int)
        era_levels = 1.0 + 0.35 * rng.normal(0.0, 1.0, size=unique_eras.size)
        era_modulation = era_levels[era_indices]
    shared_component = float(amplitude_seconds) * frequency_scale * era_modulation * carrier
    drift_component = float(drift_amplitude_seconds) * frequency_scale * normalized_time * era_modulation
    return shared_component + drift_component, drift_component


def _ephemeris_planetary_track(
    schedule: ObservationSchedule,
    pulsar: PulsarMetadata,
    amplitude_seconds: float,
    period_years: float,
    phase_scatter_radians: float,
    harmonic_ratio: float,
    drift_fraction: float,
    earth_orbit_sideband_ratio: float,
    rng: np.random.Generator,
) -> np.ndarray:
    if amplitude_seconds <= 0.0:
        return np.zeros(schedule.toa_seconds.size, dtype=float)
    phase0 = float(rng.normal(0.0, phase_scatter_radians))
    t_years = np.asarray(schedule.toa_seconds - schedule.toa_seconds[0], dtype=float) / _ONE_YEAR_SECONDS
    orbital_phase = 2.0 * math.pi * (t_years / max(period_years, 1.0e-6)) + phase0
    annual_phase = 2.0 * math.pi * t_years
    track = np.stack(
        [
            np.cos(orbital_phase),
            np.sin(orbital_phase),
            harmonic_ratio * np.cos(2.0 * orbital_phase + 0.5 * phase0),
            drift_fraction * t_years * np.sin(orbital_phase),
            earth_orbit_sideband_ratio * np.cos(orbital_phase + annual_phase),
            earth_orbit_sideband_ratio * np.cos(orbital_phase - annual_phase),
        ],
        axis=1,
    )
    direction = np.asarray(pulsar.direction_unit_vector, dtype=float)
    projection = np.asarray(
        [
            direction[0],
            direction[1],
            direction[2],
            0.5 * (direction[0] + direction[1]),
            0.5 * (direction[1] + direction[2]),
            0.5 * (direction[2] + direction[0]),
        ],
        dtype=float,
    )
    return float(amplitude_seconds) * (track @ projection)


def _sample_ephemeris_component(
    pulsar: PulsarMetadata,
    schedule: ObservationSchedule,
    common_mode_systematics: CommonModeSystematicsConfig,
    common_frequencies_hz: np.ndarray,
    common_reference_time_seconds: float,
    position_coefficients: list[np.ndarray] | None,
    velocity_coefficients: list[np.ndarray] | None,
    acceleration_coefficients: list[np.ndarray] | None,
    rng: np.random.Generator,
) -> np.ndarray:
    if position_coefficients is None and velocity_coefficients is None and acceleration_coefficients is None:
        return np.zeros(schedule.toa_seconds.size, dtype=float)
    common_design_matrix = _fourier_design_matrix(
        schedule.toa_seconds,
        common_frequencies_hz,
        common_reference_time_seconds,
    )
    dt_seconds = np.asarray(schedule.toa_seconds - common_reference_time_seconds, dtype=float)
    position_component = np.zeros(schedule.toa_seconds.size, dtype=float)
    velocity_component = np.zeros(schedule.toa_seconds.size, dtype=float)
    acceleration_component = np.zeros(schedule.toa_seconds.size, dtype=float)
    if position_coefficients is not None:
        position_component = sum(
            float(pulsar.direction_unit_vector[axis]) * (common_design_matrix @ coefficients)
            for axis, coefficients in enumerate(position_coefficients)
        )
    if velocity_coefficients is not None:
        velocity_component = sum(
            float(pulsar.direction_unit_vector[axis]) * (common_design_matrix @ coefficients) * (dt_seconds / _ONE_YEAR_SECONDS)
            for axis, coefficients in enumerate(velocity_coefficients)
        )
    if acceleration_coefficients is not None:
        acceleration_component = sum(
            float(pulsar.direction_unit_vector[axis])
            * (common_design_matrix @ coefficients)
            * (dt_seconds / _ONE_YEAR_SECONDS) ** 2
            for axis, coefficients in enumerate(acceleration_coefficients)
        )
    annual_phase = 2.0 * math.pi * np.asarray(schedule.toa_mjd / 365.25, dtype=float)
    orbital_track = np.stack(
        [
            np.cos(annual_phase),
            np.sin(annual_phase),
            float(common_mode_systematics.ephemeris_orbital_harmonic_ratio) * np.cos(2.0 * annual_phase),
        ],
        axis=1,
    )
    orbital_component = (
        float(common_mode_systematics.ephemeris_orbital_amplitude_seconds)
        * orbital_track
        @ np.asarray(pulsar.direction_unit_vector, dtype=float)
    )
    jupiter_component = _ephemeris_planetary_track(
        schedule,
        pulsar,
        common_mode_systematics.ephemeris_jupiter_amplitude_seconds,
        11.86,
        common_mode_systematics.ephemeris_planet_phase_scatter_radians,
        common_mode_systematics.ephemeris_orbital_harmonic_ratio,
        common_mode_systematics.ephemeris_planet_drift_fraction,
        common_mode_systematics.ephemeris_earth_orbit_sideband_ratio,
        rng,
    )
    saturn_component = _ephemeris_planetary_track(
        schedule,
        pulsar,
        common_mode_systematics.ephemeris_saturn_amplitude_seconds,
        29.46,
        common_mode_systematics.ephemeris_planet_phase_scatter_radians,
        common_mode_systematics.ephemeris_planet_harmonic_ratio,
        common_mode_systematics.ephemeris_planet_drift_fraction,
        common_mode_systematics.ephemeris_earth_orbit_sideband_ratio,
        rng,
    )
    uranus_component = _ephemeris_planetary_track(
        schedule,
        pulsar,
        common_mode_systematics.ephemeris_uranus_amplitude_seconds,
        84.01,
        common_mode_systematics.ephemeris_planet_phase_scatter_radians,
        common_mode_systematics.ephemeris_planet_harmonic_ratio,
        common_mode_systematics.ephemeris_planet_drift_fraction,
        common_mode_systematics.ephemeris_earth_orbit_sideband_ratio,
        rng,
    )
    neptune_component = _ephemeris_planetary_track(
        schedule,
        pulsar,
        common_mode_systematics.ephemeris_neptune_amplitude_seconds,
        164.8,
        common_mode_systematics.ephemeris_planet_phase_scatter_radians,
        0.8 * common_mode_systematics.ephemeris_planet_harmonic_ratio,
        0.7 * common_mode_systematics.ephemeris_planet_drift_fraction,
        0.8 * common_mode_systematics.ephemeris_earth_orbit_sideband_ratio,
        rng,
    )
    breathing_phase = 2.0 * math.pi * np.asarray(schedule.toa_seconds - schedule.toa_seconds[0], dtype=float) / max(
        19.0 * _ONE_YEAR_SECONDS,
        1.0,
    )
    breathing_projection = 0.5 * (3.0 * float(pulsar.direction_unit_vector[2]) ** 2 - 1.0)
    breathing_component = (
        float(common_mode_systematics.ephemeris_ssb_breathing_amplitude_seconds)
        * breathing_projection
        * (
            np.sin(breathing_phase + float(rng.normal(0.0, common_mode_systematics.ephemeris_planet_phase_scatter_radians)))
            + 0.5 * common_mode_systematics.ephemeris_planet_harmonic_ratio * np.cos(2.0 * breathing_phase)
        )
    )
    return (
        position_component
        + velocity_component
        + acceleration_component
        + orbital_component
        + jupiter_component
        + saturn_component
        + uranus_component
        + neptune_component
        + breathing_component
    )


def _sample_dm_fourier_component(
    basis: ResidualFourierBasis,
    schedule: ObservationSchedule,
    *,
    amplitude: float,
    gamma: float,
    n_modes: int,
    reference_frequency_mhz: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if amplitude <= 0.0:
        zeros = np.zeros(2 * basis.frequencies_hz.size, dtype=float)
        return np.zeros(schedule.toa_seconds.size, dtype=float), zeros, zeros, np.zeros(basis.frequencies_hz.size, dtype=float)
    component_parameters = PulsarNoiseParameters(
        pulsar_name=schedule.pulsar_name,
        sigma_toa_seconds=0.0,
        efac=1.0,
        equad_seconds=0.0,
        white_noise_std_seconds=0.0,
        A_red=amplitude,
        gamma_red=gamma,
        n_red_modes=n_modes,
        A_dm=amplitude,
        gamma_dm=gamma,
        n_dm_modes=n_modes,
        A_dm_slow=0.0,
        gamma_dm_slow=gamma,
        n_dm_modes_slow=1,
        A_dm_fast=0.0,
        gamma_dm_fast=gamma,
        n_dm_modes_fast=1,
        solar_wind_amplitude_seconds=0.0,
        dm_event_amplitude_seconds=0.0,
        dm_jump_amplitude_seconds=0.0,
    )
    coefficients, variances, psd = _sample_red_noise_coefficients(basis, component_parameters, rng)
    chromatic_scale = _chromatic_dm_scaling(schedule.observing_frequency_mhz, reference_frequency_mhz)
    component = (basis.design_matrix @ coefficients) * chromatic_scale
    return component, coefficients, variances, psd


def _sample_solar_wind_dm_component(
    schedule: ObservationSchedule,
    dm_noise: DMNoiseConfig,
    amplitude_seconds: float,
    rng: np.random.Generator,
) -> np.ndarray:
    if not dm_noise.solar_wind_enabled or amplitude_seconds <= 0.0:
        return np.zeros(schedule.toa_seconds.size, dtype=float)
    phase_days = float(rng.normal(0.0, dm_noise.solar_wind_phase_scatter_days))
    orbital_phase = 2.0 * math.pi * ((schedule.toa_mjd + phase_days) / 365.25)
    annual = np.sin(orbital_phase) + float(dm_noise.solar_wind_harmonic_ratio) * np.sin(2.0 * orbital_phase)
    chromatic_scale = _chromatic_dm_scaling(schedule.observing_frequency_mhz, dm_noise.reference_frequency_mhz)
    return float(amplitude_seconds) * annual * chromatic_scale


def _sample_dm_event_component(
    schedule: ObservationSchedule,
    dm_noise: DMNoiseConfig,
    amplitude_seconds: float,
    rng: np.random.Generator,
) -> np.ndarray:
    if amplitude_seconds <= 0.0 or dm_noise.dm_event_rate_per_year <= 0.0 or dm_noise.dm_event_duration_days <= 0.0:
        return np.zeros(schedule.toa_seconds.size, dtype=float)
    span_years = max(float(schedule.span_days) / 365.25, 1.0 / 365.25)
    n_events = int(rng.poisson(dm_noise.dm_event_rate_per_year * span_years))
    if n_events == 0:
        return np.zeros(schedule.toa_seconds.size, dtype=float)
    component = np.zeros(schedule.toa_seconds.size, dtype=float)
    t_days = np.asarray(schedule.toa_mjd - schedule.toa_mjd[0], dtype=float)
    for _ in range(n_events):
        center_days = float(rng.uniform(0.0, max(float(schedule.span_days), 1.0)))
        width_days = float(
            np.clip(
                dm_noise.dm_event_duration_days * math.exp(rng.normal(0.0, 0.45)),
                3.0,
                max(float(schedule.span_days), 3.0),
            )
        )
        signed_amplitude = float(rng.laplace(0.0, amplitude_seconds))
        component += signed_amplitude * np.exp(-0.5 * ((t_days - center_days) / width_days) ** 2)
    chromatic_scale = _chromatic_dm_scaling(schedule.observing_frequency_mhz, dm_noise.reference_frequency_mhz)
    return component * chromatic_scale


def _sample_dm_jump_component(
    schedule: ObservationSchedule,
    dm_noise: DMNoiseConfig,
    amplitude_seconds: float,
    rng: np.random.Generator,
) -> np.ndarray:
    if amplitude_seconds <= 0.0 or dm_noise.dm_jump_rate_per_year <= 0.0:
        return np.zeros(schedule.toa_seconds.size, dtype=float)
    span_years = max(float(schedule.span_days) / 365.25, 1.0 / 365.25)
    n_jumps = int(rng.poisson(dm_noise.dm_jump_rate_per_year * span_years))
    if n_jumps == 0:
        return np.zeros(schedule.toa_seconds.size, dtype=float)
    component = np.zeros(schedule.toa_seconds.size, dtype=float)
    t_days = np.asarray(schedule.toa_mjd - schedule.toa_mjd[0], dtype=float)
    for _ in range(n_jumps):
        jump_day = float(rng.uniform(0.0, max(float(schedule.span_days), 1.0)))
        signed_amplitude = float(rng.normal(0.0, amplitude_seconds))
        component += signed_amplitude * (t_days >= jump_day)
    chromatic_scale = _chromatic_dm_scaling(schedule.observing_frequency_mhz, dm_noise.reference_frequency_mhz)
    return component * chromatic_scale


def sample_noise_residuals(
    pulsars: list[PulsarMetadata],
    schedules: list[ObservationSchedule],
    residual_bases: list[ResidualFourierBasis],
    white_noise: WhiteNoiseConfig,
    red_noise: RedNoiseConfig,
    dm_noise: DMNoiseConfig,
    array_heterogeneity: ArrayHeterogeneityConfig,
    common_mode_systematics: CommonModeSystematicsConfig,
    intrinsic_rng: np.random.Generator,
    common_mode_rng: np.random.Generator,
) -> NoiseResidualComponents:
    # Intrinsic red noise is approximated in the residual Fourier basis already used by the
    # GW background sampler. This represents a stationary achromatic process over the finite
    # observing span, but it does not model chromatic DM, clock, or ephemeris systematics.
    if len(pulsars) != len(schedules) or len(pulsars) != len(residual_bases):
        raise ValueError("pulsars, schedules, and residual_bases must have matching lengths.")

    parameters = resolve_pulsar_noise_parameters(
        pulsars,
        white_noise,
        red_noise,
        dm_noise,
        array_heterogeneity,
        intrinsic_rng,
    )
    white_timeseries: list[ResidualTimeseries] = []
    red_timeseries: list[ResidualTimeseries] = []
    dm_timeseries: list[ResidualTimeseries] = []
    clock_timeseries: list[ResidualTimeseries] = []
    ephemeris_timeseries: list[ResidualTimeseries] = []
    backend_timeseries: list[ResidualTimeseries] = []
    band_chromatic_timeseries: list[ResidualTimeseries] = []
    common_mode_timeseries: list[ResidualTimeseries] = []
    total_noise_timeseries: list[ResidualTimeseries] = []
    white_rms: list[float] = []
    red_rms: list[float] = []
    dm_rms: list[float] = []
    clock_rms: list[float] = []
    ephemeris_rms: list[float] = []
    backend_rms: list[float] = []
    band_chromatic_rms: list[float] = []
    red_coefficient_variances: list[np.ndarray] = []
    red_coefficients: list[np.ndarray] = []
    red_psd: list[np.ndarray] = []
    dm_coefficients: list[np.ndarray] = []
    dm_coefficient_variances: list[np.ndarray] = []
    dm_psd: list[np.ndarray] = []
    dm_slow_rms: list[float] = []
    dm_fast_rms: list[float] = []
    dm_solar_wind_rms: list[float] = []
    dm_event_rms: list[float] = []
    dm_jump_rms: list[float] = []
    clock_coefficients: list[np.ndarray] = []
    ephemeris_coefficients: list[np.ndarray] = []
    backend_coefficients: list[np.ndarray] = []
    backend_history_rms: list[float] = []
    backend_era_history_rms: list[float] = []
    band_chromatic_drift_rms: list[float] = []

    common_reference_time_seconds = float(
        np.mean(
            np.concatenate([np.asarray(schedule.toa_seconds, dtype=float) for schedule in schedules], axis=0)
        )
    )
    common_span_seconds = max(float(schedule.span_days) * 86400.0 for schedule in schedules)
    common_frequencies_hz = np.arange(1, residual_bases[0].frequencies_hz.size + 1, dtype=float) / max(
        common_span_seconds,
        _ONE_YEAR_SECONDS,
    )
    max_span_days = max(float(schedule.span_days) for schedule in schedules)
    observation_band_centers = np.unique(
        np.concatenate([np.asarray(schedule.nominal_band_center_mhz, dtype=float) for schedule in schedules], axis=0)
    )
    observation_band_count = int(observation_band_centers.size)
    era_edges_mjd = _array_era_edges_mjd(schedules, common_mode_systematics.backend_history_regularization_years)

    clock_shared_coefficients: np.ndarray | None = None
    if common_mode_systematics.clock_enabled:
        clock_shared_coefficients, _, _ = _sample_shared_red_process(
            common_frequencies_hz,
            a_red=common_mode_systematics.clock_A_red,
            gamma_red=common_mode_systematics.clock_gamma_red,
            n_red_modes=common_mode_systematics.clock_n_modes,
            rng=common_mode_rng,
        )
    ephemeris_shared_coefficients: list[np.ndarray] | None = None
    if common_mode_systematics.ephemeris_enabled:
        ephemeris_shared_coefficients = [
            _sample_shared_red_process(
                common_frequencies_hz,
                a_red=common_mode_systematics.ephemeris_A_red,
                gamma_red=common_mode_systematics.ephemeris_gamma_red,
                n_red_modes=common_mode_systematics.ephemeris_n_modes,
                rng=common_mode_rng,
            )[0]
            for _ in range(3)
        ]
    ephemeris_velocity_shared_coefficients: list[np.ndarray] | None = None
    if common_mode_systematics.ephemeris_enabled:
        ephemeris_velocity_shared_coefficients = [
            _sample_shared_red_process(
                common_frequencies_hz,
                a_red=common_mode_systematics.ephemeris_velocity_A_red,
                gamma_red=common_mode_systematics.ephemeris_velocity_gamma_red,
                n_red_modes=common_mode_systematics.ephemeris_velocity_n_modes,
                rng=common_mode_rng,
            )[0]
            for _ in range(3)
        ]
    ephemeris_acceleration_shared_coefficients: list[np.ndarray] | None = None
    if common_mode_systematics.ephemeris_enabled:
        ephemeris_acceleration_shared_coefficients = [
            _sample_shared_red_process(
                common_frequencies_hz,
                a_red=common_mode_systematics.ephemeris_acceleration_A_red,
                gamma_red=common_mode_systematics.ephemeris_acceleration_gamma_red,
                n_red_modes=common_mode_systematics.ephemeris_acceleration_n_modes,
                rng=common_mode_rng,
            )[0]
            for _ in range(3)
        ]
    backend_shared_coefficients: dict[float, np.ndarray] = {}
    if common_mode_systematics.backend_enabled:
        for band_center in observation_band_centers:
            backend_shared_coefficients[float(band_center)] = _sample_shared_red_process(
                common_frequencies_hz,
                a_red=common_mode_systematics.backend_A_red,
                gamma_red=common_mode_systematics.backend_gamma_red,
                n_red_modes=common_mode_systematics.backend_n_modes,
                rng=common_mode_rng,
            )[0]
    band_common_shared_coefficients: np.ndarray | None = None
    if common_mode_systematics.band_common_chromatic_enabled:
        band_common_shared_coefficients, _, _ = _sample_shared_red_process(
            common_frequencies_hz,
            a_red=max(common_mode_systematics.band_common_chromatic_amplitude_seconds, 1.0e-18),
            gamma_red=max(common_mode_systematics.band_common_chromatic_spectral_index, 1.0),
            n_red_modes=min(common_frequencies_hz.size, residual_bases[0].frequencies_hz.size),
            rng=common_mode_rng,
        )

    for pulsar, schedule, basis, parameter in zip(pulsars, schedules, residual_bases, parameters, strict=True):
        if schedule.pulsar_name != pulsar.name or basis.pulsar_name != pulsar.name:
            raise ValueError("Noise sampling inputs must be aligned in pulsar order.")

        white_component = intrinsic_rng.normal(
            loc=0.0,
            scale=parameter.white_noise_std_seconds,
            size=schedule.toa_seconds.shape,
        )
        red_fourier_coefficients, red_variances, red_power_spectral_density = _sample_red_noise_coefficients(
            basis,
            parameter,
            intrinsic_rng,
        )
        red_component = basis.design_matrix @ red_fourier_coefficients
        if dm_noise.enabled:
            dm_mid_component, dm_mid_coefficients, dm_mid_variances, dm_mid_psd = _sample_dm_fourier_component(
                basis,
                schedule,
                amplitude=parameter.A_dm,
                gamma=parameter.gamma_dm,
                n_modes=parameter.n_dm_modes,
                reference_frequency_mhz=dm_noise.reference_frequency_mhz,
                rng=intrinsic_rng,
            )
            dm_slow_component, dm_slow_coefficients, dm_slow_variances, dm_slow_psd = _sample_dm_fourier_component(
                basis,
                schedule,
                amplitude=parameter.A_dm_slow,
                gamma=parameter.gamma_dm_slow,
                n_modes=parameter.n_dm_modes_slow,
                reference_frequency_mhz=dm_noise.reference_frequency_mhz,
                rng=intrinsic_rng,
            )
            dm_fast_component, dm_fast_coefficients, dm_fast_variances, dm_fast_psd = _sample_dm_fourier_component(
                basis,
                schedule,
                amplitude=parameter.A_dm_fast,
                gamma=parameter.gamma_dm_fast,
                n_modes=parameter.n_dm_modes_fast,
                reference_frequency_mhz=dm_noise.reference_frequency_mhz,
                rng=intrinsic_rng,
            )
            dm_solar_wind_component = _sample_solar_wind_dm_component(
                schedule,
                dm_noise,
                parameter.solar_wind_amplitude_seconds,
                intrinsic_rng,
            )
            dm_event_component = _sample_dm_event_component(
                schedule,
                dm_noise,
                parameter.dm_event_amplitude_seconds,
                intrinsic_rng,
            )
            dm_jump_component = _sample_dm_jump_component(
                schedule,
                dm_noise,
                parameter.dm_jump_amplitude_seconds,
                intrinsic_rng,
            )
            dm_component = (
                dm_mid_component
                + dm_slow_component
                + dm_fast_component
                + dm_solar_wind_component
                + dm_event_component
                + dm_jump_component
            )
            dm_fourier_coefficients = dm_mid_coefficients + dm_slow_coefficients + dm_fast_coefficients
            dm_variances = dm_mid_variances + dm_slow_variances + dm_fast_variances
            dm_power_spectral_density = dm_mid_psd + dm_slow_psd + dm_fast_psd
        else:
            dm_fourier_coefficients = np.zeros(2 * basis.frequencies_hz.size, dtype=float)
            dm_variances = np.zeros(2 * basis.frequencies_hz.size, dtype=float)
            dm_power_spectral_density = np.zeros(basis.frequencies_hz.size, dtype=float)
            dm_component = np.zeros_like(red_component)
            dm_slow_component = np.zeros_like(red_component)
            dm_fast_component = np.zeros_like(red_component)
            dm_solar_wind_component = np.zeros_like(red_component)
            dm_event_component = np.zeros_like(red_component)
            dm_jump_component = np.zeros_like(red_component)
        common_design_matrix = _fourier_design_matrix(
            schedule.toa_seconds,
            common_frequencies_hz,
            common_reference_time_seconds,
        )
        visibility_weight = _systematics_visibility_weight(
            pulsar,
            schedule,
            max_span_days,
            observation_band_count,
            common_mode_systematics,
        )
        if clock_shared_coefficients is None:
            clock_component = np.zeros_like(red_component)
        else:
            clock_component = visibility_weight * (common_design_matrix @ clock_shared_coefficients)
        ephemeris_component = visibility_weight * _sample_ephemeris_component(
            pulsar,
            schedule,
            common_mode_systematics,
            common_frequencies_hz,
            common_reference_time_seconds,
            ephemeris_shared_coefficients,
            ephemeris_velocity_shared_coefficients,
            ephemeris_acceleration_shared_coefficients,
            common_mode_rng,
        )
        backend_component = np.zeros_like(red_component)
        backend_history_component = np.zeros_like(red_component)
        backend_era_component = np.zeros_like(red_component)
        if common_mode_systematics.backend_enabled:
            for band_center, coefficients in backend_shared_coefficients.items():
                band_mask = np.isclose(schedule.nominal_band_center_mhz, float(band_center), atol=1.0e-6)
                if not np.any(band_mask):
                    continue
                band_scale = _backend_band_scale(
                    float(band_center),
                    common_mode_systematics.backend_band_scaling_power,
                )
                backend_component += (
                    visibility_weight * band_scale * band_mask.astype(float) * (common_design_matrix @ coefficients)
                )
                backend_component += visibility_weight * _sample_backend_step_component(
                    schedule,
                    float(band_center),
                    common_mode_systematics.backend_step_amplitude_seconds,
                    common_mode_rng,
                )
                backend_component += visibility_weight * _sample_backend_drift_component(
                    schedule,
                    float(band_center),
                    common_mode_systematics.backend_drift_amplitude_seconds,
                    common_mode_systematics.backend_band_scaling_power,
                    common_mode_rng,
                )
                backend_history_piece = _sample_backend_segment_drift_component(
                    schedule,
                    float(band_center),
                    common_mode_systematics.backend_segment_drift_amplitude_seconds,
                    common_mode_systematics.backend_band_scaling_power,
                    common_mode_systematics.backend_history_regularization_years,
                    common_mode_rng,
                )
                backend_history_component += visibility_weight * backend_history_piece
                backend_era_piece = _sample_backend_era_history_component(
                    schedule,
                    float(band_center),
                    common_mode_systematics.backend_step_amplitude_seconds,
                    common_mode_systematics.backend_band_scaling_power,
                    era_edges_mjd,
                    common_mode_systematics.backend_era_overlap_fraction,
                    common_mode_rng,
                )
                backend_era_component += visibility_weight * backend_era_piece
                backend_component += visibility_weight * _sample_backend_switch_component(
                    schedule,
                    float(band_center),
                    common_mode_systematics.backend_step_amplitude_seconds,
                    common_mode_systematics.backend_switch_rate_per_year,
                    common_mode_systematics.backend_band_scaling_power,
                    common_mode_rng,
                )
                backend_component += visibility_weight * _sample_backend_band_event_component(
                    schedule,
                    float(band_center),
                    common_mode_systematics.backend_band_event_amplitude_seconds,
                    common_mode_systematics.backend_band_scaling_power,
                    common_mode_rng,
                )
                if common_mode_systematics.backend_crossband_coupling_fraction > 0.0:
                    coupled = visibility_weight * common_mode_systematics.backend_crossband_coupling_fraction * band_scale
                    backend_component += coupled * (common_design_matrix @ coefficients)
            backend_component += backend_history_component + backend_era_component
        if common_mode_systematics.band_common_chromatic_enabled:
            band_chromatic_component, band_chromatic_drift_component = _sample_band_common_chromatic_component(
                schedule,
                common_mode_systematics.band_common_chromatic_amplitude_seconds,
                common_mode_systematics.band_common_chromatic_spectral_index,
                common_mode_systematics.band_common_chromatic_drift_amplitude_seconds,
                band_common_shared_coefficients,
                common_design_matrix,
                era_edges_mjd,
                common_mode_rng,
            )
            band_chromatic_component *= visibility_weight
            band_chromatic_drift_component *= visibility_weight
        else:
            band_chromatic_component = np.zeros_like(red_component)
            band_chromatic_drift_component = np.zeros_like(red_component)
        common_mode_component = clock_component + ephemeris_component + backend_component + band_chromatic_component
        total_noise = white_component + red_component + dm_component + common_mode_component

        white_timeseries.append(_as_timeseries(schedule, white_component))
        red_timeseries.append(_as_timeseries(schedule, red_component))
        dm_timeseries.append(_as_timeseries(schedule, dm_component))
        clock_timeseries.append(_as_timeseries(schedule, clock_component))
        ephemeris_timeseries.append(_as_timeseries(schedule, ephemeris_component))
        backend_timeseries.append(_as_timeseries(schedule, backend_component))
        band_chromatic_timeseries.append(_as_timeseries(schedule, band_chromatic_component))
        common_mode_timeseries.append(_as_timeseries(schedule, common_mode_component))
        total_noise_timeseries.append(_as_timeseries(schedule, total_noise))

        white_rms.append(float(np.sqrt(np.mean(white_component**2))) if white_component.size else 0.0)
        red_rms.append(float(np.sqrt(np.mean(red_component**2))) if red_component.size else 0.0)
        dm_rms.append(float(np.sqrt(np.mean(dm_component**2))) if dm_component.size else 0.0)
        dm_slow_rms.append(float(np.sqrt(np.mean(dm_slow_component**2))) if dm_slow_component.size else 0.0)
        dm_fast_rms.append(float(np.sqrt(np.mean(dm_fast_component**2))) if dm_fast_component.size else 0.0)
        dm_solar_wind_rms.append(
            float(np.sqrt(np.mean(dm_solar_wind_component**2))) if dm_solar_wind_component.size else 0.0
        )
        dm_event_rms.append(float(np.sqrt(np.mean(dm_event_component**2))) if dm_event_component.size else 0.0)
        dm_jump_rms.append(float(np.sqrt(np.mean(dm_jump_component**2))) if dm_jump_component.size else 0.0)
        clock_rms.append(float(np.sqrt(np.mean(clock_component**2))) if clock_component.size else 0.0)
        ephemeris_rms.append(float(np.sqrt(np.mean(ephemeris_component**2))) if ephemeris_component.size else 0.0)
        backend_rms.append(float(np.sqrt(np.mean(backend_component**2))) if backend_component.size else 0.0)
        band_chromatic_rms.append(
            float(np.sqrt(np.mean(band_chromatic_component**2))) if band_chromatic_component.size else 0.0
        )
        backend_history_rms.append(
            float(np.sqrt(np.mean(backend_history_component**2))) if backend_history_component.size else 0.0
        )
        backend_era_history_rms.append(
            float(np.sqrt(np.mean(backend_era_component**2))) if backend_era_component.size else 0.0
        )
        band_chromatic_drift_rms.append(
            float(np.sqrt(np.mean(band_chromatic_drift_component**2))) if band_chromatic_drift_component.size else 0.0
        )
        red_coefficient_variances.append(red_variances)
        red_coefficients.append(red_fourier_coefficients)
        red_psd.append(red_power_spectral_density)
        dm_coefficient_variances.append(dm_variances)
        dm_coefficients.append(dm_fourier_coefficients)
        dm_psd.append(dm_power_spectral_density)
        clock_coefficients.append(
            np.asarray(clock_shared_coefficients, dtype=float)
            if clock_shared_coefficients is not None
            else np.zeros(2 * basis.frequencies_hz.size, dtype=float)
        )
        if ephemeris_shared_coefficients is None:
            ephemeris_coefficients.append(np.zeros((3, 2 * basis.frequencies_hz.size), dtype=float))
        else:
            ephemeris_coefficients.append(np.stack(ephemeris_shared_coefficients, axis=0))
        if not backend_shared_coefficients:
            backend_coefficients.append(np.zeros((0, 2 * basis.frequencies_hz.size), dtype=float))
        else:
            backend_coefficients.append(np.stack(list(backend_shared_coefficients.values()), axis=0))

    return NoiseResidualComponents(
        white_noise=white_timeseries,
        red_noise=red_timeseries,
        dm_noise=dm_timeseries,
        clock_noise=clock_timeseries,
        ephemeris_noise=ephemeris_timeseries,
        backend_noise=backend_timeseries,
        common_mode_noise=common_mode_timeseries,
        total_noise=total_noise_timeseries,
        parameters=parameters,
        diagnostics={
            "white_noise_rms_seconds_per_pulsar": np.asarray(white_rms, dtype=float),
            "white_noise_std_seconds_per_pulsar": np.asarray(
                [parameter.white_noise_std_seconds for parameter in parameters],
                dtype=float,
            ),
            "red_noise_rms_seconds_per_pulsar": np.asarray(red_rms, dtype=float),
            "dm_noise_rms_seconds_per_pulsar": np.asarray(dm_rms, dtype=float),
            "dm_noise_slow_rms_seconds_per_pulsar": np.asarray(dm_slow_rms, dtype=float),
            "dm_noise_fast_rms_seconds_per_pulsar": np.asarray(dm_fast_rms, dtype=float),
            "dm_solar_wind_rms_seconds_per_pulsar": np.asarray(dm_solar_wind_rms, dtype=float),
            "dm_event_rms_seconds_per_pulsar": np.asarray(dm_event_rms, dtype=float),
            "dm_jump_rms_seconds_per_pulsar": np.asarray(dm_jump_rms, dtype=float),
            "clock_noise_rms_seconds_per_pulsar": np.asarray(clock_rms, dtype=float),
            "ephemeris_noise_rms_seconds_per_pulsar": np.asarray(ephemeris_rms, dtype=float),
            "backend_noise_rms_seconds_per_pulsar": np.asarray(backend_rms, dtype=float),
            "band_common_chromatic_rms_seconds_per_pulsar": np.asarray(band_chromatic_rms, dtype=float),
            "backend_history_rms_seconds_per_pulsar": np.asarray(backend_history_rms, dtype=float),
            "backend_era_history_rms_seconds_per_pulsar": np.asarray(backend_era_history_rms, dtype=float),
            "band_common_chromatic_drift_rms_seconds_per_pulsar": np.asarray(band_chromatic_drift_rms, dtype=float),
            "red_noise_coefficients_seconds": np.stack(red_coefficients, axis=0),
            "red_noise_coefficient_variances_seconds2": np.stack(red_coefficient_variances, axis=0),
            "red_noise_psd_seconds3": np.stack(red_psd, axis=0),
            "dm_noise_coefficients_seconds": np.stack(dm_coefficients, axis=0),
            "dm_noise_coefficient_variances_seconds2": np.stack(dm_coefficient_variances, axis=0),
            "dm_noise_psd_seconds3": np.stack(dm_psd, axis=0),
            "dm_reference_frequency_mhz": float(dm_noise.reference_frequency_mhz),
            "dm_multiscale_enabled": bool(dm_noise.enabled),
            "solar_wind_enabled": bool(dm_noise.solar_wind_enabled),
            "clock_noise_coefficients_seconds": np.stack(clock_coefficients, axis=0),
            "ephemeris_noise_coefficients_seconds": np.stack(ephemeris_coefficients, axis=0),
            "backend_noise_coefficients_seconds": np.stack(backend_coefficients, axis=0),
            "backend_band_centers_mhz": np.asarray(observation_band_centers, dtype=float),
            "band_common_chromatic_enabled": bool(common_mode_systematics.band_common_chromatic_enabled),
            "band_common_chromatic_spectral_index": float(common_mode_systematics.band_common_chromatic_spectral_index),
            "band_common_chromatic_drift_amplitude_seconds": float(common_mode_systematics.band_common_chromatic_drift_amplitude_seconds),
            "backend_crossband_coupling_fraction": float(common_mode_systematics.backend_crossband_coupling_fraction),
            "backend_history_regularization_years": float(common_mode_systematics.backend_history_regularization_years),
            "backend_era_overlap_fraction": float(common_mode_systematics.backend_era_overlap_fraction),
            "systematics_era_edges_mjd": np.asarray(era_edges_mjd, dtype=float),
            "ephemeris_planet_drift_fraction": float(common_mode_systematics.ephemeris_planet_drift_fraction),
            "ephemeris_earth_orbit_sideband_ratio": float(common_mode_systematics.ephemeris_earth_orbit_sideband_ratio),
            "systematics_visibility_weight_per_pulsar": np.asarray(
                [
                    _systematics_visibility_weight(
                        pulsar,
                        schedule,
                        max_span_days,
                        observation_band_count,
                        common_mode_systematics,
                    )
                    for pulsar, schedule in zip(pulsars, schedules, strict=True)
                ],
                dtype=float,
            ),
            "systematics_max_span_days": float(max_span_days),
            "array_heterogeneity_enabled": bool(array_heterogeneity.enabled),
            "common_mode_systematics_enabled": {
                "clock": bool(common_mode_systematics.clock_enabled),
                "ephemeris": bool(common_mode_systematics.ephemeris_enabled),
                "backend": bool(common_mode_systematics.backend_enabled),
            },
            "ephemeris_acceleration_noise_coefficients_seconds": (
                np.stack(ephemeris_acceleration_shared_coefficients, axis=0)
                if ephemeris_acceleration_shared_coefficients is not None
                else np.zeros((3, 2 * residual_bases[0].frequencies_hz.size), dtype=float)
            ),
            "dm_noise_enabled": bool(dm_noise.enabled),
        },
    )
