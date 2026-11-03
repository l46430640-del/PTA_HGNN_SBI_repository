from __future__ import annotations

import math

import numpy as np

from .pta_response import tensor_antenna_patterns
from .types import ForegroundSource, PulsarMetadata, ResidualFourierBasis

_TWO_PI = 2.0 * math.pi
_COMPLEX_EPS = 1.0e-30


def shared_residual_frequency_grid(bases: list[ResidualFourierBasis]) -> np.ndarray:
    if not bases:
        raise ValueError("At least one residual Fourier basis is required.")
    lengths = {basis.frequencies_hz.size for basis in bases}
    if len(lengths) != 1:
        raise ValueError("All residual Fourier bases must have the same length.")
    stacked = np.stack([basis.frequencies_hz for basis in bases], axis=0)
    return np.median(stacked, axis=0)


def interpolate_frequency_series(
    source_frequencies_hz: np.ndarray,
    values: np.ndarray,
    target_frequencies_hz: np.ndarray,
) -> np.ndarray:
    source = np.asarray(source_frequencies_hz, dtype=float)
    target = np.asarray(target_frequencies_hz, dtype=float)
    data = np.asarray(values, dtype=float)

    if source.ndim != 1 or target.ndim != 1:
        raise ValueError("Frequency grids must be one-dimensional.")
    if data.shape[0] != source.size:
        raise ValueError("values must have its leading axis aligned with source_frequencies_hz.")

    flat = data.reshape(source.size, -1)
    log_source = np.log(np.clip(source, _COMPLEX_EPS, None))
    log_target = np.log(np.clip(target, _COMPLEX_EPS, None))
    interpolated = np.zeros((target.size, flat.shape[1]), dtype=float)
    for column in range(flat.shape[1]):
        positive_mask = flat[:, column] > 0.0
        if not np.any(positive_mask):
            continue

        positive_source = source[positive_mask]
        positive_values = flat[positive_mask, column]
        in_support = (target >= positive_source[0]) & (target <= positive_source[-1])

        if positive_values.size == 1:
            interpolated[in_support, column] = positive_values[0]
            continue

        interpolated[in_support, column] = np.exp(
            np.interp(
                log_target[in_support],
                log_source[positive_mask],
                np.log(positive_values),
            )
        )
    return interpolated.reshape((target.size,) + data.shape[1:])


def sample_complex_gaussian_coefficients(variance: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    target_variance = np.clip(np.asarray(variance, dtype=float), 0.0, None)
    component_std = np.sqrt(target_variance / 2.0)
    return rng.normal(scale=component_std) + 1j * rng.normal(scale=component_std)


def project_complex_sky_coefficients(
    plus_coefficients: np.ndarray,
    cross_coefficients: np.ndarray,
    pulsar_dirs: np.ndarray,
    sky_dirs: np.ndarray,
) -> np.ndarray:
    f_plus, f_cross = tensor_antenna_patterns(pulsar_dirs, sky_dirs)
    projected_plus = np.einsum("fp,ip->fi", plus_coefficients, f_plus)
    projected_cross = np.einsum("fp,ip->fi", cross_coefficients, f_cross)
    return projected_plus + projected_cross


def evaluate_complex_coefficients_on_basis(
    coefficients: np.ndarray,
    basis: ResidualFourierBasis,
) -> np.ndarray:
    modes = np.asarray(coefficients, dtype=np.complex128)
    if modes.shape != (basis.frequencies_hz.size,):
        raise ValueError("Coefficient shape must match the residual Fourier basis length.")

    phase_shift = np.exp(1j * basis.angular_frequencies_rad_s * basis.reference_time_seconds)
    referenced_modes = modes * phase_shift
    sin_coefficients = -np.imag(referenced_modes)
    cos_coefficients = np.real(referenced_modes)
    return basis.design_matrix @ np.concatenate([sin_coefficients, cos_coefficients], axis=0)


def evaluate_complex_time_series(
    frequencies_hz: np.ndarray,
    coefficients: np.ndarray,
    toa_seconds: np.ndarray,
) -> np.ndarray:
    freqs = np.asarray(frequencies_hz, dtype=float)
    coeffs = np.asarray(coefficients, dtype=np.complex128)
    times = np.asarray(toa_seconds, dtype=float)
    if freqs.shape != coeffs.shape:
        raise ValueError("frequencies_hz and coefficients must share the same one-dimensional shape.")
    phases = _TWO_PI * times[:, None] * freqs[None, :]
    return np.real(np.exp(1j * phases) @ coeffs)


def rotated_antenna_patterns(
    pulsar_direction: np.ndarray,
    source_direction: np.ndarray,
    polarization_angle: float,
) -> tuple[float, float]:
    f_plus, f_cross = tensor_antenna_patterns(
        np.asarray(pulsar_direction, dtype=float)[None, :],
        np.asarray(source_direction, dtype=float)[None, :],
    )
    cos_2psi = math.cos(2.0 * polarization_angle)
    sin_2psi = math.sin(2.0 * polarization_angle)
    rotated_plus = float(f_plus[0, 0] * cos_2psi + f_cross[0, 0] * sin_2psi)
    rotated_cross = float(-f_plus[0, 0] * sin_2psi + f_cross[0, 0] * cos_2psi)
    return rotated_plus, rotated_cross


def single_source_residual_terms(
    source: ForegroundSource,
    pulsar: PulsarMetadata,
    toa_seconds: np.ndarray,
    *,
    include_pulsar_term: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    times = np.asarray(toa_seconds, dtype=float)
    omega = _TWO_PI * float(source.frequency_hz)
    residual_scale_seconds = float(source.strain_amplitude) / max(omega, _COMPLEX_EPS)

    geometric_plus = 0.5 * (1.0 + float(source.cos_inclination) ** 2)
    geometric_cross = float(source.cos_inclination)
    response_plus, response_cross = rotated_antenna_patterns(
        pulsar.direction_unit_vector,
        source.direction_unit_vector,
        float(source.polarization_angle),
    )

    earth_phase = omega * times + float(source.phase0)
    earth_residual = residual_scale_seconds * (
        response_plus * geometric_plus * np.sin(earth_phase)
        + response_cross * geometric_cross * np.cos(earth_phase)
    )

    if not include_pulsar_term:
        return earth_residual, np.zeros_like(earth_residual)

    delay_seconds = source.pulsar_delay_seconds(pulsar)
    pulsar_phase = omega * (times - delay_seconds) + float(source.phase0)
    pulsar_residual = -residual_scale_seconds * (
        response_plus * geometric_plus * np.sin(pulsar_phase)
        + response_cross * geometric_cross * np.cos(pulsar_phase)
    )
    return earth_residual, pulsar_residual
