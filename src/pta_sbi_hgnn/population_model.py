from __future__ import annotations

import math

import numpy as np

from .config import PrototypeConfig
from .cosmology import CosmologyBackend, build_cosmology_backend
from .types import Grids, PopulationModelResult

_G_SI = 6.67430e-11
_C_SI = 299792458.0
_MPC_TO_M = 3.085677581491367e22
_M_SUN_KG = 1.98847e30



def _single_source_strain(
    chirp_mass_msun: np.ndarray,
    redshift: np.ndarray,
    frequency_hz: np.ndarray,
    luminosity_distance_mpc: np.ndarray,
) -> np.ndarray:
    detector_frame_chirp_mass_kg = chirp_mass_msun * (1.0 + redshift) * _M_SUN_KG
    distance_m = np.clip(luminosity_distance_mpc * _MPC_TO_M, 1.0, None)
    mass_term = 2.0 * np.power(_G_SI * detector_frame_chirp_mass_kg, 5.0 / 3.0)
    frequency_term = np.power(math.pi * frequency_hz, 2.0 / 3.0)
    denominator = np.power(_C_SI, 4.0) * distance_m
    return mass_term * frequency_term / denominator



def _effective_source_count(second: np.ndarray, fourth: np.ndarray) -> np.ndarray:
    return np.divide(np.square(second), np.maximum(fourth, 1.0e-30))



def compute_population_terms(
    config: PrototypeConfig,
    grids: Grids,
    cosmology: CosmologyBackend | None = None,
) -> PopulationModelResult:
    backend = cosmology or build_cosmology_backend(config.cosmology)

    frequencies = grids.frequencies_hz[:, None, None]
    redshifts = grids.redshifts[None, :, None]
    masses = grids.masses_msun[None, None, :]

    delta_f = grids.frequency_bin_widths_hz[:, None, None]
    delta_z = grids.redshift_bin_widths[None, :, None]
    delta_logm = (
        2.0 * np.arcsinh(grids.mass_bin_widths_msun / (2.0 * grids.masses_msun))
    )[None, None, :]

    luminosity_distance_mpc = backend.luminosity_distance_mpc(grids.redshifts)[None, :, None]
    differential_volume_per_sr = backend.differential_comoving_volume_mpc3_per_sr(grids.redshifts)[None, :, None]
    pixel_volume = differential_volume_per_sr * grids.sky.pixel_area_sr * delta_z
    growth = backend.growth_factor(grids.redshifts)[None, :, None]

    redshift_pivot = 1.0 + grids.redshifts.min()
    merger_rate_density = np.power(
        np.clip((1.0 + redshifts) / redshift_pivot, 1.0e-30, None),
        -config.population.gamma,
    ) * np.exp(-redshifts / config.population.merger_rate_turnover_z)

    mass_ratio = np.clip(masses / 1.0e9, 1.0e-30, None)
    high_mass_cutoff = np.exp(-np.square(masses / config.population.M_BH_max))
    mass_distribution = np.power(mass_ratio, -1.15) * high_mass_cutoff
    scatter_boost = 1.0 + config.population.epsilon0 * np.square(np.log10(mass_ratio))

    residence_time = np.power(
        np.clip(frequencies / grids.frequencies_hz.min(), 1.0e-30, None),
        -config.population.beta,
    ) / np.maximum(frequencies, 1.0e-30)

    raw_kernel = merger_rate_density * residence_time * pixel_volume * delta_f * delta_logm
    raw_kernel *= mass_distribution * scatter_boost * np.sqrt(growth)

    normalization = float(np.sum(raw_kernel) * grids.sky.pixel_indices.size)
    if normalization <= 0.0:
        expected_counts_iso = np.zeros_like(raw_kernel)
    else:
        expected_counts_iso = config.population.phi_star * raw_kernel / normalization

    chirp_mass_msun = config.population.chirp_mass_fraction * masses
    source_power = _single_source_strain(
        chirp_mass_msun,
        redshifts,
        frequencies,
        luminosity_distance_mpc,
    )
    source_power_squared = np.square(source_power)

    first_moment_iso = expected_counts_iso * source_power
    second_moment_iso = expected_counts_iso * source_power_squared
    fourth_moment_iso = expected_counts_iso * np.square(source_power_squared)

    mean_second_per_frequency = np.sum(second_moment_iso, axis=(1, 2))
    mean_fourth_per_frequency = np.sum(fourth_moment_iso, axis=(1, 2))
    effective_counts_per_frequency = _effective_source_count(mean_second_per_frequency, mean_fourth_per_frequency)
    dominant_fraction_per_frequency = np.max(second_moment_iso, axis=(1, 2)) / np.maximum(mean_second_per_frequency, 1.0e-30)

    diagnostics = {
        "expected_counts_per_frequency_on_sky": np.sum(expected_counts_iso, axis=(1, 2)) * grids.sky.pixel_indices.size,
        "expected_counts_total_on_sky": np.array(
            [float(np.sum(expected_counts_iso) * grids.sky.pixel_indices.size)],
            dtype=float,
        ),
        "merger_rate_density_shape": merger_rate_density[0],
        "residence_time": residence_time[:, 0, 0],
        "differential_volume_per_sr": differential_volume_per_sr[0, :, 0],
        "pixel_volume": pixel_volume[0, :, 0],
        "luminosity_distance_mpc": luminosity_distance_mpc[0, :, 0],
        "growth_factor": growth[0, :, 0],
        "chirp_mass_msun": chirp_mass_msun[0, 0, :],
        "mass_distribution": mass_distribution[0, 0, :],
        "mean_source_strain_per_frequency": np.sum(first_moment_iso, axis=(1, 2)) / np.maximum(
            np.sum(expected_counts_iso, axis=(1, 2)),
            1.0e-30,
        ),
        "second_moment_per_frequency": mean_second_per_frequency,
        "second_moment_per_frequency_per_pixel_bin": mean_second_per_frequency,
        "fourth_moment_per_frequency": mean_fourth_per_frequency,
        "frequency_bin_log_widths": grids.frequency_bin_log_widths,
        "effective_source_count_iso_per_frequency": effective_counts_per_frequency,
        "dominant_fraction_iso_per_frequency": dominant_fraction_per_frequency,
    }
    return PopulationModelResult(
        expected_counts_iso=expected_counts_iso,
        source_power=source_power,
        source_power_squared=source_power_squared,
        first_moment_iso=first_moment_iso,
        second_moment_iso=second_moment_iso,
        fourth_moment_iso=fourth_moment_iso,
        diagnostics=diagnostics,
    )
