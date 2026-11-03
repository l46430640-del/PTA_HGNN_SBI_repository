from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class SkyPixelization:
    pixel_indices: np.ndarray
    sky_dirs: np.ndarray
    lon_deg: np.ndarray
    lat_deg: np.ndarray
    pixel_area_sr: float
    scheme: str


@dataclass(frozen=True)
class Grids:
    frequencies_hz: np.ndarray
    redshifts: np.ndarray
    masses_msun: np.ndarray
    sky: SkyPixelization
    frequency_bin_widths_hz: np.ndarray
    frequency_bin_log_widths: np.ndarray
    redshift_bin_widths: np.ndarray
    mass_bin_widths_msun: np.ndarray


@dataclass(frozen=True)
class LSSField:
    delta: np.ndarray
    total_delta: np.ndarray
    shell_redshifts: np.ndarray
    shell_comoving_widths_mpc: np.ndarray
    cl_model: np.ndarray
    cl_cross_model: np.ndarray
    realized_cl: np.ndarray
    shell_correlation_matrix: np.ndarray
    diagnostics: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PopulationModelResult:
    expected_counts_iso: np.ndarray
    source_power: np.ndarray
    source_power_squared: np.ndarray
    first_moment_iso: np.ndarray
    second_moment_iso: np.ndarray
    fourth_moment_iso: np.ndarray
    diagnostics: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SplitResult:
    foreground_mask: np.ndarray
    background_mask: np.ndarray
    foreground_mean_map: np.ndarray
    background_mean_map: np.ndarray
    background_power_map: np.ndarray
    background_power_total: np.ndarray
    background_fourth_moment_map: np.ndarray
    foreground_total: np.ndarray
    background_total: np.ndarray
    effective_source_count_total: np.ndarray
    effective_source_count_background: np.ndarray
    dominant_fraction: np.ndarray
    foreground_fraction: np.ndarray
    diagnostics: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ForegroundSource:
    freq_index: int
    redshift_index: int
    mass_index: int
    pixel_index: int
    strain_amplitude: float
    frequency_hz: float
    direction_unit_vector: np.ndarray
    lon_deg: float
    lat_deg: float
    phase0: float
    polarization_angle: float
    cos_inclination: float

    def propagation_unit_vector(self) -> np.ndarray:
        return -np.asarray(self.direction_unit_vector, dtype=float)

    def pulsar_delay_seconds(self, pulsar: PulsarMetadata) -> float:
        geometric_factor = 1.0 + float(np.dot(self.propagation_unit_vector(), pulsar.direction_unit_vector))
        return float(pulsar.distance_seconds * max(geometric_factor, 0.0))


@dataclass(frozen=True)
class PulsarMetadata:
    name: str
    lon_deg: float
    lat_deg: float
    direction_unit_vector: np.ndarray
    distance_kpc: float
    distance_seconds: float
    index: int


@dataclass(frozen=True)
class ObservationSchedule:
    pulsar_name: str
    toa_mjd: np.ndarray
    toa_seconds: np.ndarray
    observing_frequency_mhz: np.ndarray
    toa_valid_mask: np.ndarray
    nominal_band_center_mhz: np.ndarray
    nominal_band_count: int
    span_days: float
    mean_cadence_days: float
    target_mean_cadence_days: float
    cadence_jitter_fraction: float
    seasonal_gap_start_day: float
    seasonal_gap_duration_days: float
    min_observations: int


@dataclass(frozen=True)
class ResidualFourierBasis:
    pulsar_name: str
    frequencies_hz: np.ndarray
    angular_frequencies_rad_s: np.ndarray
    reference_time_seconds: float
    time_offsets_seconds: np.ndarray
    design_matrix: np.ndarray
    normalization: str
    time_unit: str
    coefficient_order: str


@dataclass(frozen=True)
class TimingModelDesign:
    pulsar_name: str
    basis_labels: tuple[str, ...]
    physical_basis_labels: tuple[str, ...]
    omitted_basis_labels: tuple[str, ...]
    shared_basis_labels: tuple[str, ...]
    reference_time_seconds: float
    design_matrix: np.ndarray
    physical_design_matrix: np.ndarray
    normal_matrix: np.ndarray
    projector: np.ndarray
    fit_weight_diagonal: np.ndarray
    prior_precision_diagonal: np.ndarray
    prior_precision_matrix: np.ndarray
    coupled_projector_row_blocks: tuple[np.ndarray, ...]
    rank: int
    rcond: float
    joint_design_matrix: np.ndarray | None = None
    joint_weight_diagonal: np.ndarray | None = None
    joint_parameter_covariance: np.ndarray | None = None
    joint_row_bounds: tuple[tuple[int, int], ...] = ()


@dataclass(frozen=True)
class ResidualTimeseries:
    pulsar_name: str
    toa_mjd: np.ndarray
    toa_seconds: np.ndarray
    residual_seconds: np.ndarray


@dataclass(frozen=True)
class PulsarNoiseParameters:
    pulsar_name: str
    sigma_toa_seconds: float
    efac: float
    equad_seconds: float
    white_noise_std_seconds: float
    A_red: float
    gamma_red: float
    n_red_modes: int
    A_dm: float
    gamma_dm: float
    n_dm_modes: int
    A_dm_slow: float
    gamma_dm_slow: float
    n_dm_modes_slow: int
    A_dm_fast: float
    gamma_dm_fast: float
    n_dm_modes_fast: int
    solar_wind_amplitude_seconds: float
    dm_event_amplitude_seconds: float
    dm_jump_amplitude_seconds: float


@dataclass(frozen=True)
class NoiseResidualComponents:
    white_noise: list[ResidualTimeseries]
    red_noise: list[ResidualTimeseries]
    dm_noise: list[ResidualTimeseries]
    clock_noise: list[ResidualTimeseries]
    ephemeris_noise: list[ResidualTimeseries]
    backend_noise: list[ResidualTimeseries]
    common_mode_noise: list[ResidualTimeseries]
    total_noise: list[ResidualTimeseries]
    parameters: list[PulsarNoiseParameters]
    diagnostics: dict[str, Any] = field(default_factory=dict)
