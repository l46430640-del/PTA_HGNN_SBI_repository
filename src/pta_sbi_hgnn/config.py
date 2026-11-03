from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping

import yaml


class ConfigError(ValueError):
    """Raised when a YAML configuration cannot be normalized safely."""


@dataclass(frozen=True)
class CosmologyConfig:
    backend: str = "flat_lcdm"
    h: float = 0.67
    omega_m: float = 0.315
    omega_b: float = 0.049
    sigma8: float = 0.81
    n_s: float = 0.965


@dataclass(frozen=True)
class FrequencyConfig:
    min_hz: float = 1.0e-9
    max_hz: float = 1.0e-8
    n_bins: int = 4


@dataclass(frozen=True)
class RedshiftConfig:
    min_z: float = 0.1
    max_z: float = 1.0
    n_bins: int = 3


@dataclass(frozen=True)
class MassConfig:
    min_msun: float = 1.0e8
    max_msun: float = 3.0e10
    n_bins: int = 4


@dataclass(frozen=True)
class SkyConfig:
    nside: int = 4
    use_healpy_if_available: bool = True
    require_healpy: bool = False


@dataclass(frozen=True)
class LSSConfig:
    amplitude: float = 0.9
    ell_max: int = 12
    power_spectrum_backend: str = "analytic_linear"
    shell_correlation_width: float = 1.0
    min_k_mpc: float = 1.0e-3
    max_k_mpc: float = 1.0
    shot_noise_fraction: float = 0.02


@dataclass(frozen=True)
class PopulationConfig:
    phi_star: float = 120.0
    epsilon0: float = 0.15
    M_BH_max: float = 1.0e10
    beta: float = 8.0 / 3.0
    gamma: float = 1.0
    b_BH: float = 1.0
    chirp_mass_fraction: float = 2.0 ** (-6.0 / 5.0)
    merger_rate_turnover_z: float = 1.6


@dataclass(frozen=True)
class SplitConfig:
    foreground_threshold: float = 8.0e-3
    effective_source_count_threshold: float = 2.0
    background_power_retention_threshold: float = 0.25


@dataclass(frozen=True)
class BackgroundConfig:
    gaussian_fraction: float = 0.1


@dataclass(frozen=True)
class OutputConfig:
    directory: str = "outputs"
    filename: str = "prototype_output.json"


@dataclass(frozen=True)
class PulsarDistanceConfig:
    distribution: str = "uniform"
    min_kpc: float = 0.5
    max_kpc: float = 4.0


@dataclass(frozen=True)
class ObservationConfig:
    start_mjd: float = 53000.0
    end_mjd: float = 57000.0
    mean_cadence_days: float = 21.0
    cadence_jitter_fraction: float = 0.2
    seasonal_gap_start_day: float = 180.0
    seasonal_gap_duration_days: float = 45.0
    min_observations: int = 32
    radio_band_centers_mhz: tuple[float, ...] = (700.0, 1400.0, 3100.0)
    radio_band_width_fraction: float = 0.12
    multi_band_epoch_fraction: float = 0.0
    max_bands_per_epoch: int = 1
    interband_offset_days: float = 0.0
    epoch_keep_probability: float = 1.0
    band_keep_probability: float = 1.0
    pulsar_quality_state_strength: float = 0.0
    epoch_block_outage_rate: float = 0.0
    epoch_block_length_scale: float = 0.0
    band_coupling_strength: float = 0.0
    history_persistence_strength: float = 0.0
    real_history_library_path: str = ""


@dataclass(frozen=True)
class ArrayHeterogeneityConfig:
    enabled: bool = False
    cadence_fractional_scatter: float = 0.35
    cadence_jitter_scatter: float = 0.15
    seasonal_gap_start_scatter_days: float = 30.0
    seasonal_gap_duration_scatter_days: float = 15.0
    sigma_toa_log10_scatter: float = 0.20
    equad_log10_scatter: float = 0.25
    A_red_log10_scatter: float = 0.35
    gamma_red_scatter: float = 0.35


@dataclass(frozen=True)
class ResidualBasisConfig:
    n_frequencies: int = 20
    f_min_hz: float | None = None
    f_max_hz: float | None = None


@dataclass(frozen=True)
class TimingModelConfig:
    polynomial_order: int = 2
    reference_time: str = "center"
    projector_rcond: float = 1.0e-12
    fit_annual_terms: bool = True
    fit_position_error_terms: bool = True
    fit_proper_motion_terms: bool = True
    fit_parallax_terms: bool = True
    fit_spin_second_derivative_terms: bool = True
    fit_binary_orbital_terms: bool = True
    fit_binary_eccentric_harmonic_terms: bool = True
    fit_binary_period_drift_terms: bool = True
    fit_binary_shapiro_harmonic_terms: bool = True
    fit_binary_annual_sideband_terms: bool = True
    fit_dm_polynomial: bool = True
    dm_polynomial_order: int = 2
    fit_dm_annual_terms: bool = True
    dm_reference_frequency_mhz: float = 1400.0
    heterogeneous_timing_complexity: bool = True
    proper_motion_min_span_years: float = 3.0
    parallax_min_span_years: float = 1.5
    spin_second_derivative_min_span_years: float = 6.0
    binary_min_span_years: float = 0.75
    binary_period_drift_min_span_years: float = 2.0
    binary_sideband_min_span_years: float = 1.5
    binary_period_min_days: float = 20.0
    binary_period_max_days: float = 400.0
    parallax_geometry_floor: float = 0.15
    dm_annual_min_band_count: int = 2
    joint_array_fit_enabled: bool = True
    fit_global_clock_annual_terms: bool = True
    fit_global_ephemeris_annual_terms: bool = True
    fit_weight_frequency_power: float = 1.0
    fit_weight_cadence_power: float = 0.5
    fit_weight_band_power: float = 0.5
    fit_weight_white_noise_power: float = 1.0
    prior_strength: float = 0.0
    astrometric_correlation_strength: float = 0.35
    binary_correlation_strength: float = 0.25
    spin_correlation_strength: float = 0.12
    cross_family_correlation_strength: float = 0.10
    model_mismatch_enabled: bool = True
    mismatch_drop_position_probability: float = 0.10
    mismatch_drop_proper_motion_probability: float = 0.20
    mismatch_drop_parallax_probability: float = 0.15
    mismatch_drop_spin_second_derivative_probability: float = 0.10
    mismatch_drop_binary_probability: float = 0.15
    mismatch_drop_dm_annual_probability: float = 0.25
    mismatch_phase_bias_radians: float = 0.25
    mismatch_astrometric_phase_bias_radians: float = 0.18
    mismatch_astrometric_frequency_bias_fraction: float = 0.03
    mismatch_astrometric_mix_fraction: float = 0.10
    mismatch_dm_frequency_bias_fraction: float = 0.08
    mismatch_binary_period_bias_fraction: float = 0.12
    mismatch_binary_drift_bias_fraction: float = 0.15
    mismatch_binary_shapiro_bias_fraction: float = 0.20
    mismatch_binary_sideband_bias_fraction: float = 0.10
    mismatch_basis_contamination_fraction: float = 0.08
    mismatch_prior_relaxation_factor: float = 12.0


@dataclass(frozen=True)
class WhiteNoiseConfig:
    sigma_toa: float = 3.0e-7
    efac: float = 1.0
    equad: float = 8.0e-8


@dataclass(frozen=True)
class RedNoiseConfig:
    A_red: float = 3.0e-14
    gamma_red: float = 4.0
    n_red_modes: int = 20


@dataclass(frozen=True)
class DMNoiseConfig:
    enabled: bool = True
    A_dm: float = 1.0e-14
    gamma_dm: float = 2.5
    n_dm_modes: int = 20
    A_dm_slow: float = 7.0e-15
    gamma_dm_slow: float = 3.4
    n_dm_modes_slow: int = 8
    A_dm_fast: float = 5.0e-15
    gamma_dm_fast: float = 1.6
    n_dm_modes_fast: int = 12
    reference_frequency_mhz: float = 1400.0
    A_dm_log10_scatter: float = 0.25
    gamma_dm_scatter: float = 0.30
    solar_wind_enabled: bool = True
    solar_wind_amplitude_seconds: float = 1.5e-7
    solar_wind_phase_scatter_days: float = 20.0
    solar_wind_harmonic_ratio: float = 0.35
    dm_event_rate_per_year: float = 0.25
    dm_event_amplitude_seconds: float = 3.0e-7
    dm_event_duration_days: float = 50.0
    dm_jump_rate_per_year: float = 0.12
    dm_jump_amplitude_seconds: float = 2.0e-7


@dataclass(frozen=True)
class CommonModeSystematicsConfig:
    clock_enabled: bool = False
    clock_A_red: float = 1.0e-14
    clock_gamma_red: float = 13.0 / 3.0
    clock_n_modes: int = 20
    ephemeris_enabled: bool = False
    ephemeris_A_red: float = 1.0e-14
    ephemeris_gamma_red: float = 13.0 / 3.0
    ephemeris_n_modes: int = 20
    ephemeris_velocity_A_red: float = 6.0e-15
    ephemeris_velocity_gamma_red: float = 13.0 / 3.0
    ephemeris_velocity_n_modes: int = 12
    ephemeris_acceleration_A_red: float = 3.0e-15
    ephemeris_acceleration_gamma_red: float = 13.0 / 3.0
    ephemeris_acceleration_n_modes: int = 8
    ephemeris_orbital_amplitude_seconds: float = 8.0e-8
    ephemeris_orbital_harmonic_ratio: float = 0.35
    ephemeris_jupiter_amplitude_seconds: float = 6.0e-8
    ephemeris_saturn_amplitude_seconds: float = 3.5e-8
    ephemeris_uranus_amplitude_seconds: float = 2.2e-8
    ephemeris_neptune_amplitude_seconds: float = 1.8e-8
    ephemeris_ssb_breathing_amplitude_seconds: float = 2.5e-8
    ephemeris_planet_phase_scatter_radians: float = 0.6
    ephemeris_planet_harmonic_ratio: float = 0.25
    ephemeris_planet_drift_fraction: float = 0.10
    ephemeris_earth_orbit_sideband_ratio: float = 0.18
    backend_enabled: bool = False
    backend_A_red: float = 7.0e-15
    backend_gamma_red: float = 3.5
    backend_n_modes: int = 16
    backend_step_amplitude_seconds: float = 1.2e-7
    backend_drift_amplitude_seconds: float = 8.0e-8
    backend_segment_drift_amplitude_seconds: float = 6.0e-8
    backend_band_event_amplitude_seconds: float = 7.0e-8
    backend_switch_rate_per_year: float = 0.3
    backend_band_scaling_power: float = 1.2
    backend_crossband_coupling_fraction: float = 0.2
    backend_history_regularization_years: float = 0.8
    backend_era_overlap_fraction: float = 0.25
    band_common_chromatic_enabled: bool = False
    band_common_chromatic_amplitude_seconds: float = 6.0e-8
    band_common_chromatic_spectral_index: float = 2.0
    band_common_chromatic_drift_amplitude_seconds: float = 2.5e-8
    visibility_sky_power: float = 1.0
    visibility_cadence_power: float = 0.5
    visibility_band_power: float = 1.0
    visibility_span_power: float = 0.6
    visibility_band_occupancy_power: float = 0.8
    visibility_sampling_irregularity_power: float = 0.7
    visibility_history_power: float = 0.8
    visibility_floor: float = 0.25


@dataclass(frozen=True)
class PulsarConfig:
    name: str
    lon_deg: float
    lat_deg: float
    distance_kpc: float | None = None


@dataclass(frozen=True)
class PrototypeConfig:
    seed: int = 12345
    cosmology: CosmologyConfig = field(default_factory=CosmologyConfig)
    frequency: FrequencyConfig = field(default_factory=FrequencyConfig)
    redshift: RedshiftConfig = field(default_factory=RedshiftConfig)
    mass: MassConfig = field(default_factory=MassConfig)
    sky: SkyConfig = field(default_factory=SkyConfig)
    lss: LSSConfig = field(default_factory=LSSConfig)
    population: PopulationConfig = field(default_factory=PopulationConfig)
    split: SplitConfig = field(default_factory=SplitConfig)
    background: BackgroundConfig = field(default_factory=BackgroundConfig)
    pulsar_distance: PulsarDistanceConfig = field(default_factory=PulsarDistanceConfig)
    observation: ObservationConfig = field(default_factory=ObservationConfig)
    array_heterogeneity: ArrayHeterogeneityConfig = field(default_factory=ArrayHeterogeneityConfig)
    residual_basis: ResidualBasisConfig = field(default_factory=ResidualBasisConfig)
    timing_model: TimingModelConfig = field(default_factory=TimingModelConfig)
    white_noise: WhiteNoiseConfig = field(default_factory=WhiteNoiseConfig)
    red_noise: RedNoiseConfig = field(default_factory=RedNoiseConfig)
    dm_noise: DMNoiseConfig = field(default_factory=DMNoiseConfig)
    common_mode_systematics: CommonModeSystematicsConfig = field(default_factory=CommonModeSystematicsConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    pulsars: list[PulsarConfig] = field(
        default_factory=lambda: [
            PulsarConfig(name="J0030+0451", lon_deg=15.0, lat_deg=4.5),
            PulsarConfig(name="J0437-4715", lon_deg=69.3, lat_deg=-47.3),
            PulsarConfig(name="J1713+0747", lon_deg=258.0, lat_deg=7.8),
            PulsarConfig(name="J1909-3744", lon_deg=287.4, lat_deg=-37.7),
        ]
    )


_DEFAULT_CONFIG = PrototypeConfig()


def _load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ConfigError("Top-level YAML content must be a mapping of sections.")
    return data


def _expect_mapping(section: str, value: Any) -> Mapping[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ConfigError(f"Section '{section}' must be a mapping, got {type(value).__name__}.")
    return value


def _coerce_float(value: Any, label: str) -> float:
    if isinstance(value, bool):
        raise ConfigError(f"'{label}' must be a real number, not a boolean.")
    if isinstance(value, (int, float)):
        result = float(value)
    elif isinstance(value, str):
        try:
            result = float(value.strip())
        except ValueError as exc:
            raise ConfigError(f"'{label}' must be parseable as float, got {value!r}.") from exc
    else:
        raise ConfigError(f"'{label}' must be a real number, got {type(value).__name__}.")
    if not result == result:
        raise ConfigError(f"'{label}' cannot be NaN.")
    return result


def _coerce_optional_float(value: Any, label: str) -> float | None:
    if value is None:
        return None
    return _coerce_float(value, label)


def _coerce_int(value: Any, label: str) -> int:
    if isinstance(value, bool):
        raise ConfigError(f"'{label}' must be an integer, not a boolean.")
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not value.is_integer():
            raise ConfigError(f"'{label}' must be an integer, got non-integer float {value}.")
        return int(value)
    if isinstance(value, str):
        text = value.strip()
        try:
            if any(marker in text.lower() for marker in (".", "e")):
                parsed = float(text)
                if not parsed.is_integer():
                    raise ConfigError(f"'{label}' must be an integer, got {value!r}.")
                return int(parsed)
            return int(text)
        except ValueError as exc:
            raise ConfigError(f"'{label}' must be parseable as integer, got {value!r}.") from exc
    raise ConfigError(f"'{label}' must be an integer, got {type(value).__name__}.")


def _coerce_bool(value: Any, label: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "yes", "1", "on"}:
            return True
        if normalized in {"false", "no", "0", "off"}:
            return False
    raise ConfigError(f"'{label}' must be a boolean value.")


def _coerce_str(value: Any, label: str) -> str:
    if not isinstance(value, str):
        raise ConfigError(f"'{label}' must be a string.")
    text = value.strip()
    if not text:
        raise ConfigError(f"'{label}' cannot be empty.")
    return text


def _coerce_float_sequence(value: Any, label: str) -> tuple[float, ...]:
    if isinstance(value, (int, float, str)):
        return (_coerce_float(value, label),)
    if not isinstance(value, list) or not value:
        raise ConfigError(f"'{label}' must be a non-empty list of real numbers.")
    result: list[float] = []
    for index, item in enumerate(value):
        result.append(_coerce_float(item, f"{label}[{index}]"))
    return tuple(result)


def _validate_interval(name: str, lower: float, upper: float, minimum: float | None = None) -> None:
    if minimum is not None and lower < minimum:
        raise ConfigError(f"'{name}.min' must be >= {minimum}, got {lower}.")
    if upper <= lower:
        raise ConfigError(f"'{name}.max' must be greater than '{name}.min', got {upper} <= {lower}.")


def _validate_positive(name: str, value: float, *, allow_zero: bool = False) -> None:
    if allow_zero:
        if value < 0.0:
            raise ConfigError(f"'{name}' must be >= 0, got {value}.")
        return
    if value <= 0.0:
        raise ConfigError(f"'{name}' must be > 0, got {value}.")


def _build_cosmology(raw: Mapping[str, Any]) -> CosmologyConfig:
    section = _expect_mapping("cosmology", raw)
    backend = _coerce_str(section.get("backend", _DEFAULT_CONFIG.cosmology.backend), "cosmology.backend")
    h = _coerce_float(section.get("h", _DEFAULT_CONFIG.cosmology.h), "cosmology.h")
    omega_m = _coerce_float(section.get("omega_m", _DEFAULT_CONFIG.cosmology.omega_m), "cosmology.omega_m")
    omega_b = _coerce_float(section.get("omega_b", _DEFAULT_CONFIG.cosmology.omega_b), "cosmology.omega_b")
    sigma8 = _coerce_float(section.get("sigma8", _DEFAULT_CONFIG.cosmology.sigma8), "cosmology.sigma8")
    n_s = _coerce_float(section.get("n_s", _DEFAULT_CONFIG.cosmology.n_s), "cosmology.n_s")
    _validate_positive("cosmology.h", h)
    _validate_positive("cosmology.sigma8", sigma8)
    _validate_positive("cosmology.n_s", n_s)
    if not 0.0 < omega_m < 1.0:
        raise ConfigError(f"'cosmology.omega_m' must lie in (0, 1), got {omega_m}.")
    if not 0.0 <= omega_b < omega_m:
        raise ConfigError(f"'cosmology.omega_b' must lie in [0, omega_m), got {omega_b}.")
    return CosmologyConfig(
        backend=backend,
        h=h,
        omega_m=omega_m,
        omega_b=omega_b,
        sigma8=sigma8,
        n_s=n_s,
    )


def _build_frequency(raw: Mapping[str, Any]) -> FrequencyConfig:
    section = _expect_mapping("frequency", raw)
    min_hz = _coerce_float(section.get("min_hz", _DEFAULT_CONFIG.frequency.min_hz), "frequency.min_hz")
    max_hz = _coerce_float(section.get("max_hz", _DEFAULT_CONFIG.frequency.max_hz), "frequency.max_hz")
    n_bins = _coerce_int(section.get("n_bins", _DEFAULT_CONFIG.frequency.n_bins), "frequency.n_bins")
    _validate_positive("frequency.min_hz", min_hz)
    _validate_interval("frequency", min_hz, max_hz, minimum=0.0)
    if n_bins < 2:
        raise ConfigError("'frequency.n_bins' must be >= 2.")
    return FrequencyConfig(min_hz=min_hz, max_hz=max_hz, n_bins=n_bins)


def _build_redshift(raw: Mapping[str, Any]) -> RedshiftConfig:
    section = _expect_mapping("redshift", raw)
    min_z = _coerce_float(section.get("min_z", _DEFAULT_CONFIG.redshift.min_z), "redshift.min_z")
    max_z = _coerce_float(section.get("max_z", _DEFAULT_CONFIG.redshift.max_z), "redshift.max_z")
    n_bins = _coerce_int(section.get("n_bins", _DEFAULT_CONFIG.redshift.n_bins), "redshift.n_bins")
    if min_z < 0.0:
        raise ConfigError(f"'redshift.min_z' must be >= 0, got {min_z}.")
    _validate_interval("redshift", min_z, max_z, minimum=0.0)
    if n_bins < 1:
        raise ConfigError("'redshift.n_bins' must be >= 1.")
    return RedshiftConfig(min_z=min_z, max_z=max_z, n_bins=n_bins)


def _build_mass(raw: Mapping[str, Any]) -> MassConfig:
    section = _expect_mapping("mass", raw)
    min_msun = _coerce_float(section.get("min_msun", _DEFAULT_CONFIG.mass.min_msun), "mass.min_msun")
    max_msun = _coerce_float(section.get("max_msun", _DEFAULT_CONFIG.mass.max_msun), "mass.max_msun")
    n_bins = _coerce_int(section.get("n_bins", _DEFAULT_CONFIG.mass.n_bins), "mass.n_bins")
    _validate_positive("mass.min_msun", min_msun)
    _validate_interval("mass", min_msun, max_msun, minimum=0.0)
    if n_bins < 1:
        raise ConfigError("'mass.n_bins' must be >= 1.")
    return MassConfig(min_msun=min_msun, max_msun=max_msun, n_bins=n_bins)


def _build_sky(raw: Mapping[str, Any]) -> SkyConfig:
    section = _expect_mapping("sky", raw)
    nside = _coerce_int(section.get("nside", _DEFAULT_CONFIG.sky.nside), "sky.nside")
    use_healpy = _coerce_bool(
        section.get("use_healpy_if_available", _DEFAULT_CONFIG.sky.use_healpy_if_available),
        "sky.use_healpy_if_available",
    )
    require_healpy = _coerce_bool(
        section.get("require_healpy", _DEFAULT_CONFIG.sky.require_healpy),
        "sky.require_healpy",
    )
    if nside < 1:
        raise ConfigError("'sky.nside' must be >= 1.")
    if require_healpy and not use_healpy:
        raise ConfigError("'sky.require_healpy' requires 'sky.use_healpy_if_available: true'.")
    return SkyConfig(nside=nside, use_healpy_if_available=use_healpy, require_healpy=require_healpy)


def _build_lss(raw: Mapping[str, Any], redshift: RedshiftConfig, sky: SkyConfig) -> LSSConfig:
    section = _expect_mapping("lss", raw)
    amplitude = _coerce_float(section.get("amplitude", _DEFAULT_CONFIG.lss.amplitude), "lss.amplitude")
    ell_max = _coerce_int(section.get("ell_max", _DEFAULT_CONFIG.lss.ell_max), "lss.ell_max")
    power_spectrum_backend = _coerce_str(
        section.get("power_spectrum_backend", _DEFAULT_CONFIG.lss.power_spectrum_backend),
        "lss.power_spectrum_backend",
    )
    shell_correlation_width = _coerce_float(
        section.get("shell_correlation_width", _DEFAULT_CONFIG.lss.shell_correlation_width),
        "lss.shell_correlation_width",
    )
    min_k_mpc = _coerce_float(section.get("min_k_mpc", _DEFAULT_CONFIG.lss.min_k_mpc), "lss.min_k_mpc")
    max_k_mpc = _coerce_float(section.get("max_k_mpc", _DEFAULT_CONFIG.lss.max_k_mpc), "lss.max_k_mpc")
    shot_noise_fraction = _coerce_float(
        section.get("shot_noise_fraction", _DEFAULT_CONFIG.lss.shot_noise_fraction),
        "lss.shot_noise_fraction",
    )
    _validate_positive("lss.amplitude", amplitude, allow_zero=True)
    _validate_positive("lss.shell_correlation_width", shell_correlation_width)
    _validate_positive("lss.min_k_mpc", min_k_mpc)
    _validate_positive("lss.max_k_mpc", max_k_mpc)
    _validate_positive("lss.shot_noise_fraction", shot_noise_fraction, allow_zero=True)
    if max_k_mpc <= min_k_mpc:
        raise ConfigError(f"'lss.max_k_mpc' must exceed 'lss.min_k_mpc', got {max_k_mpc} <= {min_k_mpc}.")
    if ell_max < 1:
        raise ConfigError("'lss.ell_max' must be >= 1.")
    resolution_cap = max(_DEFAULT_CONFIG.lss.ell_max, 8 * sky.nside)
    if ell_max > resolution_cap:
        raise ConfigError(
            f"'lss.ell_max'={ell_max} is too high for sky.nside={sky.nside}; use <= {resolution_cap}."
        )
    if redshift.n_bins == 1 and shell_correlation_width < 0.25:
        raise ConfigError("'lss.shell_correlation_width' is too small for a single redshift shell.")
    return LSSConfig(
        amplitude=amplitude,
        ell_max=ell_max,
        power_spectrum_backend=power_spectrum_backend,
        shell_correlation_width=shell_correlation_width,
        min_k_mpc=min_k_mpc,
        max_k_mpc=max_k_mpc,
        shot_noise_fraction=shot_noise_fraction,
    )


def _build_population(raw: Mapping[str, Any], mass: MassConfig) -> PopulationConfig:
    section = _expect_mapping("population", raw)
    phi_star = _coerce_float(section.get("phi_star", _DEFAULT_CONFIG.population.phi_star), "population.phi_star")
    epsilon0 = _coerce_float(section.get("epsilon0", _DEFAULT_CONFIG.population.epsilon0), "population.epsilon0")
    m_bh_max = _coerce_float(section.get("M_BH_max", _DEFAULT_CONFIG.population.M_BH_max), "population.M_BH_max")
    beta = _coerce_float(section.get("beta", _DEFAULT_CONFIG.population.beta), "population.beta")
    gamma = _coerce_float(section.get("gamma", _DEFAULT_CONFIG.population.gamma), "population.gamma")
    b_bh = _coerce_float(section.get("b_BH", _DEFAULT_CONFIG.population.b_BH), "population.b_BH")
    chirp_mass_fraction = _coerce_float(
        section.get("chirp_mass_fraction", _DEFAULT_CONFIG.population.chirp_mass_fraction),
        "population.chirp_mass_fraction",
    )
    merger_rate_turnover_z = _coerce_float(
        section.get("merger_rate_turnover_z", _DEFAULT_CONFIG.population.merger_rate_turnover_z),
        "population.merger_rate_turnover_z",
    )
    _validate_positive("population.phi_star", phi_star)
    _validate_positive("population.epsilon0", epsilon0, allow_zero=True)
    _validate_positive("population.M_BH_max", m_bh_max)
    _validate_positive("population.beta", beta)
    _validate_positive("population.b_BH", b_bh, allow_zero=True)
    _validate_positive("population.chirp_mass_fraction", chirp_mass_fraction)
    _validate_positive("population.merger_rate_turnover_z", merger_rate_turnover_z)
    if chirp_mass_fraction > 1.0:
        raise ConfigError("'population.chirp_mass_fraction' must be <= 1.")
    if gamma < -5.0 or gamma > 8.0:
        raise ConfigError(f"'population.gamma' must stay within a readable physical range [-5, 8], got {gamma}.")
    if m_bh_max < mass.min_msun:
        raise ConfigError(
            f"'population.M_BH_max'={m_bh_max} must be >= mass.min_msun={mass.min_msun}."
        )
    return PopulationConfig(
        phi_star=phi_star,
        epsilon0=epsilon0,
        M_BH_max=m_bh_max,
        beta=beta,
        gamma=gamma,
        b_BH=b_bh,
        chirp_mass_fraction=chirp_mass_fraction,
        merger_rate_turnover_z=merger_rate_turnover_z,
    )


def _build_split(raw: Mapping[str, Any]) -> SplitConfig:
    section = _expect_mapping("split", raw)
    foreground_threshold = _coerce_float(
        section.get("foreground_threshold", _DEFAULT_CONFIG.split.foreground_threshold),
        "split.foreground_threshold",
    )
    effective_source_count_threshold = _coerce_float(
        section.get(
            "effective_source_count_threshold",
            _DEFAULT_CONFIG.split.effective_source_count_threshold,
        ),
        "split.effective_source_count_threshold",
    )
    background_power_retention_threshold = _coerce_float(
        section.get(
            "background_power_retention_threshold",
            _DEFAULT_CONFIG.split.background_power_retention_threshold,
        ),
        "split.background_power_retention_threshold",
    )
    _validate_positive("split.foreground_threshold", foreground_threshold, allow_zero=True)
    _validate_positive(
        "split.effective_source_count_threshold",
        effective_source_count_threshold,
        allow_zero=True,
    )
    _validate_positive(
        "split.background_power_retention_threshold",
        background_power_retention_threshold,
        allow_zero=True,
    )
    if background_power_retention_threshold > 1.0:
        raise ConfigError("'split.background_power_retention_threshold' must lie in [0, 1].")
    return SplitConfig(
        foreground_threshold=foreground_threshold,
        effective_source_count_threshold=effective_source_count_threshold,
        background_power_retention_threshold=background_power_retention_threshold,
    )


def _build_background(raw: Mapping[str, Any]) -> BackgroundConfig:
    section = _expect_mapping("background", raw)
    gaussian_fraction = _coerce_float(
        section.get("gaussian_fraction", _DEFAULT_CONFIG.background.gaussian_fraction),
        "background.gaussian_fraction",
    )
    if not 0.0 <= gaussian_fraction <= 1.0:
        raise ConfigError("'background.gaussian_fraction' must lie in [0, 1].")
    return BackgroundConfig(gaussian_fraction=gaussian_fraction)


def _build_pulsar_distance(raw: Mapping[str, Any]) -> PulsarDistanceConfig:
    section = _expect_mapping("pulsar_distance", raw)
    distribution = _coerce_str(
        section.get("distribution", _DEFAULT_CONFIG.pulsar_distance.distribution),
        "pulsar_distance.distribution",
    ).lower()
    min_kpc = _coerce_float(section.get("min_kpc", _DEFAULT_CONFIG.pulsar_distance.min_kpc), "pulsar_distance.min_kpc")
    max_kpc = _coerce_float(section.get("max_kpc", _DEFAULT_CONFIG.pulsar_distance.max_kpc), "pulsar_distance.max_kpc")
    if distribution != "uniform":
        raise ConfigError("'pulsar_distance.distribution' must currently be 'uniform'.")
    _validate_positive("pulsar_distance.min_kpc", min_kpc)
    _validate_positive("pulsar_distance.max_kpc", max_kpc)
    if max_kpc <= min_kpc:
        raise ConfigError("'pulsar_distance.max_kpc' must exceed 'pulsar_distance.min_kpc'.")
    return PulsarDistanceConfig(distribution=distribution, min_kpc=min_kpc, max_kpc=max_kpc)


def _build_observation(raw: Mapping[str, Any]) -> ObservationConfig:
    section = _expect_mapping("observation", raw)
    start_mjd = _coerce_float(section.get("start_mjd", _DEFAULT_CONFIG.observation.start_mjd), "observation.start_mjd")
    end_mjd = _coerce_float(section.get("end_mjd", _DEFAULT_CONFIG.observation.end_mjd), "observation.end_mjd")
    mean_cadence_days = _coerce_float(
        section.get("mean_cadence_days", _DEFAULT_CONFIG.observation.mean_cadence_days),
        "observation.mean_cadence_days",
    )
    cadence_jitter_fraction = _coerce_float(
        section.get("cadence_jitter_fraction", _DEFAULT_CONFIG.observation.cadence_jitter_fraction),
        "observation.cadence_jitter_fraction",
    )
    seasonal_gap_start_day = _coerce_float(
        section.get("seasonal_gap_start_day", _DEFAULT_CONFIG.observation.seasonal_gap_start_day),
        "observation.seasonal_gap_start_day",
    )
    seasonal_gap_duration_days = _coerce_float(
        section.get("seasonal_gap_duration_days", _DEFAULT_CONFIG.observation.seasonal_gap_duration_days),
        "observation.seasonal_gap_duration_days",
    )
    min_observations = _coerce_int(
        section.get("min_observations", _DEFAULT_CONFIG.observation.min_observations),
        "observation.min_observations",
    )
    radio_band_centers_mhz = _coerce_float_sequence(
        section.get("radio_band_centers_mhz", list(_DEFAULT_CONFIG.observation.radio_band_centers_mhz)),
        "observation.radio_band_centers_mhz",
    )
    radio_band_width_fraction = _coerce_float(
        section.get(
            "radio_band_width_fraction",
            _DEFAULT_CONFIG.observation.radio_band_width_fraction,
        ),
        "observation.radio_band_width_fraction",
    )
    multi_band_epoch_fraction = _coerce_float(
        section.get(
            "multi_band_epoch_fraction",
            _DEFAULT_CONFIG.observation.multi_band_epoch_fraction,
        ),
        "observation.multi_band_epoch_fraction",
    )
    max_bands_per_epoch = _coerce_int(
        section.get("max_bands_per_epoch", _DEFAULT_CONFIG.observation.max_bands_per_epoch),
        "observation.max_bands_per_epoch",
    )
    interband_offset_days = _coerce_float(
        section.get("interband_offset_days", _DEFAULT_CONFIG.observation.interband_offset_days),
        "observation.interband_offset_days",
    )
    epoch_keep_probability = _coerce_float(
        section.get("epoch_keep_probability", _DEFAULT_CONFIG.observation.epoch_keep_probability),
        "observation.epoch_keep_probability",
    )
    band_keep_probability = _coerce_float(
        section.get("band_keep_probability", _DEFAULT_CONFIG.observation.band_keep_probability),
        "observation.band_keep_probability",
    )
    pulsar_quality_state_strength = _coerce_float(
        section.get(
            "pulsar_quality_state_strength",
            _DEFAULT_CONFIG.observation.pulsar_quality_state_strength,
        ),
        "observation.pulsar_quality_state_strength",
    )
    epoch_block_outage_rate = _coerce_float(
        section.get(
            "epoch_block_outage_rate",
            _DEFAULT_CONFIG.observation.epoch_block_outage_rate,
        ),
        "observation.epoch_block_outage_rate",
    )
    epoch_block_length_scale = _coerce_float(
        section.get(
            "epoch_block_length_scale",
            _DEFAULT_CONFIG.observation.epoch_block_length_scale,
        ),
        "observation.epoch_block_length_scale",
    )
    band_coupling_strength = _coerce_float(
        section.get(
            "band_coupling_strength",
            _DEFAULT_CONFIG.observation.band_coupling_strength,
        ),
        "observation.band_coupling_strength",
    )
    history_persistence_strength = _coerce_float(
        section.get(
            "history_persistence_strength",
            _DEFAULT_CONFIG.observation.history_persistence_strength,
        ),
        "observation.history_persistence_strength",
    )
    real_history_library_path = str(
        section.get("real_history_library_path", _DEFAULT_CONFIG.observation.real_history_library_path) or ""
    ).strip()
    if end_mjd <= start_mjd:
        raise ConfigError("'observation.end_mjd' must exceed 'observation.start_mjd'.")
    _validate_positive("observation.mean_cadence_days", mean_cadence_days)
    _validate_positive("observation.cadence_jitter_fraction", cadence_jitter_fraction, allow_zero=True)
    _validate_positive("observation.seasonal_gap_duration_days", seasonal_gap_duration_days, allow_zero=True)
    if cadence_jitter_fraction > 1.5:
        raise ConfigError("'observation.cadence_jitter_fraction' must stay <= 1.5 for stable cadence generation.")
    if not 0.0 <= seasonal_gap_start_day < 365.25:
        raise ConfigError("'observation.seasonal_gap_start_day' must lie in [0, 365.25).")
    if seasonal_gap_duration_days >= 365.25:
        raise ConfigError("'observation.seasonal_gap_duration_days' must be < 365.25 days.")
    if min_observations < 4:
        raise ConfigError("'observation.min_observations' must be >= 4.")
    for index, frequency_mhz in enumerate(radio_band_centers_mhz):
        _validate_positive(f"observation.radio_band_centers_mhz[{index}]", frequency_mhz)
    if not 0.0 <= radio_band_width_fraction < 1.0:
        raise ConfigError("'observation.radio_band_width_fraction' must lie in [0, 1).")
    if not 0.0 <= multi_band_epoch_fraction <= 1.0:
        raise ConfigError("'observation.multi_band_epoch_fraction' must lie in [0, 1].")
    if max_bands_per_epoch < 1:
        raise ConfigError("'observation.max_bands_per_epoch' must be >= 1.")
    _validate_positive("observation.interband_offset_days", interband_offset_days, allow_zero=True)
    if not 0.0 < epoch_keep_probability <= 1.0:
        raise ConfigError("'observation.epoch_keep_probability' must lie in (0, 1].")
    if not 0.0 < band_keep_probability <= 1.0:
        raise ConfigError("'observation.band_keep_probability' must lie in (0, 1].")
    if not 0.0 <= pulsar_quality_state_strength <= 1.0:
        raise ConfigError("'observation.pulsar_quality_state_strength' must lie in [0, 1].")
    if not 0.0 <= epoch_block_outage_rate <= 1.0:
        raise ConfigError("'observation.epoch_block_outage_rate' must lie in [0, 1].")
    _validate_positive("observation.epoch_block_length_scale", epoch_block_length_scale, allow_zero=True)
    if not 0.0 <= band_coupling_strength <= 1.0:
        raise ConfigError("'observation.band_coupling_strength' must lie in [0, 1].")
    if not 0.0 <= history_persistence_strength <= 1.0:
        raise ConfigError("'observation.history_persistence_strength' must lie in [0, 1].")
    return ObservationConfig(
        start_mjd=start_mjd,
        end_mjd=end_mjd,
        mean_cadence_days=mean_cadence_days,
        cadence_jitter_fraction=cadence_jitter_fraction,
        seasonal_gap_start_day=seasonal_gap_start_day,
        seasonal_gap_duration_days=seasonal_gap_duration_days,
        min_observations=min_observations,
        radio_band_centers_mhz=radio_band_centers_mhz,
        radio_band_width_fraction=radio_band_width_fraction,
        multi_band_epoch_fraction=multi_band_epoch_fraction,
        max_bands_per_epoch=max_bands_per_epoch,
        interband_offset_days=interband_offset_days,
        epoch_keep_probability=epoch_keep_probability,
        band_keep_probability=band_keep_probability,
        pulsar_quality_state_strength=pulsar_quality_state_strength,
        epoch_block_outage_rate=epoch_block_outage_rate,
        epoch_block_length_scale=epoch_block_length_scale,
        band_coupling_strength=band_coupling_strength,
        history_persistence_strength=history_persistence_strength,
        real_history_library_path=real_history_library_path,
    )


def _build_array_heterogeneity(raw: Mapping[str, Any]) -> ArrayHeterogeneityConfig:
    section = _expect_mapping("array_heterogeneity", raw)
    enabled = _coerce_bool(
        section.get("enabled", _DEFAULT_CONFIG.array_heterogeneity.enabled),
        "array_heterogeneity.enabled",
    )
    cadence_fractional_scatter = _coerce_float(
        section.get(
            "cadence_fractional_scatter",
            _DEFAULT_CONFIG.array_heterogeneity.cadence_fractional_scatter,
        ),
        "array_heterogeneity.cadence_fractional_scatter",
    )
    cadence_jitter_scatter = _coerce_float(
        section.get(
            "cadence_jitter_scatter",
            _DEFAULT_CONFIG.array_heterogeneity.cadence_jitter_scatter,
        ),
        "array_heterogeneity.cadence_jitter_scatter",
    )
    seasonal_gap_start_scatter_days = _coerce_float(
        section.get(
            "seasonal_gap_start_scatter_days",
            _DEFAULT_CONFIG.array_heterogeneity.seasonal_gap_start_scatter_days,
        ),
        "array_heterogeneity.seasonal_gap_start_scatter_days",
    )
    seasonal_gap_duration_scatter_days = _coerce_float(
        section.get(
            "seasonal_gap_duration_scatter_days",
            _DEFAULT_CONFIG.array_heterogeneity.seasonal_gap_duration_scatter_days,
        ),
        "array_heterogeneity.seasonal_gap_duration_scatter_days",
    )
    sigma_toa_log10_scatter = _coerce_float(
        section.get(
            "sigma_toa_log10_scatter",
            _DEFAULT_CONFIG.array_heterogeneity.sigma_toa_log10_scatter,
        ),
        "array_heterogeneity.sigma_toa_log10_scatter",
    )
    equad_log10_scatter = _coerce_float(
        section.get(
            "equad_log10_scatter",
            _DEFAULT_CONFIG.array_heterogeneity.equad_log10_scatter,
        ),
        "array_heterogeneity.equad_log10_scatter",
    )
    a_red_log10_scatter = _coerce_float(
        section.get(
            "A_red_log10_scatter",
            _DEFAULT_CONFIG.array_heterogeneity.A_red_log10_scatter,
        ),
        "array_heterogeneity.A_red_log10_scatter",
    )
    gamma_red_scatter = _coerce_float(
        section.get(
            "gamma_red_scatter",
            _DEFAULT_CONFIG.array_heterogeneity.gamma_red_scatter,
        ),
        "array_heterogeneity.gamma_red_scatter",
    )
    _validate_positive("array_heterogeneity.cadence_fractional_scatter", cadence_fractional_scatter, allow_zero=True)
    _validate_positive("array_heterogeneity.cadence_jitter_scatter", cadence_jitter_scatter, allow_zero=True)
    _validate_positive(
        "array_heterogeneity.seasonal_gap_start_scatter_days",
        seasonal_gap_start_scatter_days,
        allow_zero=True,
    )
    _validate_positive(
        "array_heterogeneity.seasonal_gap_duration_scatter_days",
        seasonal_gap_duration_scatter_days,
        allow_zero=True,
    )
    _validate_positive("array_heterogeneity.sigma_toa_log10_scatter", sigma_toa_log10_scatter, allow_zero=True)
    _validate_positive("array_heterogeneity.equad_log10_scatter", equad_log10_scatter, allow_zero=True)
    _validate_positive("array_heterogeneity.A_red_log10_scatter", a_red_log10_scatter, allow_zero=True)
    _validate_positive("array_heterogeneity.gamma_red_scatter", gamma_red_scatter, allow_zero=True)
    return ArrayHeterogeneityConfig(
        enabled=enabled,
        cadence_fractional_scatter=cadence_fractional_scatter,
        cadence_jitter_scatter=cadence_jitter_scatter,
        seasonal_gap_start_scatter_days=seasonal_gap_start_scatter_days,
        seasonal_gap_duration_scatter_days=seasonal_gap_duration_scatter_days,
        sigma_toa_log10_scatter=sigma_toa_log10_scatter,
        equad_log10_scatter=equad_log10_scatter,
        A_red_log10_scatter=a_red_log10_scatter,
        gamma_red_scatter=gamma_red_scatter,
    )


def _build_residual_basis(raw: Mapping[str, Any]) -> ResidualBasisConfig:
    section = _expect_mapping("residual_basis", raw)
    n_frequencies = _coerce_int(
        section.get("n_frequencies", _DEFAULT_CONFIG.residual_basis.n_frequencies),
        "residual_basis.n_frequencies",
    )
    f_min_hz = _coerce_optional_float(section.get("f_min_hz", _DEFAULT_CONFIG.residual_basis.f_min_hz), "residual_basis.f_min_hz")
    f_max_hz = _coerce_optional_float(section.get("f_max_hz", _DEFAULT_CONFIG.residual_basis.f_max_hz), "residual_basis.f_max_hz")
    if n_frequencies < 1:
        raise ConfigError("'residual_basis.n_frequencies' must be >= 1.")
    if (f_min_hz is None) != (f_max_hz is None):
        raise ConfigError("'residual_basis.f_min_hz' and 'residual_basis.f_max_hz' must be provided together.")
    if f_min_hz is not None and f_max_hz is not None:
        _validate_positive("residual_basis.f_min_hz", f_min_hz)
        _validate_positive("residual_basis.f_max_hz", f_max_hz)
        if f_max_hz <= f_min_hz:
            raise ConfigError("'residual_basis.f_max_hz' must exceed 'residual_basis.f_min_hz'.")
    return ResidualBasisConfig(n_frequencies=n_frequencies, f_min_hz=f_min_hz, f_max_hz=f_max_hz)


def _build_timing_model(raw: Mapping[str, Any]) -> TimingModelConfig:
    section = _expect_mapping("timing_model", raw)
    polynomial_order = _coerce_int(
        section.get("polynomial_order", _DEFAULT_CONFIG.timing_model.polynomial_order),
        "timing_model.polynomial_order",
    )
    reference_time = _coerce_str(
        section.get("reference_time", _DEFAULT_CONFIG.timing_model.reference_time),
        "timing_model.reference_time",
    ).lower()
    projector_rcond = _coerce_float(
        section.get("projector_rcond", _DEFAULT_CONFIG.timing_model.projector_rcond),
        "timing_model.projector_rcond",
    )
    fit_annual_terms = _coerce_bool(
        section.get("fit_annual_terms", _DEFAULT_CONFIG.timing_model.fit_annual_terms),
        "timing_model.fit_annual_terms",
    )
    fit_position_error_terms = _coerce_bool(
        section.get("fit_position_error_terms", _DEFAULT_CONFIG.timing_model.fit_position_error_terms),
        "timing_model.fit_position_error_terms",
    )
    fit_proper_motion_terms = _coerce_bool(
        section.get("fit_proper_motion_terms", _DEFAULT_CONFIG.timing_model.fit_proper_motion_terms),
        "timing_model.fit_proper_motion_terms",
    )
    fit_parallax_terms = _coerce_bool(
        section.get("fit_parallax_terms", _DEFAULT_CONFIG.timing_model.fit_parallax_terms),
        "timing_model.fit_parallax_terms",
    )
    fit_spin_second_derivative_terms = _coerce_bool(
        section.get(
            "fit_spin_second_derivative_terms",
            _DEFAULT_CONFIG.timing_model.fit_spin_second_derivative_terms,
        ),
        "timing_model.fit_spin_second_derivative_terms",
    )
    fit_binary_orbital_terms = _coerce_bool(
        section.get("fit_binary_orbital_terms", _DEFAULT_CONFIG.timing_model.fit_binary_orbital_terms),
        "timing_model.fit_binary_orbital_terms",
    )
    fit_binary_eccentric_harmonic_terms = _coerce_bool(
        section.get(
            "fit_binary_eccentric_harmonic_terms",
            _DEFAULT_CONFIG.timing_model.fit_binary_eccentric_harmonic_terms,
        ),
        "timing_model.fit_binary_eccentric_harmonic_terms",
    )
    fit_binary_period_drift_terms = _coerce_bool(
        section.get(
            "fit_binary_period_drift_terms",
            _DEFAULT_CONFIG.timing_model.fit_binary_period_drift_terms,
        ),
        "timing_model.fit_binary_period_drift_terms",
    )
    fit_binary_shapiro_harmonic_terms = _coerce_bool(
        section.get(
            "fit_binary_shapiro_harmonic_terms",
            _DEFAULT_CONFIG.timing_model.fit_binary_shapiro_harmonic_terms,
        ),
        "timing_model.fit_binary_shapiro_harmonic_terms",
    )
    fit_binary_annual_sideband_terms = _coerce_bool(
        section.get(
            "fit_binary_annual_sideband_terms",
            _DEFAULT_CONFIG.timing_model.fit_binary_annual_sideband_terms,
        ),
        "timing_model.fit_binary_annual_sideband_terms",
    )
    fit_dm_polynomial = _coerce_bool(
        section.get("fit_dm_polynomial", _DEFAULT_CONFIG.timing_model.fit_dm_polynomial),
        "timing_model.fit_dm_polynomial",
    )
    dm_polynomial_order = _coerce_int(
        section.get("dm_polynomial_order", _DEFAULT_CONFIG.timing_model.dm_polynomial_order),
        "timing_model.dm_polynomial_order",
    )
    fit_dm_annual_terms = _coerce_bool(
        section.get("fit_dm_annual_terms", _DEFAULT_CONFIG.timing_model.fit_dm_annual_terms),
        "timing_model.fit_dm_annual_terms",
    )
    dm_reference_frequency_mhz = _coerce_float(
        section.get(
            "dm_reference_frequency_mhz",
            _DEFAULT_CONFIG.timing_model.dm_reference_frequency_mhz,
        ),
        "timing_model.dm_reference_frequency_mhz",
    )
    heterogeneous_timing_complexity = _coerce_bool(
        section.get(
            "heterogeneous_timing_complexity",
            _DEFAULT_CONFIG.timing_model.heterogeneous_timing_complexity,
        ),
        "timing_model.heterogeneous_timing_complexity",
    )
    proper_motion_min_span_years = _coerce_float(
        section.get(
            "proper_motion_min_span_years",
            _DEFAULT_CONFIG.timing_model.proper_motion_min_span_years,
        ),
        "timing_model.proper_motion_min_span_years",
    )
    parallax_min_span_years = _coerce_float(
        section.get(
            "parallax_min_span_years",
            _DEFAULT_CONFIG.timing_model.parallax_min_span_years,
        ),
        "timing_model.parallax_min_span_years",
    )
    spin_second_derivative_min_span_years = _coerce_float(
        section.get(
            "spin_second_derivative_min_span_years",
            _DEFAULT_CONFIG.timing_model.spin_second_derivative_min_span_years,
        ),
        "timing_model.spin_second_derivative_min_span_years",
    )
    binary_min_span_years = _coerce_float(
        section.get("binary_min_span_years", _DEFAULT_CONFIG.timing_model.binary_min_span_years),
        "timing_model.binary_min_span_years",
    )
    binary_period_drift_min_span_years = _coerce_float(
        section.get(
            "binary_period_drift_min_span_years",
            _DEFAULT_CONFIG.timing_model.binary_period_drift_min_span_years,
        ),
        "timing_model.binary_period_drift_min_span_years",
    )
    binary_sideband_min_span_years = _coerce_float(
        section.get(
            "binary_sideband_min_span_years",
            _DEFAULT_CONFIG.timing_model.binary_sideband_min_span_years,
        ),
        "timing_model.binary_sideband_min_span_years",
    )
    binary_period_min_days = _coerce_float(
        section.get("binary_period_min_days", _DEFAULT_CONFIG.timing_model.binary_period_min_days),
        "timing_model.binary_period_min_days",
    )
    binary_period_max_days = _coerce_float(
        section.get("binary_period_max_days", _DEFAULT_CONFIG.timing_model.binary_period_max_days),
        "timing_model.binary_period_max_days",
    )
    parallax_geometry_floor = _coerce_float(
        section.get(
            "parallax_geometry_floor",
            _DEFAULT_CONFIG.timing_model.parallax_geometry_floor,
        ),
        "timing_model.parallax_geometry_floor",
    )
    dm_annual_min_band_count = _coerce_int(
        section.get("dm_annual_min_band_count", _DEFAULT_CONFIG.timing_model.dm_annual_min_band_count),
        "timing_model.dm_annual_min_band_count",
    )
    joint_array_fit_enabled = _coerce_bool(
        section.get("joint_array_fit_enabled", _DEFAULT_CONFIG.timing_model.joint_array_fit_enabled),
        "timing_model.joint_array_fit_enabled",
    )
    fit_global_clock_annual_terms = _coerce_bool(
        section.get(
            "fit_global_clock_annual_terms",
            _DEFAULT_CONFIG.timing_model.fit_global_clock_annual_terms,
        ),
        "timing_model.fit_global_clock_annual_terms",
    )
    fit_global_ephemeris_annual_terms = _coerce_bool(
        section.get(
            "fit_global_ephemeris_annual_terms",
            _DEFAULT_CONFIG.timing_model.fit_global_ephemeris_annual_terms,
        ),
        "timing_model.fit_global_ephemeris_annual_terms",
    )
    fit_weight_frequency_power = _coerce_float(
        section.get("fit_weight_frequency_power", _DEFAULT_CONFIG.timing_model.fit_weight_frequency_power),
        "timing_model.fit_weight_frequency_power",
    )
    fit_weight_cadence_power = _coerce_float(
        section.get("fit_weight_cadence_power", _DEFAULT_CONFIG.timing_model.fit_weight_cadence_power),
        "timing_model.fit_weight_cadence_power",
    )
    fit_weight_band_power = _coerce_float(
        section.get("fit_weight_band_power", _DEFAULT_CONFIG.timing_model.fit_weight_band_power),
        "timing_model.fit_weight_band_power",
    )
    fit_weight_white_noise_power = _coerce_float(
        section.get("fit_weight_white_noise_power", _DEFAULT_CONFIG.timing_model.fit_weight_white_noise_power),
        "timing_model.fit_weight_white_noise_power",
    )
    prior_strength = _coerce_float(
        section.get("prior_strength", _DEFAULT_CONFIG.timing_model.prior_strength),
        "timing_model.prior_strength",
    )
    astrometric_correlation_strength = _coerce_float(
        section.get(
            "astrometric_correlation_strength",
            _DEFAULT_CONFIG.timing_model.astrometric_correlation_strength,
        ),
        "timing_model.astrometric_correlation_strength",
    )
    binary_correlation_strength = _coerce_float(
        section.get(
            "binary_correlation_strength",
            _DEFAULT_CONFIG.timing_model.binary_correlation_strength,
        ),
        "timing_model.binary_correlation_strength",
    )
    spin_correlation_strength = _coerce_float(
        section.get(
            "spin_correlation_strength",
            _DEFAULT_CONFIG.timing_model.spin_correlation_strength,
        ),
        "timing_model.spin_correlation_strength",
    )
    cross_family_correlation_strength = _coerce_float(
        section.get(
            "cross_family_correlation_strength",
            _DEFAULT_CONFIG.timing_model.cross_family_correlation_strength,
        ),
        "timing_model.cross_family_correlation_strength",
    )
    model_mismatch_enabled = _coerce_bool(
        section.get("model_mismatch_enabled", _DEFAULT_CONFIG.timing_model.model_mismatch_enabled),
        "timing_model.model_mismatch_enabled",
    )
    mismatch_drop_position_probability = _coerce_float(
        section.get(
            "mismatch_drop_position_probability",
            _DEFAULT_CONFIG.timing_model.mismatch_drop_position_probability,
        ),
        "timing_model.mismatch_drop_position_probability",
    )
    mismatch_drop_proper_motion_probability = _coerce_float(
        section.get(
            "mismatch_drop_proper_motion_probability",
            _DEFAULT_CONFIG.timing_model.mismatch_drop_proper_motion_probability,
        ),
        "timing_model.mismatch_drop_proper_motion_probability",
    )
    mismatch_drop_parallax_probability = _coerce_float(
        section.get(
            "mismatch_drop_parallax_probability",
            _DEFAULT_CONFIG.timing_model.mismatch_drop_parallax_probability,
        ),
        "timing_model.mismatch_drop_parallax_probability",
    )
    mismatch_drop_spin_second_derivative_probability = _coerce_float(
        section.get(
            "mismatch_drop_spin_second_derivative_probability",
            _DEFAULT_CONFIG.timing_model.mismatch_drop_spin_second_derivative_probability,
        ),
        "timing_model.mismatch_drop_spin_second_derivative_probability",
    )
    mismatch_drop_binary_probability = _coerce_float(
        section.get(
            "mismatch_drop_binary_probability",
            _DEFAULT_CONFIG.timing_model.mismatch_drop_binary_probability,
        ),
        "timing_model.mismatch_drop_binary_probability",
    )
    mismatch_drop_dm_annual_probability = _coerce_float(
        section.get(
            "mismatch_drop_dm_annual_probability",
            _DEFAULT_CONFIG.timing_model.mismatch_drop_dm_annual_probability,
        ),
        "timing_model.mismatch_drop_dm_annual_probability",
    )
    mismatch_phase_bias_radians = _coerce_float(
        section.get(
            "mismatch_phase_bias_radians",
            _DEFAULT_CONFIG.timing_model.mismatch_phase_bias_radians,
        ),
        "timing_model.mismatch_phase_bias_radians",
    )
    mismatch_astrometric_phase_bias_radians = _coerce_float(
        section.get(
            "mismatch_astrometric_phase_bias_radians",
            _DEFAULT_CONFIG.timing_model.mismatch_astrometric_phase_bias_radians,
        ),
        "timing_model.mismatch_astrometric_phase_bias_radians",
    )
    mismatch_astrometric_frequency_bias_fraction = _coerce_float(
        section.get(
            "mismatch_astrometric_frequency_bias_fraction",
            _DEFAULT_CONFIG.timing_model.mismatch_astrometric_frequency_bias_fraction,
        ),
        "timing_model.mismatch_astrometric_frequency_bias_fraction",
    )
    mismatch_astrometric_mix_fraction = _coerce_float(
        section.get(
            "mismatch_astrometric_mix_fraction",
            _DEFAULT_CONFIG.timing_model.mismatch_astrometric_mix_fraction,
        ),
        "timing_model.mismatch_astrometric_mix_fraction",
    )
    mismatch_dm_frequency_bias_fraction = _coerce_float(
        section.get(
            "mismatch_dm_frequency_bias_fraction",
            _DEFAULT_CONFIG.timing_model.mismatch_dm_frequency_bias_fraction,
        ),
        "timing_model.mismatch_dm_frequency_bias_fraction",
    )
    mismatch_binary_period_bias_fraction = _coerce_float(
        section.get(
            "mismatch_binary_period_bias_fraction",
            _DEFAULT_CONFIG.timing_model.mismatch_binary_period_bias_fraction,
        ),
        "timing_model.mismatch_binary_period_bias_fraction",
    )
    mismatch_binary_drift_bias_fraction = _coerce_float(
        section.get(
            "mismatch_binary_drift_bias_fraction",
            _DEFAULT_CONFIG.timing_model.mismatch_binary_drift_bias_fraction,
        ),
        "timing_model.mismatch_binary_drift_bias_fraction",
    )
    mismatch_binary_shapiro_bias_fraction = _coerce_float(
        section.get(
            "mismatch_binary_shapiro_bias_fraction",
            _DEFAULT_CONFIG.timing_model.mismatch_binary_shapiro_bias_fraction,
        ),
        "timing_model.mismatch_binary_shapiro_bias_fraction",
    )
    mismatch_binary_sideband_bias_fraction = _coerce_float(
        section.get(
            "mismatch_binary_sideband_bias_fraction",
            _DEFAULT_CONFIG.timing_model.mismatch_binary_sideband_bias_fraction,
        ),
        "timing_model.mismatch_binary_sideband_bias_fraction",
    )
    mismatch_basis_contamination_fraction = _coerce_float(
        section.get(
            "mismatch_basis_contamination_fraction",
            _DEFAULT_CONFIG.timing_model.mismatch_basis_contamination_fraction,
        ),
        "timing_model.mismatch_basis_contamination_fraction",
    )
    mismatch_prior_relaxation_factor = _coerce_float(
        section.get(
            "mismatch_prior_relaxation_factor",
            _DEFAULT_CONFIG.timing_model.mismatch_prior_relaxation_factor,
        ),
        "timing_model.mismatch_prior_relaxation_factor",
    )
    if polynomial_order != 2:
        raise ConfigError("'timing_model.polynomial_order' must equal 2 for the residual backbone v1 implementation.")
    if reference_time not in {"center", "start"}:
        raise ConfigError("'timing_model.reference_time' must be either 'center' or 'start'.")
    _validate_positive("timing_model.projector_rcond", projector_rcond)
    if dm_polynomial_order < 0 or dm_polynomial_order > 2:
        raise ConfigError("'timing_model.dm_polynomial_order' must lie in [0, 2].")
    _validate_positive("timing_model.dm_reference_frequency_mhz", dm_reference_frequency_mhz)
    _validate_positive("timing_model.proper_motion_min_span_years", proper_motion_min_span_years, allow_zero=True)
    _validate_positive("timing_model.parallax_min_span_years", parallax_min_span_years, allow_zero=True)
    _validate_positive(
        "timing_model.spin_second_derivative_min_span_years",
        spin_second_derivative_min_span_years,
        allow_zero=True,
    )
    _validate_positive("timing_model.binary_min_span_years", binary_min_span_years, allow_zero=True)
    _validate_positive(
        "timing_model.binary_period_drift_min_span_years",
        binary_period_drift_min_span_years,
        allow_zero=True,
    )
    _validate_positive("timing_model.binary_sideband_min_span_years", binary_sideband_min_span_years, allow_zero=True)
    _validate_positive("timing_model.binary_period_min_days", binary_period_min_days)
    _validate_positive("timing_model.binary_period_max_days", binary_period_max_days)
    if binary_period_max_days <= binary_period_min_days:
        raise ConfigError("'timing_model.binary_period_max_days' must exceed 'timing_model.binary_period_min_days'.")
    if not 0.0 <= parallax_geometry_floor <= 1.0:
        raise ConfigError("'timing_model.parallax_geometry_floor' must lie in [0, 1].")
    if dm_annual_min_band_count < 1:
        raise ConfigError("'timing_model.dm_annual_min_band_count' must be >= 1.")
    _validate_positive("timing_model.prior_strength", prior_strength, allow_zero=True)
    _validate_positive(
        "timing_model.astrometric_correlation_strength",
        astrometric_correlation_strength,
        allow_zero=True,
    )
    _validate_positive("timing_model.binary_correlation_strength", binary_correlation_strength, allow_zero=True)
    _validate_positive("timing_model.spin_correlation_strength", spin_correlation_strength, allow_zero=True)
    _validate_positive(
        "timing_model.cross_family_correlation_strength",
        cross_family_correlation_strength,
        allow_zero=True,
    )
    _validate_positive("timing_model.mismatch_prior_relaxation_factor", mismatch_prior_relaxation_factor)
    for label, value in (
        ("timing_model.mismatch_drop_position_probability", mismatch_drop_position_probability),
        ("timing_model.mismatch_drop_proper_motion_probability", mismatch_drop_proper_motion_probability),
        ("timing_model.mismatch_drop_parallax_probability", mismatch_drop_parallax_probability),
        (
            "timing_model.mismatch_drop_spin_second_derivative_probability",
            mismatch_drop_spin_second_derivative_probability,
        ),
        ("timing_model.mismatch_drop_binary_probability", mismatch_drop_binary_probability),
        ("timing_model.mismatch_drop_dm_annual_probability", mismatch_drop_dm_annual_probability),
    ):
        if not 0.0 <= value <= 1.0:
            raise ConfigError(f"'{label}' must lie in [0, 1].")
    if mismatch_dm_frequency_bias_fraction < 0.0:
        raise ConfigError("'timing_model.mismatch_dm_frequency_bias_fraction' must be >= 0.")
    if mismatch_binary_period_bias_fraction < 0.0:
        raise ConfigError("'timing_model.mismatch_binary_period_bias_fraction' must be >= 0.")
    if mismatch_binary_drift_bias_fraction < 0.0:
        raise ConfigError("'timing_model.mismatch_binary_drift_bias_fraction' must be >= 0.")
    if mismatch_binary_shapiro_bias_fraction < 0.0:
        raise ConfigError("'timing_model.mismatch_binary_shapiro_bias_fraction' must be >= 0.")
    if mismatch_binary_sideband_bias_fraction < 0.0:
        raise ConfigError("'timing_model.mismatch_binary_sideband_bias_fraction' must be >= 0.")
    if mismatch_basis_contamination_fraction < 0.0:
        raise ConfigError("'timing_model.mismatch_basis_contamination_fraction' must be >= 0.")
    if mismatch_phase_bias_radians < 0.0:
        raise ConfigError("'timing_model.mismatch_phase_bias_radians' must be >= 0.")
    if mismatch_astrometric_phase_bias_radians < 0.0:
        raise ConfigError("'timing_model.mismatch_astrometric_phase_bias_radians' must be >= 0.")
    if mismatch_astrometric_frequency_bias_fraction < 0.0:
        raise ConfigError("'timing_model.mismatch_astrometric_frequency_bias_fraction' must be >= 0.")
    if mismatch_astrometric_mix_fraction < 0.0:
        raise ConfigError("'timing_model.mismatch_astrometric_mix_fraction' must be >= 0.")
    return TimingModelConfig(
        polynomial_order=polynomial_order,
        reference_time=reference_time,
        projector_rcond=projector_rcond,
        fit_annual_terms=fit_annual_terms,
        fit_position_error_terms=fit_position_error_terms,
        fit_proper_motion_terms=fit_proper_motion_terms,
        fit_parallax_terms=fit_parallax_terms,
        fit_spin_second_derivative_terms=fit_spin_second_derivative_terms,
        fit_binary_orbital_terms=fit_binary_orbital_terms,
        fit_binary_eccentric_harmonic_terms=fit_binary_eccentric_harmonic_terms,
        fit_binary_period_drift_terms=fit_binary_period_drift_terms,
        fit_binary_shapiro_harmonic_terms=fit_binary_shapiro_harmonic_terms,
        fit_binary_annual_sideband_terms=fit_binary_annual_sideband_terms,
        fit_dm_polynomial=fit_dm_polynomial,
        dm_polynomial_order=dm_polynomial_order,
        fit_dm_annual_terms=fit_dm_annual_terms,
        dm_reference_frequency_mhz=dm_reference_frequency_mhz,
        heterogeneous_timing_complexity=heterogeneous_timing_complexity,
        proper_motion_min_span_years=proper_motion_min_span_years,
        parallax_min_span_years=parallax_min_span_years,
        spin_second_derivative_min_span_years=spin_second_derivative_min_span_years,
        binary_min_span_years=binary_min_span_years,
        binary_period_drift_min_span_years=binary_period_drift_min_span_years,
        binary_sideband_min_span_years=binary_sideband_min_span_years,
        binary_period_min_days=binary_period_min_days,
        binary_period_max_days=binary_period_max_days,
        parallax_geometry_floor=parallax_geometry_floor,
        dm_annual_min_band_count=dm_annual_min_band_count,
        joint_array_fit_enabled=joint_array_fit_enabled,
        fit_global_clock_annual_terms=fit_global_clock_annual_terms,
        fit_global_ephemeris_annual_terms=fit_global_ephemeris_annual_terms,
        fit_weight_frequency_power=fit_weight_frequency_power,
        fit_weight_cadence_power=fit_weight_cadence_power,
        fit_weight_band_power=fit_weight_band_power,
        fit_weight_white_noise_power=fit_weight_white_noise_power,
        prior_strength=prior_strength,
        astrometric_correlation_strength=astrometric_correlation_strength,
        binary_correlation_strength=binary_correlation_strength,
        spin_correlation_strength=spin_correlation_strength,
        cross_family_correlation_strength=cross_family_correlation_strength,
        model_mismatch_enabled=model_mismatch_enabled,
        mismatch_drop_position_probability=mismatch_drop_position_probability,
        mismatch_drop_proper_motion_probability=mismatch_drop_proper_motion_probability,
        mismatch_drop_parallax_probability=mismatch_drop_parallax_probability,
        mismatch_drop_spin_second_derivative_probability=mismatch_drop_spin_second_derivative_probability,
        mismatch_drop_binary_probability=mismatch_drop_binary_probability,
        mismatch_drop_dm_annual_probability=mismatch_drop_dm_annual_probability,
        mismatch_phase_bias_radians=mismatch_phase_bias_radians,
        mismatch_astrometric_phase_bias_radians=mismatch_astrometric_phase_bias_radians,
        mismatch_astrometric_frequency_bias_fraction=mismatch_astrometric_frequency_bias_fraction,
        mismatch_astrometric_mix_fraction=mismatch_astrometric_mix_fraction,
        mismatch_dm_frequency_bias_fraction=mismatch_dm_frequency_bias_fraction,
        mismatch_binary_period_bias_fraction=mismatch_binary_period_bias_fraction,
        mismatch_binary_drift_bias_fraction=mismatch_binary_drift_bias_fraction,
        mismatch_binary_shapiro_bias_fraction=mismatch_binary_shapiro_bias_fraction,
        mismatch_binary_sideband_bias_fraction=mismatch_binary_sideband_bias_fraction,
        mismatch_basis_contamination_fraction=mismatch_basis_contamination_fraction,
        mismatch_prior_relaxation_factor=mismatch_prior_relaxation_factor,
    )


def _build_white_noise(raw: Mapping[str, Any]) -> WhiteNoiseConfig:
    section = _expect_mapping("white_noise", raw)
    sigma_toa = _coerce_float(section.get("sigma_toa", _DEFAULT_CONFIG.white_noise.sigma_toa), "white_noise.sigma_toa")
    efac = _coerce_float(section.get("efac", _DEFAULT_CONFIG.white_noise.efac), "white_noise.efac")
    equad = _coerce_float(section.get("equad", _DEFAULT_CONFIG.white_noise.equad), "white_noise.equad")
    _validate_positive("white_noise.sigma_toa", sigma_toa)
    _validate_positive("white_noise.efac", efac)
    _validate_positive("white_noise.equad", equad, allow_zero=True)
    return WhiteNoiseConfig(sigma_toa=sigma_toa, efac=efac, equad=equad)


def _build_red_noise(raw: Mapping[str, Any]) -> RedNoiseConfig:
    section = _expect_mapping("red_noise", raw)
    a_red = _coerce_float(section.get("A_red", _DEFAULT_CONFIG.red_noise.A_red), "red_noise.A_red")
    gamma_red = _coerce_float(section.get("gamma_red", _DEFAULT_CONFIG.red_noise.gamma_red), "red_noise.gamma_red")
    n_red_modes = _coerce_int(section.get("n_red_modes", _DEFAULT_CONFIG.red_noise.n_red_modes), "red_noise.n_red_modes")
    _validate_positive("red_noise.A_red", a_red, allow_zero=True)
    _validate_positive("red_noise.gamma_red", gamma_red)
    if n_red_modes < 1:
        raise ConfigError("'red_noise.n_red_modes' must be >= 1.")
    return RedNoiseConfig(A_red=a_red, gamma_red=gamma_red, n_red_modes=n_red_modes)


def _build_common_mode_systematics(raw: Mapping[str, Any]) -> CommonModeSystematicsConfig:
    section = _expect_mapping("common_mode_systematics", raw)
    clock_enabled = _coerce_bool(
        section.get("clock_enabled", _DEFAULT_CONFIG.common_mode_systematics.clock_enabled),
        "common_mode_systematics.clock_enabled",
    )
    clock_a_red = _coerce_float(
        section.get("clock_A_red", _DEFAULT_CONFIG.common_mode_systematics.clock_A_red),
        "common_mode_systematics.clock_A_red",
    )
    clock_gamma_red = _coerce_float(
        section.get("clock_gamma_red", _DEFAULT_CONFIG.common_mode_systematics.clock_gamma_red),
        "common_mode_systematics.clock_gamma_red",
    )
    clock_n_modes = _coerce_int(
        section.get("clock_n_modes", _DEFAULT_CONFIG.common_mode_systematics.clock_n_modes),
        "common_mode_systematics.clock_n_modes",
    )
    ephemeris_enabled = _coerce_bool(
        section.get("ephemeris_enabled", _DEFAULT_CONFIG.common_mode_systematics.ephemeris_enabled),
        "common_mode_systematics.ephemeris_enabled",
    )
    ephemeris_a_red = _coerce_float(
        section.get("ephemeris_A_red", _DEFAULT_CONFIG.common_mode_systematics.ephemeris_A_red),
        "common_mode_systematics.ephemeris_A_red",
    )
    ephemeris_gamma_red = _coerce_float(
        section.get("ephemeris_gamma_red", _DEFAULT_CONFIG.common_mode_systematics.ephemeris_gamma_red),
        "common_mode_systematics.ephemeris_gamma_red",
    )
    ephemeris_n_modes = _coerce_int(
        section.get("ephemeris_n_modes", _DEFAULT_CONFIG.common_mode_systematics.ephemeris_n_modes),
        "common_mode_systematics.ephemeris_n_modes",
    )
    ephemeris_velocity_a_red = _coerce_float(
        section.get(
            "ephemeris_velocity_A_red",
            _DEFAULT_CONFIG.common_mode_systematics.ephemeris_velocity_A_red,
        ),
        "common_mode_systematics.ephemeris_velocity_A_red",
    )
    ephemeris_velocity_gamma_red = _coerce_float(
        section.get(
            "ephemeris_velocity_gamma_red",
            _DEFAULT_CONFIG.common_mode_systematics.ephemeris_velocity_gamma_red,
        ),
        "common_mode_systematics.ephemeris_velocity_gamma_red",
    )
    ephemeris_velocity_n_modes = _coerce_int(
        section.get(
            "ephemeris_velocity_n_modes",
            _DEFAULT_CONFIG.common_mode_systematics.ephemeris_velocity_n_modes,
        ),
        "common_mode_systematics.ephemeris_velocity_n_modes",
    )
    ephemeris_acceleration_a_red = _coerce_float(
        section.get(
            "ephemeris_acceleration_A_red",
            _DEFAULT_CONFIG.common_mode_systematics.ephemeris_acceleration_A_red,
        ),
        "common_mode_systematics.ephemeris_acceleration_A_red",
    )
    ephemeris_acceleration_gamma_red = _coerce_float(
        section.get(
            "ephemeris_acceleration_gamma_red",
            _DEFAULT_CONFIG.common_mode_systematics.ephemeris_acceleration_gamma_red,
        ),
        "common_mode_systematics.ephemeris_acceleration_gamma_red",
    )
    ephemeris_acceleration_n_modes = _coerce_int(
        section.get(
            "ephemeris_acceleration_n_modes",
            _DEFAULT_CONFIG.common_mode_systematics.ephemeris_acceleration_n_modes,
        ),
        "common_mode_systematics.ephemeris_acceleration_n_modes",
    )
    ephemeris_orbital_amplitude_seconds = _coerce_float(
        section.get(
            "ephemeris_orbital_amplitude_seconds",
            _DEFAULT_CONFIG.common_mode_systematics.ephemeris_orbital_amplitude_seconds,
        ),
        "common_mode_systematics.ephemeris_orbital_amplitude_seconds",
    )
    ephemeris_orbital_harmonic_ratio = _coerce_float(
        section.get(
            "ephemeris_orbital_harmonic_ratio",
            _DEFAULT_CONFIG.common_mode_systematics.ephemeris_orbital_harmonic_ratio,
        ),
        "common_mode_systematics.ephemeris_orbital_harmonic_ratio",
    )
    ephemeris_jupiter_amplitude_seconds = _coerce_float(
        section.get(
            "ephemeris_jupiter_amplitude_seconds",
            _DEFAULT_CONFIG.common_mode_systematics.ephemeris_jupiter_amplitude_seconds,
        ),
        "common_mode_systematics.ephemeris_jupiter_amplitude_seconds",
    )
    ephemeris_saturn_amplitude_seconds = _coerce_float(
        section.get(
            "ephemeris_saturn_amplitude_seconds",
            _DEFAULT_CONFIG.common_mode_systematics.ephemeris_saturn_amplitude_seconds,
        ),
        "common_mode_systematics.ephemeris_saturn_amplitude_seconds",
    )
    ephemeris_uranus_amplitude_seconds = _coerce_float(
        section.get(
            "ephemeris_uranus_amplitude_seconds",
            _DEFAULT_CONFIG.common_mode_systematics.ephemeris_uranus_amplitude_seconds,
        ),
        "common_mode_systematics.ephemeris_uranus_amplitude_seconds",
    )
    ephemeris_neptune_amplitude_seconds = _coerce_float(
        section.get(
            "ephemeris_neptune_amplitude_seconds",
            _DEFAULT_CONFIG.common_mode_systematics.ephemeris_neptune_amplitude_seconds,
        ),
        "common_mode_systematics.ephemeris_neptune_amplitude_seconds",
    )
    ephemeris_ssb_breathing_amplitude_seconds = _coerce_float(
        section.get(
            "ephemeris_ssb_breathing_amplitude_seconds",
            _DEFAULT_CONFIG.common_mode_systematics.ephemeris_ssb_breathing_amplitude_seconds,
        ),
        "common_mode_systematics.ephemeris_ssb_breathing_amplitude_seconds",
    )
    ephemeris_planet_phase_scatter_radians = _coerce_float(
        section.get(
            "ephemeris_planet_phase_scatter_radians",
            _DEFAULT_CONFIG.common_mode_systematics.ephemeris_planet_phase_scatter_radians,
        ),
        "common_mode_systematics.ephemeris_planet_phase_scatter_radians",
    )
    ephemeris_planet_harmonic_ratio = _coerce_float(
        section.get(
            "ephemeris_planet_harmonic_ratio",
            _DEFAULT_CONFIG.common_mode_systematics.ephemeris_planet_harmonic_ratio,
        ),
        "common_mode_systematics.ephemeris_planet_harmonic_ratio",
    )
    ephemeris_planet_drift_fraction = _coerce_float(
        section.get(
            "ephemeris_planet_drift_fraction",
            _DEFAULT_CONFIG.common_mode_systematics.ephemeris_planet_drift_fraction,
        ),
        "common_mode_systematics.ephemeris_planet_drift_fraction",
    )
    ephemeris_earth_orbit_sideband_ratio = _coerce_float(
        section.get(
            "ephemeris_earth_orbit_sideband_ratio",
            _DEFAULT_CONFIG.common_mode_systematics.ephemeris_earth_orbit_sideband_ratio,
        ),
        "common_mode_systematics.ephemeris_earth_orbit_sideband_ratio",
    )
    backend_enabled = _coerce_bool(
        section.get("backend_enabled", _DEFAULT_CONFIG.common_mode_systematics.backend_enabled),
        "common_mode_systematics.backend_enabled",
    )
    backend_a_red = _coerce_float(
        section.get("backend_A_red", _DEFAULT_CONFIG.common_mode_systematics.backend_A_red),
        "common_mode_systematics.backend_A_red",
    )
    backend_gamma_red = _coerce_float(
        section.get(
            "backend_gamma_red",
            _DEFAULT_CONFIG.common_mode_systematics.backend_gamma_red,
        ),
        "common_mode_systematics.backend_gamma_red",
    )
    backend_n_modes = _coerce_int(
        section.get("backend_n_modes", _DEFAULT_CONFIG.common_mode_systematics.backend_n_modes),
        "common_mode_systematics.backend_n_modes",
    )
    backend_step_amplitude_seconds = _coerce_float(
        section.get(
            "backend_step_amplitude_seconds",
            _DEFAULT_CONFIG.common_mode_systematics.backend_step_amplitude_seconds,
        ),
        "common_mode_systematics.backend_step_amplitude_seconds",
    )
    backend_drift_amplitude_seconds = _coerce_float(
        section.get(
            "backend_drift_amplitude_seconds",
            _DEFAULT_CONFIG.common_mode_systematics.backend_drift_amplitude_seconds,
        ),
        "common_mode_systematics.backend_drift_amplitude_seconds",
    )
    backend_segment_drift_amplitude_seconds = _coerce_float(
        section.get(
            "backend_segment_drift_amplitude_seconds",
            _DEFAULT_CONFIG.common_mode_systematics.backend_segment_drift_amplitude_seconds,
        ),
        "common_mode_systematics.backend_segment_drift_amplitude_seconds",
    )
    backend_band_event_amplitude_seconds = _coerce_float(
        section.get(
            "backend_band_event_amplitude_seconds",
            _DEFAULT_CONFIG.common_mode_systematics.backend_band_event_amplitude_seconds,
        ),
        "common_mode_systematics.backend_band_event_amplitude_seconds",
    )
    backend_switch_rate_per_year = _coerce_float(
        section.get(
            "backend_switch_rate_per_year",
            _DEFAULT_CONFIG.common_mode_systematics.backend_switch_rate_per_year,
        ),
        "common_mode_systematics.backend_switch_rate_per_year",
    )
    backend_band_scaling_power = _coerce_float(
        section.get(
            "backend_band_scaling_power",
            _DEFAULT_CONFIG.common_mode_systematics.backend_band_scaling_power,
        ),
        "common_mode_systematics.backend_band_scaling_power",
    )
    backend_crossband_coupling_fraction = _coerce_float(
        section.get(
            "backend_crossband_coupling_fraction",
            _DEFAULT_CONFIG.common_mode_systematics.backend_crossband_coupling_fraction,
        ),
        "common_mode_systematics.backend_crossband_coupling_fraction",
    )
    backend_history_regularization_years = _coerce_float(
        section.get(
            "backend_history_regularization_years",
            _DEFAULT_CONFIG.common_mode_systematics.backend_history_regularization_years,
        ),
        "common_mode_systematics.backend_history_regularization_years",
    )
    backend_era_overlap_fraction = _coerce_float(
        section.get(
            "backend_era_overlap_fraction",
            _DEFAULT_CONFIG.common_mode_systematics.backend_era_overlap_fraction,
        ),
        "common_mode_systematics.backend_era_overlap_fraction",
    )
    band_common_chromatic_enabled = _coerce_bool(
        section.get(
            "band_common_chromatic_enabled",
            _DEFAULT_CONFIG.common_mode_systematics.band_common_chromatic_enabled,
        ),
        "common_mode_systematics.band_common_chromatic_enabled",
    )
    band_common_chromatic_amplitude_seconds = _coerce_float(
        section.get(
            "band_common_chromatic_amplitude_seconds",
            _DEFAULT_CONFIG.common_mode_systematics.band_common_chromatic_amplitude_seconds,
        ),
        "common_mode_systematics.band_common_chromatic_amplitude_seconds",
    )
    band_common_chromatic_spectral_index = _coerce_float(
        section.get(
            "band_common_chromatic_spectral_index",
            _DEFAULT_CONFIG.common_mode_systematics.band_common_chromatic_spectral_index,
        ),
        "common_mode_systematics.band_common_chromatic_spectral_index",
    )
    band_common_chromatic_drift_amplitude_seconds = _coerce_float(
        section.get(
            "band_common_chromatic_drift_amplitude_seconds",
            _DEFAULT_CONFIG.common_mode_systematics.band_common_chromatic_drift_amplitude_seconds,
        ),
        "common_mode_systematics.band_common_chromatic_drift_amplitude_seconds",
    )
    visibility_sky_power = _coerce_float(
        section.get(
            "visibility_sky_power",
            _DEFAULT_CONFIG.common_mode_systematics.visibility_sky_power,
        ),
        "common_mode_systematics.visibility_sky_power",
    )
    visibility_cadence_power = _coerce_float(
        section.get(
            "visibility_cadence_power",
            _DEFAULT_CONFIG.common_mode_systematics.visibility_cadence_power,
        ),
        "common_mode_systematics.visibility_cadence_power",
    )
    visibility_band_power = _coerce_float(
        section.get(
            "visibility_band_power",
            _DEFAULT_CONFIG.common_mode_systematics.visibility_band_power,
        ),
        "common_mode_systematics.visibility_band_power",
    )
    visibility_span_power = _coerce_float(
        section.get(
            "visibility_span_power",
            _DEFAULT_CONFIG.common_mode_systematics.visibility_span_power,
        ),
        "common_mode_systematics.visibility_span_power",
    )
    visibility_band_occupancy_power = _coerce_float(
        section.get(
            "visibility_band_occupancy_power",
            _DEFAULT_CONFIG.common_mode_systematics.visibility_band_occupancy_power,
        ),
        "common_mode_systematics.visibility_band_occupancy_power",
    )
    visibility_sampling_irregularity_power = _coerce_float(
        section.get(
            "visibility_sampling_irregularity_power",
            _DEFAULT_CONFIG.common_mode_systematics.visibility_sampling_irregularity_power,
        ),
        "common_mode_systematics.visibility_sampling_irregularity_power",
    )
    visibility_history_power = _coerce_float(
        section.get(
            "visibility_history_power",
            _DEFAULT_CONFIG.common_mode_systematics.visibility_history_power,
        ),
        "common_mode_systematics.visibility_history_power",
    )
    visibility_floor = _coerce_float(
        section.get("visibility_floor", _DEFAULT_CONFIG.common_mode_systematics.visibility_floor),
        "common_mode_systematics.visibility_floor",
    )
    _validate_positive("common_mode_systematics.clock_A_red", clock_a_red, allow_zero=True)
    _validate_positive("common_mode_systematics.clock_gamma_red", clock_gamma_red)
    _validate_positive("common_mode_systematics.ephemeris_A_red", ephemeris_a_red, allow_zero=True)
    _validate_positive("common_mode_systematics.ephemeris_gamma_red", ephemeris_gamma_red)
    _validate_positive(
        "common_mode_systematics.ephemeris_velocity_A_red",
        ephemeris_velocity_a_red,
        allow_zero=True,
    )
    _validate_positive(
        "common_mode_systematics.ephemeris_velocity_gamma_red",
        ephemeris_velocity_gamma_red,
    )
    _validate_positive(
        "common_mode_systematics.ephemeris_acceleration_A_red",
        ephemeris_acceleration_a_red,
        allow_zero=True,
    )
    _validate_positive(
        "common_mode_systematics.ephemeris_acceleration_gamma_red",
        ephemeris_acceleration_gamma_red,
    )
    _validate_positive(
        "common_mode_systematics.ephemeris_orbital_amplitude_seconds",
        ephemeris_orbital_amplitude_seconds,
        allow_zero=True,
    )
    _validate_positive(
        "common_mode_systematics.ephemeris_jupiter_amplitude_seconds",
        ephemeris_jupiter_amplitude_seconds,
        allow_zero=True,
    )
    _validate_positive(
        "common_mode_systematics.ephemeris_saturn_amplitude_seconds",
        ephemeris_saturn_amplitude_seconds,
        allow_zero=True,
    )
    _validate_positive(
        "common_mode_systematics.ephemeris_uranus_amplitude_seconds",
        ephemeris_uranus_amplitude_seconds,
        allow_zero=True,
    )
    _validate_positive(
        "common_mode_systematics.ephemeris_neptune_amplitude_seconds",
        ephemeris_neptune_amplitude_seconds,
        allow_zero=True,
    )
    _validate_positive(
        "common_mode_systematics.ephemeris_ssb_breathing_amplitude_seconds",
        ephemeris_ssb_breathing_amplitude_seconds,
        allow_zero=True,
    )
    _validate_positive(
        "common_mode_systematics.ephemeris_planet_phase_scatter_radians",
        ephemeris_planet_phase_scatter_radians,
        allow_zero=True,
    )
    _validate_positive(
        "common_mode_systematics.ephemeris_planet_harmonic_ratio",
        ephemeris_planet_harmonic_ratio,
        allow_zero=True,
    )
    _validate_positive(
        "common_mode_systematics.ephemeris_planet_drift_fraction",
        ephemeris_planet_drift_fraction,
        allow_zero=True,
    )
    _validate_positive(
        "common_mode_systematics.ephemeris_earth_orbit_sideband_ratio",
        ephemeris_earth_orbit_sideband_ratio,
        allow_zero=True,
    )
    _validate_positive("common_mode_systematics.backend_A_red", backend_a_red, allow_zero=True)
    _validate_positive("common_mode_systematics.backend_gamma_red", backend_gamma_red)
    _validate_positive(
        "common_mode_systematics.backend_step_amplitude_seconds",
        backend_step_amplitude_seconds,
        allow_zero=True,
    )
    _validate_positive(
        "common_mode_systematics.backend_drift_amplitude_seconds",
        backend_drift_amplitude_seconds,
        allow_zero=True,
    )
    _validate_positive(
        "common_mode_systematics.backend_segment_drift_amplitude_seconds",
        backend_segment_drift_amplitude_seconds,
        allow_zero=True,
    )
    _validate_positive(
        "common_mode_systematics.backend_band_event_amplitude_seconds",
        backend_band_event_amplitude_seconds,
        allow_zero=True,
    )
    _validate_positive(
        "common_mode_systematics.backend_switch_rate_per_year",
        backend_switch_rate_per_year,
        allow_zero=True,
    )
    _validate_positive(
        "common_mode_systematics.backend_band_scaling_power",
        backend_band_scaling_power,
        allow_zero=True,
    )
    _validate_positive(
        "common_mode_systematics.backend_crossband_coupling_fraction",
        backend_crossband_coupling_fraction,
        allow_zero=True,
    )
    _validate_positive(
        "common_mode_systematics.backend_history_regularization_years",
        backend_history_regularization_years,
        allow_zero=True,
    )
    _validate_positive(
        "common_mode_systematics.backend_era_overlap_fraction",
        backend_era_overlap_fraction,
        allow_zero=True,
    )
    _validate_positive(
        "common_mode_systematics.band_common_chromatic_amplitude_seconds",
        band_common_chromatic_amplitude_seconds,
        allow_zero=True,
    )
    _validate_positive(
        "common_mode_systematics.band_common_chromatic_spectral_index",
        band_common_chromatic_spectral_index,
        allow_zero=True,
    )
    _validate_positive(
        "common_mode_systematics.band_common_chromatic_drift_amplitude_seconds",
        band_common_chromatic_drift_amplitude_seconds,
        allow_zero=True,
    )
    _validate_positive("common_mode_systematics.visibility_sky_power", visibility_sky_power, allow_zero=True)
    _validate_positive(
        "common_mode_systematics.visibility_cadence_power",
        visibility_cadence_power,
        allow_zero=True,
    )
    _validate_positive("common_mode_systematics.visibility_band_power", visibility_band_power, allow_zero=True)
    _validate_positive("common_mode_systematics.visibility_span_power", visibility_span_power, allow_zero=True)
    _validate_positive(
        "common_mode_systematics.visibility_band_occupancy_power",
        visibility_band_occupancy_power,
        allow_zero=True,
    )
    _validate_positive(
        "common_mode_systematics.visibility_sampling_irregularity_power",
        visibility_sampling_irregularity_power,
        allow_zero=True,
    )
    _validate_positive(
        "common_mode_systematics.visibility_history_power",
        visibility_history_power,
        allow_zero=True,
    )
    if not 0.0 <= ephemeris_orbital_harmonic_ratio <= 1.0:
        raise ConfigError("'common_mode_systematics.ephemeris_orbital_harmonic_ratio' must lie in [0, 1].")
    if not 0.0 <= ephemeris_planet_harmonic_ratio <= 1.0:
        raise ConfigError("'common_mode_systematics.ephemeris_planet_harmonic_ratio' must lie in [0, 1].")
    if not 0.0 <= ephemeris_planet_drift_fraction <= 1.0:
        raise ConfigError("'common_mode_systematics.ephemeris_planet_drift_fraction' must lie in [0, 1].")
    if not 0.0 <= ephemeris_earth_orbit_sideband_ratio <= 1.0:
        raise ConfigError("'common_mode_systematics.ephemeris_earth_orbit_sideband_ratio' must lie in [0, 1].")
    if not 0.0 <= backend_crossband_coupling_fraction <= 1.0:
        raise ConfigError("'common_mode_systematics.backend_crossband_coupling_fraction' must lie in [0, 1].")
    if not 0.0 <= backend_era_overlap_fraction <= 1.0:
        raise ConfigError("'common_mode_systematics.backend_era_overlap_fraction' must lie in [0, 1].")
    if not 0.0 <= visibility_floor <= 1.0:
        raise ConfigError("'common_mode_systematics.visibility_floor' must lie in [0, 1].")
    if clock_n_modes < 1:
        raise ConfigError("'common_mode_systematics.clock_n_modes' must be >= 1.")
    if ephemeris_n_modes < 1:
        raise ConfigError("'common_mode_systematics.ephemeris_n_modes' must be >= 1.")
    if ephemeris_velocity_n_modes < 1:
        raise ConfigError("'common_mode_systematics.ephemeris_velocity_n_modes' must be >= 1.")
    if ephemeris_acceleration_n_modes < 1:
        raise ConfigError("'common_mode_systematics.ephemeris_acceleration_n_modes' must be >= 1.")
    if backend_n_modes < 1:
        raise ConfigError("'common_mode_systematics.backend_n_modes' must be >= 1.")
    return CommonModeSystematicsConfig(
        clock_enabled=clock_enabled,
        clock_A_red=clock_a_red,
        clock_gamma_red=clock_gamma_red,
        clock_n_modes=clock_n_modes,
        ephemeris_enabled=ephemeris_enabled,
        ephemeris_A_red=ephemeris_a_red,
        ephemeris_gamma_red=ephemeris_gamma_red,
        ephemeris_n_modes=ephemeris_n_modes,
        ephemeris_velocity_A_red=ephemeris_velocity_a_red,
        ephemeris_velocity_gamma_red=ephemeris_velocity_gamma_red,
        ephemeris_velocity_n_modes=ephemeris_velocity_n_modes,
        ephemeris_acceleration_A_red=ephemeris_acceleration_a_red,
        ephemeris_acceleration_gamma_red=ephemeris_acceleration_gamma_red,
        ephemeris_acceleration_n_modes=ephemeris_acceleration_n_modes,
        ephemeris_orbital_amplitude_seconds=ephemeris_orbital_amplitude_seconds,
        ephemeris_orbital_harmonic_ratio=ephemeris_orbital_harmonic_ratio,
        ephemeris_jupiter_amplitude_seconds=ephemeris_jupiter_amplitude_seconds,
        ephemeris_saturn_amplitude_seconds=ephemeris_saturn_amplitude_seconds,
        ephemeris_uranus_amplitude_seconds=ephemeris_uranus_amplitude_seconds,
        ephemeris_neptune_amplitude_seconds=ephemeris_neptune_amplitude_seconds,
        ephemeris_ssb_breathing_amplitude_seconds=ephemeris_ssb_breathing_amplitude_seconds,
        ephemeris_planet_phase_scatter_radians=ephemeris_planet_phase_scatter_radians,
        ephemeris_planet_harmonic_ratio=ephemeris_planet_harmonic_ratio,
        ephemeris_planet_drift_fraction=ephemeris_planet_drift_fraction,
        ephemeris_earth_orbit_sideband_ratio=ephemeris_earth_orbit_sideband_ratio,
        backend_enabled=backend_enabled,
        backend_A_red=backend_a_red,
        backend_gamma_red=backend_gamma_red,
        backend_n_modes=backend_n_modes,
        backend_step_amplitude_seconds=backend_step_amplitude_seconds,
        backend_drift_amplitude_seconds=backend_drift_amplitude_seconds,
        backend_segment_drift_amplitude_seconds=backend_segment_drift_amplitude_seconds,
        backend_band_event_amplitude_seconds=backend_band_event_amplitude_seconds,
        backend_switch_rate_per_year=backend_switch_rate_per_year,
        backend_band_scaling_power=backend_band_scaling_power,
        backend_crossband_coupling_fraction=backend_crossband_coupling_fraction,
        backend_history_regularization_years=backend_history_regularization_years,
        backend_era_overlap_fraction=backend_era_overlap_fraction,
        band_common_chromatic_enabled=band_common_chromatic_enabled,
        band_common_chromatic_amplitude_seconds=band_common_chromatic_amplitude_seconds,
        band_common_chromatic_spectral_index=band_common_chromatic_spectral_index,
        band_common_chromatic_drift_amplitude_seconds=band_common_chromatic_drift_amplitude_seconds,
        visibility_sky_power=visibility_sky_power,
        visibility_cadence_power=visibility_cadence_power,
        visibility_band_power=visibility_band_power,
        visibility_span_power=visibility_span_power,
        visibility_band_occupancy_power=visibility_band_occupancy_power,
        visibility_sampling_irregularity_power=visibility_sampling_irregularity_power,
        visibility_history_power=visibility_history_power,
        visibility_floor=visibility_floor,
    )


def _build_dm_noise(raw: Mapping[str, Any]) -> DMNoiseConfig:
    section = _expect_mapping("dm_noise", raw)
    enabled = _coerce_bool(section.get("enabled", _DEFAULT_CONFIG.dm_noise.enabled), "dm_noise.enabled")
    a_dm = _coerce_float(section.get("A_dm", _DEFAULT_CONFIG.dm_noise.A_dm), "dm_noise.A_dm")
    gamma_dm = _coerce_float(section.get("gamma_dm", _DEFAULT_CONFIG.dm_noise.gamma_dm), "dm_noise.gamma_dm")
    n_dm_modes = _coerce_int(section.get("n_dm_modes", _DEFAULT_CONFIG.dm_noise.n_dm_modes), "dm_noise.n_dm_modes")
    a_dm_slow = _coerce_float(section.get("A_dm_slow", _DEFAULT_CONFIG.dm_noise.A_dm_slow), "dm_noise.A_dm_slow")
    gamma_dm_slow = _coerce_float(
        section.get("gamma_dm_slow", _DEFAULT_CONFIG.dm_noise.gamma_dm_slow),
        "dm_noise.gamma_dm_slow",
    )
    n_dm_modes_slow = _coerce_int(
        section.get("n_dm_modes_slow", _DEFAULT_CONFIG.dm_noise.n_dm_modes_slow),
        "dm_noise.n_dm_modes_slow",
    )
    a_dm_fast = _coerce_float(section.get("A_dm_fast", _DEFAULT_CONFIG.dm_noise.A_dm_fast), "dm_noise.A_dm_fast")
    gamma_dm_fast = _coerce_float(
        section.get("gamma_dm_fast", _DEFAULT_CONFIG.dm_noise.gamma_dm_fast),
        "dm_noise.gamma_dm_fast",
    )
    n_dm_modes_fast = _coerce_int(
        section.get("n_dm_modes_fast", _DEFAULT_CONFIG.dm_noise.n_dm_modes_fast),
        "dm_noise.n_dm_modes_fast",
    )
    reference_frequency_mhz = _coerce_float(
        section.get("reference_frequency_mhz", _DEFAULT_CONFIG.dm_noise.reference_frequency_mhz),
        "dm_noise.reference_frequency_mhz",
    )
    a_dm_log10_scatter = _coerce_float(
        section.get("A_dm_log10_scatter", _DEFAULT_CONFIG.dm_noise.A_dm_log10_scatter),
        "dm_noise.A_dm_log10_scatter",
    )
    gamma_dm_scatter = _coerce_float(
        section.get("gamma_dm_scatter", _DEFAULT_CONFIG.dm_noise.gamma_dm_scatter),
        "dm_noise.gamma_dm_scatter",
    )
    solar_wind_enabled = _coerce_bool(
        section.get("solar_wind_enabled", _DEFAULT_CONFIG.dm_noise.solar_wind_enabled),
        "dm_noise.solar_wind_enabled",
    )
    solar_wind_amplitude_seconds = _coerce_float(
        section.get("solar_wind_amplitude_seconds", _DEFAULT_CONFIG.dm_noise.solar_wind_amplitude_seconds),
        "dm_noise.solar_wind_amplitude_seconds",
    )
    solar_wind_phase_scatter_days = _coerce_float(
        section.get("solar_wind_phase_scatter_days", _DEFAULT_CONFIG.dm_noise.solar_wind_phase_scatter_days),
        "dm_noise.solar_wind_phase_scatter_days",
    )
    solar_wind_harmonic_ratio = _coerce_float(
        section.get("solar_wind_harmonic_ratio", _DEFAULT_CONFIG.dm_noise.solar_wind_harmonic_ratio),
        "dm_noise.solar_wind_harmonic_ratio",
    )
    dm_event_rate_per_year = _coerce_float(
        section.get("dm_event_rate_per_year", _DEFAULT_CONFIG.dm_noise.dm_event_rate_per_year),
        "dm_noise.dm_event_rate_per_year",
    )
    dm_event_amplitude_seconds = _coerce_float(
        section.get("dm_event_amplitude_seconds", _DEFAULT_CONFIG.dm_noise.dm_event_amplitude_seconds),
        "dm_noise.dm_event_amplitude_seconds",
    )
    dm_event_duration_days = _coerce_float(
        section.get("dm_event_duration_days", _DEFAULT_CONFIG.dm_noise.dm_event_duration_days),
        "dm_noise.dm_event_duration_days",
    )
    dm_jump_rate_per_year = _coerce_float(
        section.get("dm_jump_rate_per_year", _DEFAULT_CONFIG.dm_noise.dm_jump_rate_per_year),
        "dm_noise.dm_jump_rate_per_year",
    )
    dm_jump_amplitude_seconds = _coerce_float(
        section.get("dm_jump_amplitude_seconds", _DEFAULT_CONFIG.dm_noise.dm_jump_amplitude_seconds),
        "dm_noise.dm_jump_amplitude_seconds",
    )
    _validate_positive("dm_noise.A_dm", a_dm, allow_zero=True)
    _validate_positive("dm_noise.gamma_dm", gamma_dm)
    _validate_positive("dm_noise.A_dm_slow", a_dm_slow, allow_zero=True)
    _validate_positive("dm_noise.gamma_dm_slow", gamma_dm_slow)
    _validate_positive("dm_noise.A_dm_fast", a_dm_fast, allow_zero=True)
    _validate_positive("dm_noise.gamma_dm_fast", gamma_dm_fast)
    _validate_positive("dm_noise.reference_frequency_mhz", reference_frequency_mhz)
    _validate_positive("dm_noise.A_dm_log10_scatter", a_dm_log10_scatter, allow_zero=True)
    _validate_positive("dm_noise.gamma_dm_scatter", gamma_dm_scatter, allow_zero=True)
    _validate_positive("dm_noise.solar_wind_amplitude_seconds", solar_wind_amplitude_seconds, allow_zero=True)
    _validate_positive("dm_noise.solar_wind_phase_scatter_days", solar_wind_phase_scatter_days, allow_zero=True)
    if not 0.0 <= solar_wind_harmonic_ratio <= 1.0:
        raise ConfigError("'dm_noise.solar_wind_harmonic_ratio' must lie in [0, 1].")
    _validate_positive("dm_noise.dm_event_rate_per_year", dm_event_rate_per_year, allow_zero=True)
    _validate_positive("dm_noise.dm_event_amplitude_seconds", dm_event_amplitude_seconds, allow_zero=True)
    _validate_positive("dm_noise.dm_event_duration_days", dm_event_duration_days, allow_zero=True)
    _validate_positive("dm_noise.dm_jump_rate_per_year", dm_jump_rate_per_year, allow_zero=True)
    _validate_positive("dm_noise.dm_jump_amplitude_seconds", dm_jump_amplitude_seconds, allow_zero=True)
    if n_dm_modes < 1:
        raise ConfigError("'dm_noise.n_dm_modes' must be >= 1.")
    if n_dm_modes_slow < 1:
        raise ConfigError("'dm_noise.n_dm_modes_slow' must be >= 1.")
    if n_dm_modes_fast < 1:
        raise ConfigError("'dm_noise.n_dm_modes_fast' must be >= 1.")
    return DMNoiseConfig(
        enabled=enabled,
        A_dm=a_dm,
        gamma_dm=gamma_dm,
        n_dm_modes=n_dm_modes,
        A_dm_slow=a_dm_slow,
        gamma_dm_slow=gamma_dm_slow,
        n_dm_modes_slow=n_dm_modes_slow,
        A_dm_fast=a_dm_fast,
        gamma_dm_fast=gamma_dm_fast,
        n_dm_modes_fast=n_dm_modes_fast,
        reference_frequency_mhz=reference_frequency_mhz,
        A_dm_log10_scatter=a_dm_log10_scatter,
        gamma_dm_scatter=gamma_dm_scatter,
        solar_wind_enabled=solar_wind_enabled,
        solar_wind_amplitude_seconds=solar_wind_amplitude_seconds,
        solar_wind_phase_scatter_days=solar_wind_phase_scatter_days,
        solar_wind_harmonic_ratio=solar_wind_harmonic_ratio,
        dm_event_rate_per_year=dm_event_rate_per_year,
        dm_event_amplitude_seconds=dm_event_amplitude_seconds,
        dm_event_duration_days=dm_event_duration_days,
        dm_jump_rate_per_year=dm_jump_rate_per_year,
        dm_jump_amplitude_seconds=dm_jump_amplitude_seconds,
    )


def _build_output(raw: Mapping[str, Any]) -> OutputConfig:
    section = _expect_mapping("output", raw)
    return OutputConfig(
        directory=_coerce_str(section.get("directory", _DEFAULT_CONFIG.output.directory), "output.directory"),
        filename=_coerce_str(section.get("filename", _DEFAULT_CONFIG.output.filename), "output.filename"),
    )


def _build_pulsars(items: Any) -> list[PulsarConfig]:
    if items is None:
        return _DEFAULT_CONFIG.pulsars
    if not isinstance(items, list) or not items:
        raise ConfigError("'pulsars' must be a non-empty list of pulsar definitions.")

    pulsars: list[PulsarConfig] = []
    seen_names: set[str] = set()
    for index, item in enumerate(items):
        if not isinstance(item, Mapping):
            raise ConfigError(f"'pulsars[{index}]' must be a mapping.")
        name = _coerce_str(item.get("name"), f"pulsars[{index}].name")
        lon_deg = _coerce_float(item.get("lon_deg"), f"pulsars[{index}].lon_deg")
        lat_deg = _coerce_float(item.get("lat_deg"), f"pulsars[{index}].lat_deg")
        distance_kpc = _coerce_optional_float(item.get("distance_kpc"), f"pulsars[{index}].distance_kpc")
        if not 0.0 <= lon_deg < 360.0:
            raise ConfigError(f"'pulsars[{index}].lon_deg' must be in [0, 360), got {lon_deg}.")
        if not -90.0 <= lat_deg <= 90.0:
            raise ConfigError(f"'pulsars[{index}].lat_deg' must be in [-90, 90], got {lat_deg}.")
        if distance_kpc is not None and distance_kpc <= 0.0:
            raise ConfigError(f"'pulsars[{index}].distance_kpc' must be > 0 when provided, got {distance_kpc}.")
        if name in seen_names:
            raise ConfigError(f"Duplicate pulsar name '{name}' is not allowed.")
        seen_names.add(name)
        pulsars.append(PulsarConfig(name=name, lon_deg=lon_deg, lat_deg=lat_deg, distance_kpc=distance_kpc))
    return pulsars


def load_config(path: str | Path) -> PrototypeConfig:
    raw = _load_yaml(path)
    seed = _coerce_int(raw.get("seed", _DEFAULT_CONFIG.seed), "seed")
    if seed < 0:
        raise ConfigError("'seed' must be >= 0.")

    cosmology = _build_cosmology(raw.get("cosmology"))
    frequency = _build_frequency(raw.get("frequency"))
    redshift = _build_redshift(raw.get("redshift"))
    mass = _build_mass(raw.get("mass"))
    sky = _build_sky(raw.get("sky"))
    lss = _build_lss(raw.get("lss"), redshift, sky)
    population = _build_population(raw.get("population"), mass)
    split = _build_split(raw.get("split"))
    background = _build_background(raw.get("background"))
    pulsar_distance = _build_pulsar_distance(raw.get("pulsar_distance"))
    observation = _build_observation(raw.get("observation"))
    array_heterogeneity = _build_array_heterogeneity(raw.get("array_heterogeneity"))
    residual_basis = _build_residual_basis(raw.get("residual_basis"))
    timing_model = _build_timing_model(raw.get("timing_model"))
    white_noise = _build_white_noise(raw.get("white_noise"))
    red_noise = _build_red_noise(raw.get("red_noise"))
    dm_noise = _build_dm_noise(raw.get("dm_noise"))
    common_mode_systematics = _build_common_mode_systematics(raw.get("common_mode_systematics"))
    if red_noise.n_red_modes > residual_basis.n_frequencies:
        raise ConfigError(
            "'red_noise.n_red_modes' must be <= 'residual_basis.n_frequencies' so the sampled red-noise basis exists."
        )
    if common_mode_systematics.clock_n_modes > residual_basis.n_frequencies:
        raise ConfigError(
            "'common_mode_systematics.clock_n_modes' must be <= 'residual_basis.n_frequencies'."
        )
    if common_mode_systematics.ephemeris_n_modes > residual_basis.n_frequencies:
        raise ConfigError(
            "'common_mode_systematics.ephemeris_n_modes' must be <= 'residual_basis.n_frequencies'."
        )
    if common_mode_systematics.ephemeris_velocity_n_modes > residual_basis.n_frequencies:
        raise ConfigError(
            "'common_mode_systematics.ephemeris_velocity_n_modes' must be <= 'residual_basis.n_frequencies'."
        )
    if common_mode_systematics.ephemeris_acceleration_n_modes > residual_basis.n_frequencies:
        raise ConfigError(
            "'common_mode_systematics.ephemeris_acceleration_n_modes' must be <= 'residual_basis.n_frequencies'."
        )
    if common_mode_systematics.backend_n_modes > residual_basis.n_frequencies:
        raise ConfigError(
            "'common_mode_systematics.backend_n_modes' must be <= 'residual_basis.n_frequencies'."
        )
    if dm_noise.n_dm_modes > residual_basis.n_frequencies:
        raise ConfigError("'dm_noise.n_dm_modes' must be <= 'residual_basis.n_frequencies'.")
    if dm_noise.n_dm_modes_slow > residual_basis.n_frequencies:
        raise ConfigError("'dm_noise.n_dm_modes_slow' must be <= 'residual_basis.n_frequencies'.")
    if dm_noise.n_dm_modes_fast > residual_basis.n_frequencies:
        raise ConfigError("'dm_noise.n_dm_modes_fast' must be <= 'residual_basis.n_frequencies'.")
    output = _build_output(raw.get("output"))
    pulsars = _build_pulsars(raw.get("pulsars"))

    return PrototypeConfig(
        seed=seed,
        cosmology=cosmology,
        frequency=frequency,
        redshift=redshift,
        mass=mass,
        sky=sky,
        lss=lss,
        population=population,
        split=split,
        background=background,
        pulsar_distance=pulsar_distance,
        observation=observation,
        array_heterogeneity=array_heterogeneity,
        residual_basis=residual_basis,
        timing_model=timing_model,
        white_noise=white_noise,
        red_noise=red_noise,
        dm_noise=dm_noise,
        common_mode_systematics=common_mode_systematics,
        output=output,
        pulsars=pulsars,
    )


def save_config(config: PrototypeConfig, path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(asdict(config), handle, sort_keys=False)
    return target
