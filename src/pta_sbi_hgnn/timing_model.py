from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from .config import TimingModelConfig, WhiteNoiseConfig
from .types import ObservationSchedule, PulsarMetadata, TimingModelDesign

_YEAR_SECONDS = 365.25 * 86400.0


@dataclass(frozen=True)
class _TimingLocalDesign:
    fit_design_matrix: np.ndarray
    physical_design_matrix: np.ndarray
    basis_labels: tuple[str, ...]
    physical_basis_labels: tuple[str, ...]
    omitted_basis_labels: tuple[str, ...]
    shared_basis_labels: tuple[str, ...]
    reference_time_seconds: float
    fit_weight_diagonal: np.ndarray
    prior_precision_diagonal: np.ndarray
    prior_precision_matrix: np.ndarray


def timing_reference_time_seconds(schedule: ObservationSchedule, config: TimingModelConfig) -> float:
    if config.reference_time == "start":
        return float(schedule.toa_seconds[0])
    return float(np.mean(schedule.toa_seconds))


def _chromatic_scale(schedule: ObservationSchedule, reference_frequency_mhz: float) -> np.ndarray:
    frequency_ratio = np.asarray(schedule.observing_frequency_mhz, dtype=float) / float(reference_frequency_mhz)
    return np.power(np.clip(frequency_ratio, 1.0e-12, None), -2.0)


def _stable_uniform_01(*parts: str) -> float:
    payload = "|".join(parts).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=False) / float(2**64 - 1)


def _stable_centered(*parts: str) -> float:
    return 2.0 * _stable_uniform_01(*parts) - 1.0


def _append_block(
    columns: list[np.ndarray],
    labels: list[str],
    included_blocks: set[str],
    block_name: str,
    block_columns: list[np.ndarray],
    block_labels: list[str],
) -> None:
    columns.extend(block_columns)
    labels.extend(block_labels)
    included_blocks.add(block_name)


def _timing_fit_weight_diagonal(
    schedule: ObservationSchedule,
    config: TimingModelConfig,
    white_noise: WhiteNoiseConfig | None,
) -> np.ndarray:
    toa_seconds = np.asarray(schedule.toa_seconds, dtype=float)
    observing_frequency_mhz = np.asarray(schedule.observing_frequency_mhz, dtype=float)
    median_frequency = float(np.median(observing_frequency_mhz))
    frequency_scale = np.power(
        np.clip(median_frequency / np.clip(observing_frequency_mhz, 1.0e-6, None), 0.25, 4.0),
        config.fit_weight_frequency_power,
    )

    local_spacing_days = np.full(toa_seconds.size, max(schedule.mean_cadence_days, 1.0), dtype=float)
    if toa_seconds.size > 1:
        spacing_days = np.diff(toa_seconds) / 86400.0
        local_spacing_days[0] = spacing_days[0]
        local_spacing_days[-1] = spacing_days[-1]
        if toa_seconds.size > 2:
            local_spacing_days[1:-1] = 0.5 * (spacing_days[:-1] + spacing_days[1:])
    cadence_scale = np.power(
        np.clip(local_spacing_days / max(schedule.target_mean_cadence_days, 1.0e-6), 0.25, 4.0),
        config.fit_weight_cadence_power,
    )
    band_scale = max(float(schedule.nominal_band_count), 1.0) ** (-config.fit_weight_band_power)
    sigma_scale = np.clip(frequency_scale * cadence_scale * band_scale, 1.0e-3, 1.0e3)
    white_scale = 1.0
    if white_noise is not None:
        white_std = math.sqrt((float(white_noise.efac) * float(white_noise.sigma_toa)) ** 2 + float(white_noise.equad) ** 2)
        white_scale = max(white_std, 1.0e-18) ** float(config.fit_weight_white_noise_power)
    sigma_eff = np.clip(sigma_scale * white_scale, 1.0e-18, None)
    return np.power(sigma_eff, -2.0)


def _annual_phase_with_shift(dt_years: np.ndarray, shift_radians: float) -> np.ndarray:
    return 2.0 * math.pi * dt_years + float(shift_radians)


def _fit_basis_phase_shift(pulsar: PulsarMetadata, block_name: str, config: TimingModelConfig) -> float:
    if not config.model_mismatch_enabled:
        return 0.0
    return config.mismatch_phase_bias_radians * _stable_centered(pulsar.name, block_name, "phase_shift")


def _fit_astrometric_phase_shift(pulsar: PulsarMetadata, config: TimingModelConfig) -> float:
    if not config.model_mismatch_enabled:
        return 0.0
    return config.mismatch_astrometric_phase_bias_radians * _stable_centered(pulsar.name, "astrometric_phase_shift")


def _fit_astrometric_mix_fraction(pulsar: PulsarMetadata, config: TimingModelConfig) -> float:
    if not config.model_mismatch_enabled:
        return 0.0
    return config.mismatch_astrometric_mix_fraction * _stable_centered(pulsar.name, "astrometric_mix")


def _fit_astrometric_frequency_bias(pulsar: PulsarMetadata, config: TimingModelConfig) -> float:
    if not config.model_mismatch_enabled:
        return 0.0
    return config.mismatch_astrometric_frequency_bias_fraction * _stable_centered(
        pulsar.name,
        "astrometric_frequency_bias",
    )


def _fit_binary_sideband_frequency_bias(pulsar: PulsarMetadata, config: TimingModelConfig) -> float:
    if not config.model_mismatch_enabled:
        return 0.0
    return config.mismatch_binary_sideband_bias_fraction * _stable_centered(
        pulsar.name,
        "binary_sideband_frequency_bias",
    )


def _fit_dm_reference_frequency_mhz(pulsar: PulsarMetadata, config: TimingModelConfig) -> float:
    if not config.model_mismatch_enabled:
        return float(config.dm_reference_frequency_mhz)
    bias = config.mismatch_dm_frequency_bias_fraction * _stable_centered(pulsar.name, "dm_reference_frequency_bias")
    return float(config.dm_reference_frequency_mhz) * max(1.0 + bias, 1.0e-3)


def _binary_orbital_period_years(
    pulsar: PulsarMetadata,
    config: TimingModelConfig,
    *,
    use_fit_mismatch: bool,
) -> float:
    period_days = config.binary_period_min_days + (
        config.binary_period_max_days - config.binary_period_min_days
    ) * _stable_uniform_01(pulsar.name, "binary_period_days")
    if use_fit_mismatch and config.model_mismatch_enabled:
        period_days *= max(
            1.0 + config.mismatch_binary_period_bias_fraction * _stable_centered(pulsar.name, "binary_period_bias"),
            1.0e-3,
        )
    return max(period_days / 365.25, 1.0 / 365.25)


def _binary_inclination_proxy(pulsar: PulsarMetadata) -> float:
    return float(0.15 + 0.8 * _stable_uniform_01(pulsar.name, "binary_inclination"))


def _scaled_column_mix(target: np.ndarray, source: np.ndarray, fraction: float) -> np.ndarray:
    target_scale = max(float(np.std(target)), 1.0e-18)
    source_scale = max(float(np.std(source)), 1.0e-18)
    return target + float(fraction) * target_scale / source_scale * source


def _apply_fit_space_mismatch(
    columns: list[np.ndarray],
    labels: list[str],
    pulsar: PulsarMetadata,
    config: TimingModelConfig,
) -> list[np.ndarray]:
    if not config.model_mismatch_enabled or config.mismatch_basis_contamination_fraction <= 0.0:
        return columns
    contaminated = [np.asarray(column, dtype=float).copy() for column in columns]
    label_to_index = {label: index for index, label in enumerate(labels)}
    contamination = float(config.mismatch_basis_contamination_fraction)

    def mix(target_label: str, source_label: str, key: str, *, scale: float = 1.0) -> None:
        target_index = label_to_index.get(target_label)
        source_index = label_to_index.get(source_label)
        if target_index is None or source_index is None:
            return
        fraction = contamination * float(scale) * _stable_centered(pulsar.name, key)
        contaminated[target_index] = _scaled_column_mix(
            contaminated[target_index],
            contaminated[source_index],
            fraction,
        )

    mix("spin_down", "spin_frequency_second_derivative", "spin_spin_coupling", scale=0.8)
    mix("position_error_sine", "proper_motion_sine_t", "astrometry_pos_pm_sine")
    mix("position_error_cosine", "proper_motion_cosine_t", "astrometry_pos_pm_cosine")
    mix("proper_motion_sine_t", "parallax_sine_2annual", "astrometry_pm_px_sine", scale=0.8)
    mix("proper_motion_cosine_t", "parallax_cosine_2annual", "astrometry_pm_px_cosine", scale=0.8)
    mix("binary_orbit_sine", "binary_ecc_sine_2phi", "binary_orbit_ecc_sine", scale=0.8)
    mix("binary_orbit_cosine", "binary_ecc_cosine_2phi", "binary_orbit_ecc_cosine", scale=0.8)
    mix("binary_orbit_sine_t", "spin_down", "binary_spin_sine", scale=0.6)
    mix("binary_orbit_cosine_t", "spin_down", "binary_spin_cosine", scale=0.6)
    mix("binary_orbit_sine_plus_annual", "position_error_sine", "binary_astrometry_plus_sine", scale=0.9)
    mix("binary_orbit_cosine_plus_annual", "position_error_cosine", "binary_astrometry_plus_cosine", scale=0.9)
    mix("binary_orbit_sine_minus_annual", "proper_motion_sine_t", "binary_astrometry_minus_sine", scale=0.7)
    mix("binary_orbit_cosine_minus_annual", "proper_motion_cosine_t", "binary_astrometry_minus_cosine", scale=0.7)
    return contaminated


def _build_timing_basis(
    schedule: ObservationSchedule,
    pulsar: PulsarMetadata,
    config: TimingModelConfig,
    *,
    use_fit_mismatch: bool,
) -> tuple[np.ndarray, tuple[str, ...], set[str], float]:
    reference_time_seconds = timing_reference_time_seconds(schedule, config)
    dt_years = (schedule.toa_seconds - reference_time_seconds) / _YEAR_SECONDS
    span_years = float(schedule.span_days) / 365.25
    astrometric_years = dt_years * (
        1.0 + (_fit_astrometric_frequency_bias(pulsar, config) if use_fit_mismatch else 0.0)
    )
    astrometric_phase = _annual_phase_with_shift(
        astrometric_years,
        _fit_astrometric_phase_shift(pulsar, config) if use_fit_mismatch else 0.0,
    )
    astrometric_mix = _fit_astrometric_mix_fraction(pulsar, config) if use_fit_mismatch else 0.0
    annual_phase = _annual_phase_with_shift(
        dt_years,
        _fit_basis_phase_shift(pulsar, "annual", config) if use_fit_mismatch else 0.0,
    )
    chromatic = _chromatic_scale(
        schedule,
        _fit_dm_reference_frequency_mhz(pulsar, config) if use_fit_mismatch else config.dm_reference_frequency_mhz,
    )
    parallax_geometry = float(np.cos(np.deg2rad(pulsar.lat_deg)) ** 2)

    columns: list[np.ndarray] = [np.ones_like(dt_years), dt_years, dt_years**2]
    labels = ["phase_offset", "spin_frequency", "spin_down"]
    included_blocks: set[str] = {"spin"}

    if config.fit_spin_second_derivative_terms:
        _append_block(
            columns,
            labels,
            included_blocks,
            "spin_cubic",
            [dt_years**3],
            ["spin_frequency_second_derivative"],
        )

    if config.fit_annual_terms and config.fit_position_error_terms:
        position_sine = np.sin(astrometric_phase)
        position_cosine = np.cos(astrometric_phase)
        _append_block(
            columns,
            labels,
            included_blocks,
            "position",
            [
                position_sine + astrometric_mix * dt_years * position_sine,
                position_cosine + astrometric_mix * dt_years * position_cosine,
            ],
            ["position_error_sine", "position_error_cosine"],
        )

    if config.fit_proper_motion_terms:
        proper_motion_sine = dt_years * np.sin(astrometric_phase)
        proper_motion_cosine = dt_years * np.cos(astrometric_phase)
        _append_block(
            columns,
            labels,
            included_blocks,
            "proper_motion",
            [
                proper_motion_sine + astrometric_mix * np.sin(astrometric_phase),
                proper_motion_cosine + astrometric_mix * np.cos(astrometric_phase),
            ],
            ["proper_motion_sine_t", "proper_motion_cosine_t"],
        )

    if config.fit_parallax_terms and parallax_geometry > 0.0:
        _append_block(
            columns,
            labels,
            included_blocks,
            "parallax",
            [
                parallax_geometry * np.sin(2.0 * annual_phase),
                parallax_geometry * np.cos(2.0 * annual_phase),
            ],
            ["parallax_sine_2annual", "parallax_cosine_2annual"],
        )

    if config.fit_binary_orbital_terms:
        binary_phase = 2.0 * math.pi * dt_years / _binary_orbital_period_years(
            pulsar,
            config,
            use_fit_mismatch=use_fit_mismatch,
        )
        binary_columns = [np.sin(binary_phase), np.cos(binary_phase)]
        binary_labels = ["binary_orbit_sine", "binary_orbit_cosine"]
        if config.fit_binary_eccentric_harmonic_terms:
            binary_columns.extend([np.sin(2.0 * binary_phase), np.cos(2.0 * binary_phase)])
            binary_labels.extend(["binary_ecc_sine_2phi", "binary_ecc_cosine_2phi"])
        if config.fit_binary_period_drift_terms and span_years >= config.binary_period_drift_min_span_years:
            drift_scale = 1.0 + (
                config.mismatch_binary_drift_bias_fraction * _stable_centered(pulsar.name, "binary_drift_bias")
                if use_fit_mismatch and config.model_mismatch_enabled
                else 0.0
            )
            binary_columns.extend([drift_scale * dt_years * np.sin(binary_phase), drift_scale * dt_years * np.cos(binary_phase)])
            binary_labels.extend(["binary_orbit_sine_t", "binary_orbit_cosine_t"])
            if config.fit_binary_eccentric_harmonic_terms:
                binary_columns.extend(
                    [drift_scale * dt_years * np.sin(2.0 * binary_phase), drift_scale * dt_years * np.cos(2.0 * binary_phase)]
                )
                binary_labels.extend(["binary_ecc_sine_2phi_t", "binary_ecc_cosine_2phi_t"])
        if config.fit_binary_shapiro_harmonic_terms:
            shapiro_scale = _binary_inclination_proxy(pulsar) * (
                1.0
                + (
                    config.mismatch_binary_shapiro_bias_fraction * _stable_centered(pulsar.name, "binary_shapiro_bias")
                    if use_fit_mismatch and config.model_mismatch_enabled
                    else 0.0
                )
            )
            binary_columns.extend([shapiro_scale * np.sin(3.0 * binary_phase), shapiro_scale * np.cos(3.0 * binary_phase)])
            binary_labels.extend(["binary_shapiro_sine_3phi", "binary_shapiro_cosine_3phi"])
        if config.fit_binary_annual_sideband_terms and span_years >= config.binary_sideband_min_span_years:
            sideband_frequency_bias = (
                _fit_binary_sideband_frequency_bias(pulsar, config) if use_fit_mismatch else 0.0
            )
            sideband_annual_phase = 2.0 * math.pi * (1.0 + sideband_frequency_bias) * dt_years
            sideband_scale = _binary_inclination_proxy(pulsar) * max(math.sqrt(max(parallax_geometry, 0.0)), 0.25)
            binary_columns.extend(
                [
                    sideband_scale * np.sin(binary_phase + sideband_annual_phase),
                    sideband_scale * np.cos(binary_phase + sideband_annual_phase),
                    sideband_scale * np.sin(binary_phase - sideband_annual_phase),
                    sideband_scale * np.cos(binary_phase - sideband_annual_phase),
                ]
            )
            binary_labels.extend(
                [
                    "binary_orbit_sine_plus_annual",
                    "binary_orbit_cosine_plus_annual",
                    "binary_orbit_sine_minus_annual",
                    "binary_orbit_cosine_minus_annual",
                ]
            )
        _append_block(columns, labels, included_blocks, "binary", binary_columns, binary_labels)

    if config.fit_dm_polynomial:
        _append_block(
            columns,
            labels,
            included_blocks,
            "dm_poly",
            [chromatic * dt_years**order for order in range(config.dm_polynomial_order + 1)],
            [f"dm_poly_order_{order}" for order in range(config.dm_polynomial_order + 1)],
        )

    if config.fit_dm_annual_terms:
        _append_block(
            columns,
            labels,
            included_blocks,
            "dm_annual",
            [chromatic * np.sin(annual_phase), chromatic * np.cos(annual_phase)],
            ["dm_annual_sine", "dm_annual_cosine"],
        )

    if use_fit_mismatch:
        columns = _apply_fit_space_mismatch(columns, labels, pulsar, config)

    return np.column_stack(columns), tuple(labels), included_blocks, reference_time_seconds


def _eligible_optional_blocks(
    schedule: ObservationSchedule,
    pulsar: PulsarMetadata,
    config: TimingModelConfig,
) -> set[str]:
    if not config.heterogeneous_timing_complexity:
        return {"spin_cubic", "position", "proper_motion", "parallax", "binary", "dm_poly", "dm_annual"}

    band_count = int(schedule.nominal_band_count)
    span_years = float(schedule.span_days) / 365.25
    parallax_geometry = float(np.cos(np.deg2rad(pulsar.lat_deg)) ** 2)

    eligible = {"dm_poly"}
    if config.fit_spin_second_derivative_terms and span_years >= config.spin_second_derivative_min_span_years:
        eligible.add("spin_cubic")
    if config.fit_annual_terms and config.fit_position_error_terms:
        eligible.add("position")
    if config.fit_proper_motion_terms and span_years >= config.proper_motion_min_span_years:
        eligible.add("proper_motion")
    if (
        config.fit_parallax_terms
        and span_years >= config.parallax_min_span_years
        and parallax_geometry >= config.parallax_geometry_floor
    ):
        eligible.add("parallax")
    if config.fit_binary_orbital_terms and span_years >= config.binary_min_span_years:
        eligible.add("binary")
    if config.fit_dm_annual_terms and band_count >= config.dm_annual_min_band_count:
        eligible.add("dm_annual")
    return eligible


def _fit_block_mask(
    schedule: ObservationSchedule,
    pulsar: PulsarMetadata,
    config: TimingModelConfig,
    labels: tuple[str, ...],
) -> tuple[np.ndarray, tuple[str, ...]]:
    eligible_blocks = _eligible_optional_blocks(schedule, pulsar, config)
    drop_probabilities = {
        "position": config.mismatch_drop_position_probability,
        "proper_motion": config.mismatch_drop_proper_motion_probability,
        "parallax": config.mismatch_drop_parallax_probability,
        "spin_cubic": config.mismatch_drop_spin_second_derivative_probability,
        "binary": config.mismatch_drop_binary_probability,
        "dm_annual": config.mismatch_drop_dm_annual_probability,
    }
    dropped_blocks: set[str] = set()
    if config.model_mismatch_enabled:
        for block_name, probability in drop_probabilities.items():
            if block_name not in eligible_blocks:
                continue
            draw = _stable_uniform_01(pulsar.name, block_name, "timing_model_mismatch")
            if draw < probability:
                dropped_blocks.add(block_name)

    keep_mask = np.ones(len(labels), dtype=bool)
    omitted_labels: list[str] = []
    for index, label in enumerate(labels):
        block = _block_name_for_label(label)
        if block in drop_probabilities and (block not in eligible_blocks or block in dropped_blocks):
            keep_mask[index] = False
            omitted_labels.append(label)
    return keep_mask, tuple(omitted_labels)


def _block_name_for_label(label: str) -> str:
    if label in {"phase_offset", "spin_frequency", "spin_down"}:
        return "spin"
    if label == "spin_frequency_second_derivative":
        return "spin_cubic"
    if label.startswith("position_error"):
        return "position"
    if label.startswith("proper_motion"):
        return "proper_motion"
    if label.startswith("parallax"):
        return "parallax"
    if label.startswith("binary_"):
        return "binary"
    if label.startswith("dm_poly"):
        return "dm_poly"
    if label.startswith("dm_annual"):
        return "dm_annual"
    if label.startswith("global_clock"):
        return "global_clock"
    if label.startswith("global_ephemeris"):
        return "global_ephemeris"
    return "other"


def _prior_precision_matrix(
    design_matrix: np.ndarray,
    basis_labels: tuple[str, ...],
    weight_diagonal: np.ndarray,
    config: TimingModelConfig,
) -> np.ndarray:
    if design_matrix.shape[1] == 0:
        return np.zeros((0, 0), dtype=float)
    weighted_col_norm = np.sum((weight_diagonal[:, None] * design_matrix) * design_matrix, axis=0)
    family_multiplier = {
        "spin": 0.25,
        "spin_cubic": 0.35,
        "position": 1.0,
        "proper_motion": 1.0,
        "parallax": 1.0,
        "binary": 1.0,
        "dm_poly": 1.1,
        "dm_annual": 1.2,
        "global_clock": 1.5,
        "global_ephemeris": 1.5,
        "other": 1.0,
    }
    prior_diag = np.zeros(design_matrix.shape[1], dtype=float)
    for index, label in enumerate(basis_labels):
        prior_diag[index] = (
            config.prior_strength
            * family_multiplier[_block_name_for_label(label)]
            / max(float(weighted_col_norm[index]), 1.0e-18)
        )
    prior_matrix = np.diag(prior_diag)
    weighted_design = np.sqrt(np.clip(weight_diagonal, 0.0, None))[:, None] * design_matrix
    normalized_design = weighted_design / np.clip(np.linalg.norm(weighted_design, axis=0, keepdims=True), 1.0e-18, None)
    correlation = normalized_design.T @ normalized_design
    label_indices = {label: index for index, label in enumerate(basis_labels)}

    def add_group_coupling(label_predicate: Any, strength: float) -> None:
        if strength <= 0.0:
            return
        indices = [index for index, label in enumerate(basis_labels) if label_predicate(label)]
        if len(indices) < 2:
            return
        diag_scale = np.sqrt(np.clip(prior_diag[indices], 0.0, None))
        block = correlation[np.ix_(indices, indices)]
        scaled = np.diag(diag_scale) @ block @ np.diag(diag_scale)
        prior_matrix[np.ix_(indices, indices)] += float(strength) * scaled
        for row_index in indices:
            prior_matrix[row_index, row_index] = prior_diag[row_index]

    def add_pair_group(left_labels: tuple[str, ...], right_labels: tuple[str, ...], strength: float) -> None:
        if strength <= 0.0:
            return
        left_indices = [label_indices[label] for label in left_labels if label in label_indices]
        right_indices = [label_indices[label] for label in right_labels if label in label_indices]
        if not left_indices or not right_indices:
            return
        left_scale = np.sqrt(np.clip(prior_diag[left_indices], 0.0, None))
        right_scale = np.sqrt(np.clip(prior_diag[right_indices], 0.0, None))
        block = correlation[np.ix_(left_indices, right_indices)]
        scaled = np.diag(left_scale) @ block @ np.diag(right_scale)
        prior_matrix[np.ix_(left_indices, right_indices)] += float(strength) * scaled
        prior_matrix[np.ix_(right_indices, left_indices)] += float(strength) * scaled.T

    add_group_coupling(
        lambda label: _block_name_for_label(label) in {"position", "proper_motion", "parallax"},
        config.astrometric_correlation_strength,
    )
    add_group_coupling(
        lambda label: _block_name_for_label(label) == "binary",
        config.binary_correlation_strength,
    )
    add_group_coupling(
        lambda label: _block_name_for_label(label) in {"spin", "spin_cubic"},
        config.spin_correlation_strength,
    )
    add_pair_group(
        ("phase_offset", "spin_frequency", "spin_down", "spin_frequency_second_derivative"),
        (
            "position_error_sine",
            "position_error_cosine",
            "proper_motion_sine_t",
            "proper_motion_cosine_t",
            "parallax_sine_2annual",
            "parallax_cosine_2annual",
        ),
        config.cross_family_correlation_strength,
    )
    add_pair_group(
        (
            "position_error_sine",
            "position_error_cosine",
            "proper_motion_sine_t",
            "proper_motion_cosine_t",
            "parallax_sine_2annual",
            "parallax_cosine_2annual",
        ),
        tuple(label for label in basis_labels if label.startswith("binary_")),
        0.5 * config.cross_family_correlation_strength,
    )
    return prior_matrix


def _shared_basis_for_pulsar(
    schedule: ObservationSchedule,
    pulsar: PulsarMetadata,
    config: TimingModelConfig,
) -> tuple[np.ndarray, tuple[str, ...]]:
    if not config.joint_array_fit_enabled:
        return np.zeros((schedule.toa_seconds.size, 0), dtype=float), ()
    dt_years = (schedule.toa_seconds - timing_reference_time_seconds(schedule, config)) / _YEAR_SECONDS
    annual_phase = _annual_phase_with_shift(dt_years, _fit_basis_phase_shift(pulsar, "global", config))
    columns: list[np.ndarray] = []
    labels: list[str] = []
    if config.fit_global_clock_annual_terms and config.fit_annual_terms:
        columns.extend([np.sin(annual_phase), np.cos(annual_phase)])
        labels.extend(["global_clock_annual_sine", "global_clock_annual_cosine"])
    if config.fit_global_ephemeris_annual_terms and config.fit_annual_terms:
        direction = np.asarray(pulsar.direction_unit_vector, dtype=float)
        for axis_index, axis_label in enumerate(("x", "y", "z")):
            projection = float(direction[axis_index])
            columns.extend([projection * np.sin(annual_phase), projection * np.cos(annual_phase)])
            labels.extend(
                [
                    f"global_ephemeris_{axis_label}_annual_sine",
                    f"global_ephemeris_{axis_label}_annual_cosine",
                ]
            )
    if not columns:
        return np.zeros((schedule.toa_seconds.size, 0), dtype=float), ()
    return np.column_stack(columns), tuple(labels)


def _weighted_projector(
    design_matrix: np.ndarray,
    weight_diagonal: np.ndarray,
    prior_precision_matrix: np.ndarray,
    rcond: float,
) -> tuple[np.ndarray, np.ndarray, int]:
    weighted_design = weight_diagonal[:, None] * design_matrix
    normal_matrix = design_matrix.T @ weighted_design + prior_precision_matrix
    covariance = np.linalg.pinv(normal_matrix, rcond=rcond)
    projector = np.eye(design_matrix.shape[0], dtype=float) - design_matrix @ covariance @ weighted_design.T
    rank = int(np.linalg.matrix_rank(normal_matrix, tol=rcond))
    return projector, normal_matrix, rank


def _weighted_fit_factors(
    design_matrix: np.ndarray,
    weight_diagonal: np.ndarray,
    prior_precision_matrix: np.ndarray,
    rcond: float,
) -> tuple[np.ndarray, np.ndarray, int]:
    weighted_design = weight_diagonal[:, None] * design_matrix
    normal_matrix = design_matrix.T @ weighted_design + prior_precision_matrix
    covariance = np.linalg.pinv(normal_matrix, rcond=rcond)
    rank = int(np.linalg.matrix_rank(normal_matrix, tol=rcond))
    return covariance, normal_matrix, rank


def _build_local_design(
    schedule: ObservationSchedule,
    pulsar: PulsarMetadata,
    config: TimingModelConfig,
    white_noise: WhiteNoiseConfig | None,
) -> _TimingLocalDesign:
    physical_design_matrix, physical_labels, _, reference_time_seconds = _build_timing_basis(
        schedule,
        pulsar,
        config,
        use_fit_mismatch=False,
    )
    fit_physical_matrix, fit_physical_labels, _, _ = _build_timing_basis(
        schedule,
        pulsar,
        config,
        use_fit_mismatch=True,
    )
    keep_mask, omitted_labels = _fit_block_mask(schedule, pulsar, config, fit_physical_labels)
    design_matrix = fit_physical_matrix[:, keep_mask]
    basis_labels = tuple(label for label, keep in zip(fit_physical_labels, keep_mask, strict=True) if keep)
    fit_weight_diagonal = _timing_fit_weight_diagonal(schedule, config, white_noise)
    prior_precision_matrix = _prior_precision_matrix(design_matrix, basis_labels, fit_weight_diagonal, config)
    prior_precision_diagonal = np.diag(prior_precision_matrix).copy()
    _, shared_basis_labels = _shared_basis_for_pulsar(schedule, pulsar, config)
    return _TimingLocalDesign(
        fit_design_matrix=design_matrix,
        physical_design_matrix=physical_design_matrix,
        basis_labels=basis_labels,
        physical_basis_labels=physical_labels,
        omitted_basis_labels=omitted_labels,
        shared_basis_labels=shared_basis_labels,
        reference_time_seconds=reference_time_seconds,
        fit_weight_diagonal=fit_weight_diagonal,
        prior_precision_diagonal=prior_precision_diagonal,
        prior_precision_matrix=prior_precision_matrix,
    )


def build_timing_design_matrix(
    schedule: ObservationSchedule,
    pulsar: PulsarMetadata,
    config: TimingModelConfig,
    white_noise: WhiteNoiseConfig | None = None,
) -> tuple[np.ndarray, np.ndarray, tuple[str, ...], tuple[str, ...], float]:
    local_design = _build_local_design(schedule, pulsar, config, white_noise)
    return (
        local_design.fit_design_matrix,
        local_design.physical_design_matrix,
        local_design.basis_labels,
        local_design.omitted_basis_labels,
        local_design.reference_time_seconds,
    )


def build_timing_model(
    schedule: ObservationSchedule,
    pulsar: PulsarMetadata,
    config: TimingModelConfig,
    white_noise: WhiteNoiseConfig | None = None,
) -> TimingModelDesign:
    local_design = _build_local_design(schedule, pulsar, config, white_noise)
    projector, normal_matrix, rank = _weighted_projector(
        local_design.fit_design_matrix,
        local_design.fit_weight_diagonal,
        local_design.prior_precision_matrix,
        config.projector_rcond,
    )
    return TimingModelDesign(
        pulsar_name=schedule.pulsar_name,
        basis_labels=local_design.basis_labels,
        physical_basis_labels=local_design.physical_basis_labels,
        omitted_basis_labels=local_design.omitted_basis_labels,
        shared_basis_labels=local_design.shared_basis_labels,
        reference_time_seconds=local_design.reference_time_seconds,
        design_matrix=local_design.fit_design_matrix,
        physical_design_matrix=local_design.physical_design_matrix,
        normal_matrix=normal_matrix,
        projector=projector,
        fit_weight_diagonal=local_design.fit_weight_diagonal,
        prior_precision_diagonal=local_design.prior_precision_diagonal,
        prior_precision_matrix=local_design.prior_precision_matrix,
        coupled_projector_row_blocks=(projector,),
        rank=rank,
        rcond=float(config.projector_rcond),
    )


def build_timing_models(
    schedules: list[ObservationSchedule],
    pulsars: list[PulsarMetadata],
    config: TimingModelConfig,
    white_noise: WhiteNoiseConfig | None = None,
) -> list[TimingModelDesign]:
    local_designs = [
        _build_local_design(schedule, pulsar, config, white_noise)
        for schedule, pulsar in zip(schedules, pulsars, strict=True)
    ]
    if not config.joint_array_fit_enabled or len(local_designs) <= 1:
        return [
            build_timing_model(schedule, pulsar, config, white_noise)
            for schedule, pulsar in zip(schedules, pulsars, strict=True)
        ]

    local_widths = [design.fit_design_matrix.shape[1] for design in local_designs]
    shared_width = len(local_designs[0].shared_basis_labels)
    total_toas = sum(design.fit_design_matrix.shape[0] for design in local_designs)
    total_local_width = sum(local_widths)

    global_design = np.zeros((total_toas, total_local_width + shared_width), dtype=float)
    global_weight = np.zeros(total_toas, dtype=float)
    global_prior = np.zeros((total_local_width + shared_width, total_local_width + shared_width), dtype=float)

    row_slices: list[slice] = []
    col_slices: list[slice] = []
    row_start = 0
    col_start = 0
    for index, design in enumerate(local_designs):
        n_toas = design.fit_design_matrix.shape[0]
        width = design.fit_design_matrix.shape[1]
        row_slice = slice(row_start, row_start + n_toas)
        col_slice = slice(col_start, col_start + width)
        row_slices.append(row_slice)
        col_slices.append(col_slice)
        global_design[row_slice, col_slice] = design.fit_design_matrix
        if shared_width > 0:
            shared_matrix, _ = _shared_basis_for_pulsar(schedules[index], pulsars[index], config)
            global_design[row_slice, total_local_width:] = shared_matrix
        global_weight[row_slice] = design.fit_weight_diagonal
        global_prior[col_slice, col_slice] = design.prior_precision_matrix
        row_start += n_toas
        col_start += width

    if shared_width > 0:
        shared_prior = _prior_precision_matrix(
            global_design[:, total_local_width:],
            local_designs[0].shared_basis_labels,
            global_weight,
            config,
        )
        global_prior[total_local_width:, total_local_width:] = shared_prior

    global_covariance, global_normal_matrix, global_rank = _weighted_fit_factors(
        global_design,
        global_weight,
        global_prior,
        config.projector_rcond,
    )

    models: list[TimingModelDesign] = []
    for index, design in enumerate(local_designs):
        row_slice = row_slices[index]
        col_slice = col_slices[index]
        local_block, _, _ = _weighted_projector(
            design.fit_design_matrix,
            design.fit_weight_diagonal,
            design.prior_precision_matrix,
            config.projector_rcond,
        )
        coupled_blocks = tuple(np.empty((0, 0), dtype=float) for _ in row_slices)
        models.append(
            TimingModelDesign(
                pulsar_name=schedules[index].pulsar_name,
                basis_labels=design.basis_labels,
                physical_basis_labels=design.physical_basis_labels,
                omitted_basis_labels=design.omitted_basis_labels,
                shared_basis_labels=design.shared_basis_labels,
                reference_time_seconds=design.reference_time_seconds,
                design_matrix=design.fit_design_matrix,
                physical_design_matrix=design.physical_design_matrix,
                normal_matrix=global_normal_matrix[col_slice, col_slice],
                projector=local_block,
                fit_weight_diagonal=design.fit_weight_diagonal,
                prior_precision_diagonal=design.prior_precision_diagonal,
                prior_precision_matrix=design.prior_precision_matrix,
                coupled_projector_row_blocks=coupled_blocks,
                rank=global_rank,
                rcond=float(config.projector_rcond),
                joint_design_matrix=global_design,
                joint_weight_diagonal=global_weight,
                joint_parameter_covariance=global_covariance,
                joint_row_bounds=tuple((item.start, item.stop) for item in row_slices),
            )
        )
    return models


def project_post_fit_residual(
    prefit_residual_seconds: np.ndarray,
    timing_model: TimingModelDesign,
) -> np.ndarray:
    return timing_model.projector @ np.asarray(prefit_residual_seconds, dtype=float)


def project_post_fit_component(
    component: list[Any],
    timing_models: list[TimingModelDesign],
) -> list[np.ndarray]:
    residual_arrays = [np.asarray(getattr(item, "residual_seconds", item), dtype=float) for item in component]
    if len(residual_arrays) != len(timing_models):
        raise ValueError("component and timing_models must have the same length.")
    first = timing_models[0]
    if (
        first.joint_design_matrix is not None
        and first.joint_weight_diagonal is not None
        and first.joint_parameter_covariance is not None
        and len(first.joint_row_bounds) == len(timing_models)
    ):
        concatenated = np.concatenate(residual_arrays)
        weighted = first.joint_weight_diagonal * concatenated
        coefficients = first.joint_parameter_covariance @ (first.joint_design_matrix.T @ weighted)
        projected = concatenated - first.joint_design_matrix @ coefficients
        return [projected[start:stop] for start, stop in first.joint_row_bounds]
    coupled = all(len(model.coupled_projector_row_blocks) == len(timing_models) for model in timing_models)
    if not coupled:
        return [project_post_fit_residual(values, model) for values, model in zip(residual_arrays, timing_models, strict=True)]
    return [
        sum(block @ residual_arrays[j] for j, block in enumerate(model.coupled_projector_row_blocks))
        for model in timing_models
    ]
