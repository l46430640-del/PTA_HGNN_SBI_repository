from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from .config import PrototypeConfig, PulsarConfig, ResidualBasisConfig
from .grid import unit_vector_from_lonlat
from .types import ObservationSchedule, PulsarMetadata, ResidualFourierBasis

_DAY_TO_SECONDS = 86400.0
_KPC_TO_METERS = 3.085677581491367e19
_SPEED_OF_LIGHT_M_S = 299792458.0
_KPC_TO_LIGHT_TRAVEL_SECONDS = _KPC_TO_METERS / _SPEED_OF_LIGHT_M_S
_TROPICAL_YEAR_DAYS = 365.25


@lru_cache(maxsize=4)
def _load_real_history_library(path: str) -> dict[str, Any]:
    if not str(path).strip():
        return {}
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    templates = payload.get("templates_by_pulsar", {})
    if not isinstance(templates, dict) or not templates:
        raise ValueError("real_history_library_path does not contain any templates_by_pulsar entries.")
    return payload


def _schedule_from_real_history_template(
    pulsar: PulsarMetadata,
    config: PrototypeConfig,
    template: dict[str, Any],
    rng: np.random.Generator,
) -> ObservationSchedule:
    observation = config.observation
    normalized_toa = np.asarray(template["normalized_toa_mjd"], dtype=float)
    observing_frequency_mhz = np.asarray(template["observing_frequency_mhz"], dtype=float)
    nominal_band_center_mhz = np.asarray(template.get("nominal_band_center_mhz", template["observing_frequency_mhz"]), dtype=float)
    if normalized_toa.size == 0:
        raise ValueError(f"Real history template for {pulsar.name} is empty.")
    span_days = float(observation.end_mjd - observation.start_mjd)
    toa_mjd = float(observation.start_mjd) + np.clip(normalized_toa, 0.0, 1.0) * span_days
    order = np.argsort(toa_mjd, kind="mergesort")
    toa_mjd = np.asarray(toa_mjd[order], dtype=float)
    observing_frequency_mhz = np.asarray(observing_frequency_mhz[order], dtype=float)
    nominal_band_center_mhz = np.asarray(nominal_band_center_mhz[order], dtype=float)
    if "valid_probabilities" in template:
        valid_probabilities = np.clip(np.asarray(template["valid_probabilities"], dtype=float)[order], 0.0, 1.0)
        toa_valid_mask = rng.random(valid_probabilities.size) < valid_probabilities
        min_observations = int(config.observation.min_observations)
        if int(np.sum(toa_valid_mask)) < min_observations:
            order_valid = np.argsort(-(valid_probabilities + rng.random(valid_probabilities.size) * 1.0e-6), kind="mergesort")
            toa_valid_mask[:] = False
            toa_valid_mask[np.asarray(order_valid[:min(min_observations, valid_probabilities.size)], dtype=int)] = True
    else:
        toa_valid_mask = np.ones(toa_mjd.size, dtype=bool)
    toa_seconds = toa_mjd * _DAY_TO_SECONDS
    unique_epochs = np.unique(np.round(toa_mjd, decimals=4))
    epoch_diffs = np.diff(unique_epochs) if unique_epochs.size > 1 else np.asarray([], dtype=float)
    mean_cadence_days = float(np.mean(epoch_diffs)) if epoch_diffs.size > 0 else 0.0
    return ObservationSchedule(
        pulsar_name=pulsar.name,
        toa_mjd=toa_mjd,
        toa_seconds=toa_seconds,
        observing_frequency_mhz=observing_frequency_mhz,
        toa_valid_mask=np.asarray(toa_valid_mask, dtype=bool),
        nominal_band_center_mhz=nominal_band_center_mhz,
        nominal_band_count=int(np.unique(np.round(nominal_band_center_mhz, decimals=6)).size),
        span_days=float(toa_mjd[-1] - toa_mjd[0]) if toa_mjd.size > 1 else 0.0,
        mean_cadence_days=mean_cadence_days,
        target_mean_cadence_days=mean_cadence_days,
        cadence_jitter_fraction=0.0,
        seasonal_gap_start_day=0.0,
        seasonal_gap_duration_days=0.0,
        min_observations=int(observation.min_observations),
    )


def _distance_kpc_for_pulsar(
    pulsar: PulsarConfig,
    config: PrototypeConfig,
    rng: np.random.Generator,
) -> float:
    if pulsar.distance_kpc is not None:
        return float(pulsar.distance_kpc)
    return float(
        rng.uniform(
            config.pulsar_distance.min_kpc,
            config.pulsar_distance.max_kpc,
        )
    )


def build_pulsar_metadata(
    pulsars: list[PulsarConfig],
    config: PrototypeConfig,
    rng: np.random.Generator,
) -> list[PulsarMetadata]:
    lon_deg = np.asarray([pulsar.lon_deg for pulsar in pulsars], dtype=float)
    lat_deg = np.asarray([pulsar.lat_deg for pulsar in pulsars], dtype=float)
    directions = unit_vector_from_lonlat(lon_deg, lat_deg)

    metadata: list[PulsarMetadata] = []
    for index, pulsar in enumerate(pulsars):
        distance_kpc = _distance_kpc_for_pulsar(pulsar, config, rng)
        metadata.append(
            PulsarMetadata(
                name=pulsar.name,
                lon_deg=float(pulsar.lon_deg),
                lat_deg=float(pulsar.lat_deg),
                direction_unit_vector=directions[index],
                distance_kpc=distance_kpc,
                distance_seconds=distance_kpc * _KPC_TO_LIGHT_TRAVEL_SECONDS,
                index=index,
            )
        )
    return metadata


def _gap_phase_days(mjd: float, start_mjd: float) -> float:
    return float((mjd - start_mjd) % _TROPICAL_YEAR_DAYS)


def _in_seasonal_gap(
    mjd: float,
    start_mjd: float,
    gap_start_day: float,
    gap_duration_days: float,
) -> bool:
    if gap_duration_days <= 0.0:
        return False
    phase = _gap_phase_days(mjd, start_mjd)
    gap_end = gap_start_day + gap_duration_days
    if gap_end <= _TROPICAL_YEAR_DAYS:
        return bool(gap_start_day <= phase < gap_end)
    wrapped_end = gap_end - _TROPICAL_YEAR_DAYS
    return bool(phase >= gap_start_day or phase < wrapped_end)


def _advance_past_gap(
    mjd: float,
    start_mjd: float,
    gap_start_day: float,
    gap_duration_days: float,
) -> float:
    if gap_duration_days <= 0.0:
        return mjd
    phase = _gap_phase_days(mjd, start_mjd)
    gap_end = gap_start_day + gap_duration_days
    if gap_end <= _TROPICAL_YEAR_DAYS:
        if gap_start_day <= phase < gap_end:
            return mjd + (gap_end - phase)
        return mjd
    wrapped_end = gap_end - _TROPICAL_YEAR_DAYS
    if phase >= gap_start_day:
        return mjd + (_TROPICAL_YEAR_DAYS - phase + wrapped_end)
    if phase < wrapped_end:
        return mjd + (wrapped_end - phase)
    return mjd


def _effective_cadence_days(span_days: float, mean_cadence_days: float, min_observations: int) -> float:
    min_required_cadence = span_days / max(min_observations - 1, 1)
    return float(min(mean_cadence_days, min_required_cadence))


def _sample_observing_frequencies_mhz(
    centers_mhz: np.ndarray,
    config: PrototypeConfig,
    rng: np.random.Generator,
) -> np.ndarray:
    chosen = np.asarray(centers_mhz, dtype=float).copy()
    width_fraction = float(config.observation.radio_band_width_fraction)
    if width_fraction > 0.0:
        chosen = chosen * np.exp(rng.normal(0.0, width_fraction, size=chosen.size))
    return np.clip(chosen, 100.0, None)


def _expand_multiband_toas(
    base_toa_mjd: np.ndarray,
    config: PrototypeConfig,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    centers = np.asarray(config.observation.radio_band_centers_mhz, dtype=float)
    max_bands = int(min(max(config.observation.max_bands_per_epoch, 1), centers.size))
    offset_days = float(config.observation.interband_offset_days)
    epoch_fraction = float(config.observation.multi_band_epoch_fraction)

    expanded_times: list[float] = []
    expanded_centers: list[float] = []
    for epoch_mjd in np.asarray(base_toa_mjd, dtype=float):
        n_bands = 1
        if centers.size > 1 and max_bands > 1 and rng.random() < epoch_fraction:
            n_bands = int(rng.integers(2, max_bands + 1))
        chosen_indices = rng.choice(centers.size, size=n_bands, replace=False)
        chosen_centers = np.asarray(centers[chosen_indices], dtype=float)
        if n_bands == 1 or offset_days <= 0.0:
            offsets = np.zeros(n_bands, dtype=float)
        else:
            offsets = rng.normal(0.0, 0.35 * offset_days, size=n_bands)
            offsets = np.clip(offsets, -offset_days, offset_days)
            offsets -= float(np.mean(offsets))
        for offset, center in zip(offsets, chosen_centers, strict=True):
            shifted_mjd = float(
                np.clip(
                    epoch_mjd + float(offset),
                    config.observation.start_mjd,
                    config.observation.end_mjd,
                )
            )
            expanded_times.append(shifted_mjd)
            expanded_centers.append(float(center))

    order = np.argsort(np.asarray(expanded_times, dtype=float), kind="mergesort")
    toa_mjd = np.asarray(expanded_times, dtype=float)[order]
    base_centers = np.asarray(expanded_centers, dtype=float)[order]
    observing_frequency_mhz = _sample_observing_frequencies_mhz(base_centers, config, rng)
    return toa_mjd, observing_frequency_mhz, base_centers


def _subsample_indices(
    n_items: int,
    *,
    keep_probability: float,
    min_keep: int,
    rng: np.random.Generator,
) -> np.ndarray:
    if n_items <= min_keep or keep_probability >= 1.0:
        return np.arange(n_items, dtype=int)
    keep_mask = rng.random(n_items) < float(keep_probability)
    kept = np.flatnonzero(keep_mask)
    if kept.size < int(min_keep):
        all_indices = np.arange(n_items, dtype=int)
        missing = np.setdiff1d(all_indices, kept, assume_unique=False)
        rng.shuffle(missing)
        kept = np.sort(np.concatenate([kept, missing[: int(min_keep - kept.size)]]))
    return np.asarray(kept, dtype=int)


def _apply_epoch_keep_probability(
    epoch_mjd: np.ndarray,
    config: PrototypeConfig,
    rng: np.random.Generator,
) -> np.ndarray:
    kept = _subsample_indices(
        int(epoch_mjd.size),
        keep_probability=float(config.observation.epoch_keep_probability),
        min_keep=int(config.observation.min_observations),
        rng=rng,
    )
    return np.asarray(epoch_mjd[kept], dtype=float)


def _apply_band_keep_probability(
    toa_mjd: np.ndarray,
    observing_frequency_mhz: np.ndarray,
    nominal_band_center_mhz: np.ndarray,
    config: PrototypeConfig,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    kept = _subsample_indices(
        int(toa_mjd.size),
        keep_probability=float(config.observation.band_keep_probability),
        min_keep=int(config.observation.min_observations),
        rng=rng,
    )
    return (
        np.asarray(toa_mjd[kept], dtype=float),
        np.asarray(observing_frequency_mhz[kept], dtype=float),
        np.asarray(nominal_band_center_mhz[kept], dtype=float),
    )


def _sample_keep_indices_from_probabilities(
    keep_probabilities: np.ndarray,
    *,
    min_keep: int,
    rng: np.random.Generator,
) -> np.ndarray:
    probabilities = np.clip(np.asarray(keep_probabilities, dtype=float), 1.0e-3, 1.0)
    keep_mask = rng.random(probabilities.size) < probabilities
    kept = np.flatnonzero(keep_mask)
    if kept.size >= int(min_keep):
        return np.asarray(kept, dtype=int)
    jitter = rng.random(probabilities.size) * 1.0e-6
    order = np.argsort(-(probabilities + jitter), kind="mergesort")
    return np.sort(np.asarray(order[: int(min_keep)], dtype=int))


def _sample_epoch_outage_profile(
    n_epochs: int,
    *,
    outage_rate: float,
    length_scale: float,
    history_persistence_strength: float,
    rng: np.random.Generator,
) -> np.ndarray:
    if n_epochs <= 0 or outage_rate <= 0.0:
        return np.zeros(max(n_epochs, 0), dtype=float)
    mean_block_len = max(1.0, float(length_scale))
    start_probability = min(1.0, float(outage_rate) / mean_block_len)
    outage = np.zeros(int(n_epochs), dtype=float)
    index = 0
    while index < int(n_epochs):
        if rng.random() < start_probability:
            block_length = max(1, int(round(1.0 + rng.exponential(max(mean_block_len - 1.0, 1.0e-6)))))
            severity = float(np.clip(rng.beta(2.0, 2.5), 0.15, 0.95))
            end = min(int(n_epochs), index + block_length)
            outage[index:end] = np.maximum(outage[index:end], severity)
            index = end
            continue
        index += 1
    if history_persistence_strength <= 0.0:
        return outage
    persistent = np.zeros_like(outage)
    state = 0.0
    for index, severity in enumerate(outage):
        state = float(np.clip(history_persistence_strength * state + severity, 0.0, 1.0))
        persistent[index] = state
    return np.maximum(outage, persistent)


def _band_keep_multipliers(
    nominal_band_center_mhz: np.ndarray,
    *,
    band_coupling_strength: float,
    rng: np.random.Generator,
) -> np.ndarray:
    centers = np.asarray(nominal_band_center_mhz, dtype=float)
    if centers.size == 0 or band_coupling_strength <= 0.0:
        return np.ones(centers.shape[0], dtype=float)
    unique_centers = np.unique(np.round(centers, decimals=6))
    if unique_centers.size <= 1:
        return np.ones(centers.shape[0], dtype=float)
    normalized_rank = np.linspace(-1.0, 1.0, unique_centers.size, dtype=float)
    preferred_location = float(np.clip(rng.normal(0.0, 0.35), -1.0, 1.0))
    penalties = np.abs(normalized_rank - preferred_location)
    if float(np.max(penalties)) > 0.0:
        penalties = penalties / float(np.max(penalties))
    multipliers = 1.0 - float(band_coupling_strength) * 0.45 * penalties
    lookup = {
        float(center): float(np.clip(multiplier, 0.35, 1.0))
        for center, multiplier in zip(unique_centers.tolist(), multipliers.tolist(), strict=True)
    }
    rounded_centers = np.round(centers, decimals=6)
    return np.asarray([lookup[float(center)] for center in rounded_centers.tolist()], dtype=float)


def _apply_structured_observation_realism(
    toa_mjd: np.ndarray,
    observing_frequency_mhz: np.ndarray,
    nominal_band_center_mhz: np.ndarray,
    *,
    pulsar: PulsarMetadata,
    config: PrototypeConfig,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    observation = config.observation
    if (
        observation.pulsar_quality_state_strength <= 0.0
        and observation.epoch_block_outage_rate <= 0.0
        and observation.band_coupling_strength <= 0.0
        and observation.history_persistence_strength <= 0.0
    ):
        return toa_mjd, observing_frequency_mhz, nominal_band_center_mhz

    toa_mjd = np.asarray(toa_mjd, dtype=float)
    observing_frequency_mhz = np.asarray(observing_frequency_mhz, dtype=float)
    nominal_band_center_mhz = np.asarray(nominal_band_center_mhz, dtype=float)
    if toa_mjd.size <= int(observation.min_observations):
        return toa_mjd, observing_frequency_mhz, nominal_band_center_mhz

    _, epoch_inverse = np.unique(toa_mjd, return_inverse=True)
    epoch_outage = _sample_epoch_outage_profile(
        int(np.max(epoch_inverse)) + 1,
        outage_rate=float(observation.epoch_block_outage_rate),
        length_scale=float(observation.epoch_block_length_scale),
        history_persistence_strength=float(observation.history_persistence_strength),
        rng=rng,
    )
    pulsar_quality_draw = float(rng.beta(2.2, 2.0))
    pulsar_keep_multiplier = float(
        np.clip(
            1.0 - 0.65 * float(observation.pulsar_quality_state_strength) * pulsar_quality_draw,
            0.20,
            1.0,
        )
    )
    band_multipliers = _band_keep_multipliers(
        nominal_band_center_mhz,
        band_coupling_strength=float(observation.band_coupling_strength),
        rng=rng,
    )
    epoch_keep_multipliers = np.clip(1.0 - 0.80 * epoch_outage[np.asarray(epoch_inverse, dtype=int)], 0.05, 1.0)
    if float(observation.band_coupling_strength) > 0.0:
        epoch_keep_multipliers = np.clip(
            epoch_keep_multipliers
            * (
                1.0
                - 0.35
                * float(observation.band_coupling_strength)
                * epoch_outage[np.asarray(epoch_inverse, dtype=int)]
            ),
            0.05,
            1.0,
        )
    keep_probabilities = np.clip(
        pulsar_keep_multiplier * epoch_keep_multipliers * band_multipliers,
        0.02,
        1.0,
    )
    kept = _sample_keep_indices_from_probabilities(
        keep_probabilities,
        min_keep=int(observation.min_observations),
        rng=rng,
    )
    return (
        np.asarray(toa_mjd[kept], dtype=float),
        np.asarray(observing_frequency_mhz[kept], dtype=float),
        np.asarray(nominal_band_center_mhz[kept], dtype=float),
    )


def _sample_shared_observation_history_context(
    config: PrototypeConfig,
    rng: np.random.Generator,
) -> dict[str, Any] | None:
    observation = config.observation
    if str(observation.real_history_library_path).strip():
        library = _load_real_history_library(str(observation.real_history_library_path))
        return {
            "real_templates_by_name": dict(library["templates_by_pulsar"]),
            "real_history_source": str(library.get("source", "unknown")),
        }
    if (
        observation.pulsar_quality_state_strength <= 0.0
        and observation.epoch_block_outage_rate <= 0.0
        and observation.band_coupling_strength <= 0.0
        and observation.history_persistence_strength <= 0.0
    ):
        return None
    span_days = float(observation.end_mjd - observation.start_mjd)
    mean_block_length = max(float(observation.epoch_block_length_scale) * max(float(observation.mean_cadence_days), 1.0), 1.0)
    expected_blocks = max(0.0, float(observation.epoch_block_outage_rate) * span_days / mean_block_length)
    n_blocks = int(rng.poisson(expected_blocks))
    windows: list[tuple[float, float, float]] = []
    for _ in range(n_blocks):
        block_length = max(1.0, float(rng.exponential(mean_block_length)))
        start = float(rng.uniform(observation.start_mjd, max(observation.start_mjd + 1.0, observation.end_mjd - block_length)))
        end = min(float(observation.end_mjd), start + block_length)
        severity = float(np.clip(rng.beta(2.0, 2.5), 0.1, 0.95))
        windows.append((start, end, severity))
    band_centers = np.asarray(observation.radio_band_centers_mhz, dtype=float)
    n_eras = 3 if span_days > 0.0 else 1
    era_edges = np.linspace(float(observation.start_mjd), float(observation.end_mjd), n_eras + 1, dtype=float)
    era_band_keep = np.ones((n_eras, band_centers.size), dtype=float)
    if band_centers.size > 0 and float(observation.band_coupling_strength) > 0.0:
        for era_index in range(n_eras):
            preferred_band = int(rng.integers(0, band_centers.size))
            for band_index in range(band_centers.size):
                distance = abs(band_index - preferred_band)
                penalty = float(observation.band_coupling_strength) * 0.25 * distance
                era_band_keep[era_index, band_index] = float(np.clip(1.0 - penalty, 0.45, 1.0))
            weakest_band = int(rng.integers(0, band_centers.size))
            era_band_keep[era_index, weakest_band] = float(
                np.clip(
                    era_band_keep[era_index, weakest_band] - 0.30 * float(observation.band_coupling_strength),
                    0.30,
                    1.0,
                )
            )
    return {
        "campaign_windows": windows,
        "era_edges_mjd": np.asarray(era_edges, dtype=float),
        "era_band_keep": np.asarray(era_band_keep, dtype=float),
    }


def _build_observation_history_valid_mask(
    toa_mjd: np.ndarray,
    nominal_band_center_mhz: np.ndarray,
    *,
    pulsar: PulsarMetadata,
    config: PrototypeConfig,
    rng: np.random.Generator,
    shared_context: dict[str, Any] | None,
) -> np.ndarray:
    observation = config.observation
    n_toas = int(np.asarray(toa_mjd, dtype=float).size)
    if n_toas == 0:
        return np.zeros(0, dtype=bool)
    if shared_context is None:
        return np.ones(n_toas, dtype=bool)

    band_centers = np.asarray(observation.radio_band_centers_mhz, dtype=float)
    rounded_centers = np.round(np.asarray(nominal_band_center_mhz, dtype=float), decimals=6)
    band_lookup = {
        float(np.round(center, decimals=6)): index
        for index, center in enumerate(band_centers.tolist())
    }
    band_indices = np.asarray([band_lookup.get(float(center), 0) for center in rounded_centers.tolist()], dtype=int)

    keep_probabilities = np.ones(n_toas, dtype=float)
    pulsar_quality_draw = float(rng.beta(2.2, 2.0))
    keep_probabilities *= float(
        np.clip(
            1.0 - 0.55 * float(observation.pulsar_quality_state_strength) * pulsar_quality_draw,
            0.35,
            1.0,
        )
    )

    campaign_windows = list(shared_context.get("campaign_windows", []))
    if campaign_windows:
        for start_mjd, end_mjd, severity in campaign_windows:
            in_window = (toa_mjd >= float(start_mjd)) & (toa_mjd <= float(end_mjd))
            if np.any(in_window):
                keep_probabilities[in_window] *= float(np.clip(1.0 - 0.80 * float(severity), 0.10, 1.0))

    era_edges = np.asarray(shared_context.get("era_edges_mjd", np.asarray([observation.start_mjd, observation.end_mjd], dtype=float)), dtype=float)
    era_band_keep = np.asarray(
        shared_context.get("era_band_keep", np.ones((max(era_edges.size - 1, 1), max(band_centers.size, 1)), dtype=float)),
        dtype=float,
    )
    era_indices = np.clip(np.digitize(np.asarray(toa_mjd, dtype=float), era_edges[1:-1], right=False), 0, era_band_keep.shape[0] - 1)
    keep_probabilities *= era_band_keep[era_indices, np.clip(band_indices, 0, era_band_keep.shape[1] - 1)]

    order = np.argsort(np.asarray(toa_mjd, dtype=float), kind="mergesort")
    valid_mask = np.ones(n_toas, dtype=bool)
    persistence = float(observation.history_persistence_strength)
    previous_invalid = False
    for ordered_index in order.tolist():
        keep_probability = float(np.clip(keep_probabilities[ordered_index], 0.02, 1.0))
        if previous_invalid:
            keep_probability = float(np.clip(keep_probability - 0.35 * persistence, 0.02, 1.0))
        keep = bool(rng.random() < keep_probability)
        valid_mask[ordered_index] = keep
        previous_invalid = not keep

    if int(np.sum(valid_mask)) < int(observation.min_observations):
        keep_order = np.argsort(-(keep_probabilities + rng.random(n_toas) * 1.0e-6), kind="mergesort")
        valid_mask[:] = False
        valid_mask[np.asarray(keep_order[: int(observation.min_observations)], dtype=int)] = True
    return np.asarray(valid_mask, dtype=bool)


def _draw_observation_hyperparameters(
    config: PrototypeConfig,
    rng: np.random.Generator,
) -> tuple[float, float, float, float, int]:
    observation = config.observation
    heterogeneity = config.array_heterogeneity
    if not heterogeneity.enabled:
        return (
            float(observation.mean_cadence_days),
            float(observation.cadence_jitter_fraction),
            float(observation.seasonal_gap_start_day),
            float(observation.seasonal_gap_duration_days),
            int(observation.min_observations),
        )

    cadence_multiplier = math.exp(
        float(rng.normal(0.0, heterogeneity.cadence_fractional_scatter))
    )
    mean_cadence_days = max(0.5, float(observation.mean_cadence_days) * cadence_multiplier)
    cadence_jitter_fraction = float(
        np.clip(
            observation.cadence_jitter_fraction + rng.normal(0.0, heterogeneity.cadence_jitter_scatter),
            0.0,
            1.5,
        )
    )
    seasonal_gap_start_day = float(
        (observation.seasonal_gap_start_day + rng.normal(0.0, heterogeneity.seasonal_gap_start_scatter_days))
        % _TROPICAL_YEAR_DAYS
    )
    seasonal_gap_duration_days = float(
        np.clip(
            observation.seasonal_gap_duration_days
            + rng.normal(0.0, heterogeneity.seasonal_gap_duration_scatter_days),
            0.0,
            _TROPICAL_YEAR_DAYS - 1.0e-6,
        )
    )
    return (
        mean_cadence_days,
        cadence_jitter_fraction,
        seasonal_gap_start_day,
        seasonal_gap_duration_days,
        int(observation.min_observations),
    )


def generate_observation_schedule(
    pulsar: PulsarMetadata,
    config: PrototypeConfig,
    rng: np.random.Generator,
    *,
    shared_history_context: dict[str, Any] | None = None,
) -> ObservationSchedule:
    observation = config.observation
    if shared_history_context is not None and "real_templates_by_name" in shared_history_context:
        templates = dict(shared_history_context["real_templates_by_name"])
        if pulsar.name in templates:
            return _schedule_from_real_history_template(pulsar, config, templates[pulsar.name], rng)
        fallback_name = sorted(templates)[pulsar.index % len(templates)]
        return _schedule_from_real_history_template(pulsar, config, templates[fallback_name], rng)
    span_days = observation.end_mjd - observation.start_mjd
    (
        target_mean_cadence_days,
        cadence_jitter_fraction,
        seasonal_gap_start_day,
        seasonal_gap_duration_days,
        min_observations,
    ) = _draw_observation_hyperparameters(config, rng)
    cadence_days = _effective_cadence_days(span_days, target_mean_cadence_days, min_observations)
    jitter_scale = cadence_days * cadence_jitter_fraction

    times_mjd: list[float] = []
    current_mjd = observation.start_mjd + float(rng.uniform(0.0, cadence_days))

    while current_mjd <= observation.end_mjd:
        current_mjd = _advance_past_gap(
            current_mjd,
            observation.start_mjd,
            seasonal_gap_start_day,
            seasonal_gap_duration_days,
        )
        if current_mjd > observation.end_mjd:
            break
        if not _in_seasonal_gap(
            current_mjd,
            observation.start_mjd,
            seasonal_gap_start_day,
            seasonal_gap_duration_days,
        ):
            times_mjd.append(current_mjd)
        step = cadence_days + float(rng.normal(0.0, jitter_scale))
        step = float(np.clip(step, 0.2 * cadence_days, 5.0 * cadence_days))
        current_mjd += step

    if len(times_mjd) < min_observations:
        supplemental = np.linspace(
            observation.start_mjd,
            observation.end_mjd,
            min_observations,
            dtype=float,
        )
        kept = [
            time
            for time in supplemental
            if not _in_seasonal_gap(
                float(time),
                observation.start_mjd,
                seasonal_gap_start_day,
                seasonal_gap_duration_days,
            )
        ]
        if len(kept) < min_observations:
            kept = [
                _advance_past_gap(
                    float(time),
                    observation.start_mjd,
                    seasonal_gap_start_day,
                    seasonal_gap_duration_days,
                )
                for time in supplemental
            ]
        times_mjd.extend(kept)

    epoch_mjd = np.unique(np.asarray(times_mjd, dtype=float))
    epoch_mjd.sort()
    epoch_mjd = epoch_mjd[epoch_mjd <= observation.end_mjd]
    if epoch_mjd.size < min_observations:
        raise RuntimeError(
            f"Failed to generate the minimum number of observations for pulsar {pulsar.name}."
        )
    epoch_mjd = _apply_epoch_keep_probability(epoch_mjd, config, rng)
    toa_mjd, observing_frequency_mhz, nominal_band_center_mhz = _expand_multiband_toas(epoch_mjd, config, rng)
    toa_mjd, observing_frequency_mhz, nominal_band_center_mhz = _apply_band_keep_probability(
        toa_mjd,
        observing_frequency_mhz,
        nominal_band_center_mhz,
        config,
        rng,
    )
    toa_seconds = toa_mjd * _DAY_TO_SECONDS
    toa_valid_mask = _build_observation_history_valid_mask(
        toa_mjd,
        nominal_band_center_mhz,
        pulsar=pulsar,
        config=config,
        rng=rng,
        shared_context=shared_history_context,
    )
    if toa_mjd.size > 1:
        mean_cadence_days = float(np.mean(np.diff(toa_mjd)))
    else:
        mean_cadence_days = float("nan")
    return ObservationSchedule(
        pulsar_name=pulsar.name,
        toa_mjd=toa_mjd,
        toa_seconds=toa_seconds,
        observing_frequency_mhz=observing_frequency_mhz,
        toa_valid_mask=toa_valid_mask,
        nominal_band_center_mhz=nominal_band_center_mhz,
        nominal_band_count=int(np.unique(np.round(nominal_band_center_mhz, decimals=6)).size),
        span_days=float(toa_mjd[-1] - toa_mjd[0]),
        mean_cadence_days=mean_cadence_days,
        target_mean_cadence_days=float(target_mean_cadence_days),
        cadence_jitter_fraction=float(cadence_jitter_fraction),
        seasonal_gap_start_day=float(seasonal_gap_start_day),
        seasonal_gap_duration_days=float(seasonal_gap_duration_days),
        min_observations=min_observations,
    )


def build_observation_schedules(
    pulsars: list[PulsarMetadata],
    config: PrototypeConfig,
    rng: np.random.Generator,
) -> list[ObservationSchedule]:
    shared_history_context = _sample_shared_observation_history_context(config, rng)
    return [
        generate_observation_schedule(
            pulsar,
            config,
            rng,
            shared_history_context=shared_history_context,
        )
        for pulsar in pulsars
    ]


def residual_basis_frequencies_hz(
    schedule: ObservationSchedule,
    residual_basis: ResidualBasisConfig,
) -> np.ndarray:
    if residual_basis.f_min_hz is not None and residual_basis.f_max_hz is not None:
        return np.linspace(
            residual_basis.f_min_hz,
            residual_basis.f_max_hz,
            residual_basis.n_frequencies,
            dtype=float,
        )

    span_seconds = max(float(schedule.span_days) * _DAY_TO_SECONDS, _DAY_TO_SECONDS)
    harmonics = np.arange(1, residual_basis.n_frequencies + 1, dtype=float)
    return harmonics / span_seconds


def build_residual_fourier_basis(
    schedule: ObservationSchedule,
    residual_basis: ResidualBasisConfig,
) -> ResidualFourierBasis:
    frequencies_hz = residual_basis_frequencies_hz(schedule, residual_basis)
    angular_frequencies = 2.0 * math.pi * frequencies_hz
    reference_time_seconds = float(np.mean(schedule.toa_seconds))
    time_offsets_seconds = schedule.toa_seconds - reference_time_seconds
    phase = time_offsets_seconds[:, None] * angular_frequencies[None, :]

    # Columns are dimensionless sin/cos functions evaluated at TOA offsets in seconds.
    # Linear coefficients multiplying these columns therefore carry residual units of seconds.
    design_matrix = np.concatenate([np.sin(phase), np.cos(phase)], axis=1)
    return ResidualFourierBasis(
        pulsar_name=schedule.pulsar_name,
        frequencies_hz=frequencies_hz,
        angular_frequencies_rad_s=angular_frequencies,
        reference_time_seconds=reference_time_seconds,
        time_offsets_seconds=time_offsets_seconds,
        design_matrix=design_matrix,
        normalization="dimensionless trig columns; Fourier coefficients have residual units of seconds",
        time_unit="seconds",
        coefficient_order="sin(f_1..f_N), cos(f_1..f_N)",
    )


def build_residual_fourier_bases(
    schedules: list[ObservationSchedule],
    residual_basis: ResidualBasisConfig,
) -> list[ResidualFourierBasis]:
    return [build_residual_fourier_basis(schedule, residual_basis) for schedule in schedules]
