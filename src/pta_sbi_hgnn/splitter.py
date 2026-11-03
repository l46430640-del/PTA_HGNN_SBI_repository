from __future__ import annotations

import numpy as np

from .types import SplitResult


_BACKGROUND_EPS = np.finfo(float).tiny



def _safe_ratio(numerator: float, denominator: float) -> float:
    if denominator <= 0.0:
        return 0.0
    return float(numerator / denominator)



def _effective_source_count(second_total: float, fourth_total: float) -> float:
    if second_total <= 0.0 or fourth_total <= 0.0:
        return 0.0
    return float(second_total**2 / fourth_total)



def _dominant_fraction(second_contribution: np.ndarray, second_total: float) -> float:
    if second_total <= 0.0 or second_contribution.size == 0:
        return 0.0
    return float(np.max(second_contribution) / second_total)



def split_foreground_background(
    local_expected: np.ndarray,
    source_power: np.ndarray,
    source_power_squared: np.ndarray,
    foreground_threshold: float,
    effective_source_count_threshold: float,
    background_power_retention_threshold: float = 0.25,
) -> SplitResult:
    mean_contribution = local_expected * source_power[..., None]
    second_contribution = local_expected * source_power_squared[..., None]
    fourth_contribution = local_expected * np.square(source_power_squared)[..., None]

    foreground_mask = np.zeros_like(local_expected, dtype=bool)
    background_mask = np.ones_like(local_expected, dtype=bool)

    n_frequencies, n_redshift, n_masses, n_pixels = local_expected.shape
    effective_source_count_total = np.zeros((n_frequencies, n_pixels), dtype=float)
    effective_source_count_background = np.zeros((n_frequencies, n_pixels), dtype=float)
    dominant_fraction = np.zeros((n_frequencies, n_pixels), dtype=float)
    foreground_fraction = np.zeros((n_frequencies, n_pixels), dtype=float)
    background_power_fraction = np.ones((n_frequencies, n_pixels), dtype=float)
    frequency_background_power_fraction = np.ones(n_frequencies, dtype=float)
    frequency_background_effective_source_count = np.zeros(n_frequencies, dtype=float)
    frequency_background_dominant_fraction = np.zeros(n_frequencies, dtype=float)

    component_pixel_index = np.broadcast_to(
        np.arange(n_pixels, dtype=int)[None, None, :],
        (n_redshift, n_masses, n_pixels),
    ).reshape(-1)

    for freq_index in range(n_frequencies):
        flat_second = second_contribution[freq_index].reshape(-1)
        flat_fourth = fourth_contribution[freq_index].reshape(-1)
        keep_background = np.ones(flat_second.size, dtype=bool)

        pixel_second_total = np.sum(second_contribution[freq_index], axis=(0, 1))
        pixel_fourth_total = np.sum(fourth_contribution[freq_index], axis=(0, 1))
        effective_source_count_total[freq_index] = np.asarray(
            [
                _effective_source_count(float(second), float(fourth))
                for second, fourth in zip(pixel_second_total, pixel_fourth_total, strict=True)
            ],
            dtype=float,
        )

        frequency_second_total = float(np.sum(flat_second))
        frequency_fourth_total = float(np.sum(flat_fourth))
        frequency_background_second = frequency_second_total
        frequency_background_fourth = frequency_fourth_total

        ordering = np.argsort(flat_second)[::-1]
        for flat_index in ordering:
            if frequency_background_second <= 0.0:
                break
            if not keep_background[flat_index]:
                continue

            pixel_index = int(component_pixel_index[flat_index])
            pixel_selector = component_pixel_index == pixel_index
            pixel_background_selector = keep_background & pixel_selector
            current_pixel_second = float(np.sum(flat_second[pixel_background_selector]))
            current_pixel_fourth = float(np.sum(flat_fourth[pixel_background_selector]))
            remaining_second = flat_second[pixel_background_selector]
            current_pixel_dom = _dominant_fraction(remaining_second, current_pixel_second)
            current_pixel_neff = _effective_source_count(current_pixel_second, current_pixel_fourth)
            if (
                current_pixel_neff >= effective_source_count_threshold
                and current_pixel_dom <= foreground_threshold
            ):
                continue

            candidate_second = float(flat_second[flat_index])
            candidate_fourth = float(flat_fourth[flat_index])
            proposed_frequency_background_second = frequency_background_second - candidate_second
            proposed_frequency_background_fourth = frequency_background_fourth - candidate_fourth
            if proposed_frequency_background_second <= 0.0:
                continue
            proposed_frequency_fraction = _safe_ratio(
                proposed_frequency_background_second,
                frequency_second_total,
            )
            if proposed_frequency_fraction < background_power_retention_threshold:
                continue

            proposed_pixel_second = current_pixel_second - candidate_second
            proposed_pixel_fourth = current_pixel_fourth - candidate_fourth
            if proposed_pixel_second <= 0.0:
                continue
            source_to_background_ratio = _safe_ratio(candidate_second, proposed_pixel_second)
            if source_to_background_ratio <= foreground_threshold:
                continue

            keep_background[flat_index] = False
            frequency_background_second = proposed_frequency_background_second
            frequency_background_fourth = max(proposed_frequency_background_fourth, 0.0)

        pixel_background = keep_background.reshape(n_redshift, n_masses, n_pixels)
        background_mask[freq_index] = pixel_background
        foreground_mask[freq_index] = ~pixel_background

        remaining_frequency_second = flat_second[keep_background]
        frequency_background_power_fraction[freq_index] = _safe_ratio(
            frequency_background_second,
            frequency_second_total,
        )
        frequency_background_effective_source_count[freq_index] = _effective_source_count(
            frequency_background_second,
            frequency_background_fourth,
        )
        frequency_background_dominant_fraction[freq_index] = _dominant_fraction(
            remaining_frequency_second,
            frequency_background_second,
        )

        for pixel_index in range(n_pixels):
            pixel_selector = component_pixel_index == pixel_index
            pixel_background_selector = keep_background & pixel_selector
            background_second = float(np.sum(flat_second[pixel_background_selector]))
            background_fourth = float(np.sum(flat_fourth[pixel_background_selector]))
            remaining_second = flat_second[pixel_background_selector]
            effective_source_count_background[freq_index, pixel_index] = _effective_source_count(
                background_second,
                background_fourth,
            )
            dominant_fraction[freq_index, pixel_index] = _dominant_fraction(
                remaining_second,
                background_second,
            )
            background_power_fraction[freq_index, pixel_index] = _safe_ratio(
                background_second,
                float(pixel_second_total[pixel_index]),
            )

            pixel_mean_total = float(np.sum(mean_contribution[freq_index, :, :, pixel_index]))
            pixel_mean_foreground = float(
                np.sum(mean_contribution[freq_index, :, :, pixel_index] * (~pixel_background[:, :, pixel_index]))
            )
            if pixel_mean_total > 0.0:
                foreground_fraction[freq_index, pixel_index] = pixel_mean_foreground / pixel_mean_total

    foreground_mean_map = np.sum(mean_contribution * foreground_mask, axis=(1, 2))
    background_mean_map = np.sum(mean_contribution * background_mask, axis=(1, 2))
    background_power_map = np.sum(second_contribution * background_mask, axis=(1, 2))
    background_fourth_moment_map = np.sum(fourth_contribution * background_mask, axis=(1, 2))
    foreground_total = np.sum(foreground_mean_map, axis=1)
    background_total = np.sum(background_mean_map, axis=1)
    background_power_total = np.sum(background_power_map, axis=1)

    diagnostics = {
        "mean_contribution_total_map": np.sum(mean_contribution, axis=(1, 2)),
        "second_contribution_total_map": np.sum(second_contribution, axis=(1, 2)),
        "fourth_contribution_total_map": np.sum(fourth_contribution, axis=(1, 2)),
        "background_power_map": background_power_map,
        "background_fourth_moment_map": background_fourth_moment_map,
        "background_power_fraction_map": background_power_fraction,
        "background_power_fraction_total": frequency_background_power_fraction,
        "frequency_background_effective_source_count": frequency_background_effective_source_count,
        "frequency_background_dominant_fraction": frequency_background_dominant_fraction,
        "foreground_cell_count": np.sum(foreground_mask, axis=(1, 2)),
        "background_cell_count": np.sum(background_mask, axis=(1, 2)),
    }
    return SplitResult(
        foreground_mask=foreground_mask,
        background_mask=background_mask,
        foreground_mean_map=foreground_mean_map,
        background_mean_map=background_mean_map,
        background_power_map=background_power_map,
        background_power_total=background_power_total,
        background_fourth_moment_map=background_fourth_moment_map,
        foreground_total=foreground_total,
        background_total=background_total,
        effective_source_count_total=effective_source_count_total,
        effective_source_count_background=effective_source_count_background,
        dominant_fraction=dominant_fraction,
        foreground_fraction=foreground_fraction,
        diagnostics=diagnostics,
    )
