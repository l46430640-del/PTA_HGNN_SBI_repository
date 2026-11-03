from __future__ import annotations

import numpy as np

from pta_sbi_hgnn.splitter import split_foreground_background



def test_split_is_mutually_exclusive_and_conserves_total_contribution():
    local_expected = np.array(
        [
            [
                [[1.0, 2.0], [3.0, 4.0]],
                [[0.5, 0.5], [0.1, 0.2]],
            ]
        ]
    )
    source_power = np.array([[[0.001, 0.01], [0.02, 0.0005]]])
    source_power_squared = np.square(source_power)
    split = split_foreground_background(
        local_expected,
        source_power,
        source_power_squared,
        foreground_threshold=0.2,
        effective_source_count_threshold=2.0,
    )

    assert np.all(~(split.foreground_mask & split.background_mask))
    assert np.all(split.foreground_mask | split.background_mask)

    total = np.sum(local_expected * source_power[..., None], axis=(1, 2, 3))
    np.testing.assert_allclose(
        split.foreground_total + split.background_total,
        total,
        rtol=1.0e-12,
        atol=1.0e-12,
    )

    expected_background_power_map = np.sum(
        local_expected * source_power_squared[..., None] * split.background_mask,
        axis=(1, 2),
    )
    expected_background_fourth_moment_map = np.sum(
        local_expected * np.square(source_power_squared)[..., None] * split.background_mask,
        axis=(1, 2),
    )
    np.testing.assert_allclose(split.background_power_map, expected_background_power_map)
    np.testing.assert_allclose(split.background_fourth_moment_map, expected_background_fourth_moment_map)
    np.testing.assert_allclose(split.background_power_total, np.sum(expected_background_power_map, axis=1))



def test_high_frequency_bins_are_more_foreground_dominated():
    local_expected = np.ones((2, 1, 4, 1), dtype=float)
    local_expected[1] *= 0.05
    source_power = np.array([[[1.0, 1.0, 1.0, 1.0]], [[6.0, 12.0, 0.5, 0.5]]])
    source_power_squared = np.square(source_power)

    split = split_foreground_background(
        local_expected,
        source_power,
        source_power_squared,
        foreground_threshold=0.35,
        effective_source_count_threshold=1.5,
        background_power_retention_threshold=0.1,
    )

    assert split.foreground_fraction[1, 0] > split.foreground_fraction[0, 0]
    assert split.effective_source_count_background[1, 0] <= split.effective_source_count_background[0, 0]



def test_split_preserves_nonzero_background_budget_while_resolving_dominant_sources():
    local_expected = np.ones((1, 1, 6, 4), dtype=float)
    local_expected[..., 0] *= 5.0
    source_power = np.array([[[4.0, 1.4, 1.0, 0.8, 0.7, 0.6]]], dtype=float)
    source_power_squared = np.square(source_power)

    split = split_foreground_background(
        local_expected,
        source_power,
        source_power_squared,
        foreground_threshold=0.12,
        effective_source_count_threshold=2.0,
        background_power_retention_threshold=0.25,
    )

    total_second = split.diagnostics["second_contribution_total_map"]
    background_fraction_total = split.diagnostics["background_power_fraction_total"]

    assert np.any(split.foreground_mask)
    assert np.any(split.background_mask)
    assert np.all(split.background_power_map > 0.0)
    assert np.any(split.background_power_map < total_second)
    assert np.all(background_fraction_total >= 0.25 - 1.0e-12)
    assert np.all(background_fraction_total < 1.0)



def test_split_stops_before_draining_background_when_global_thresholds_are_unreachable():
    local_expected = np.ones((1, 1, 10, 1), dtype=float)
    source_power = np.array([[[2.8, 2.1, 1.7, 1.4, 1.2, 1.0, 0.9, 0.8, 0.7, 0.6]]], dtype=float)
    source_power_squared = np.square(source_power)

    split = split_foreground_background(
        local_expected,
        source_power,
        source_power_squared,
        foreground_threshold=8.0e-3,
        effective_source_count_threshold=2.0,
        background_power_retention_threshold=0.1,
    )

    background_fraction_total = float(split.diagnostics["background_power_fraction_total"][0])

    assert np.any(split.foreground_mask)
    assert np.any(split.background_mask)
    assert background_fraction_total >= 0.1 - 1.0e-12
    assert float(np.sum(split.background_power_total)) > 0.0
    assert float(split.diagnostics["frequency_background_dominant_fraction"][0]) > 8.0e-3
