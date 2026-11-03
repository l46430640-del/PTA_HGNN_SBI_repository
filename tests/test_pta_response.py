from __future__ import annotations

from dataclasses import replace

import numpy as np

from pta_sbi_hgnn.config import SkyConfig
from pta_sbi_hgnn.grid import build_grids, unit_vector_from_lonlat
from pta_sbi_hgnn.pta_response import (
    anisotropy_response_diagnostics,
    dual_polarization_response,
    isotropic_hd_diagnostic,
    observable_directional_mode_summary,
    observable_directional_mode_summary_from_pairs,
    project_background_map,
)



def test_isotropic_background_matches_hellings_downs_reasonably_well(small_config):
    config = replace(small_config, sky=SkyConfig(nside=8, use_healpy_if_available=False))
    grids = build_grids(config)
    pulsar_dirs = unit_vector_from_lonlat(
        np.array([0.0, 75.0, 150.0, 240.0]),
        np.array([20.0, -10.0, 35.0, -25.0]),
    )
    background_map = np.ones((2, grids.sky.sky_dirs.shape[0]), dtype=float)

    auto_response, cross_power = project_background_map(background_map, pulsar_dirs, grids.sky.sky_dirs)
    hd = isotropic_hd_diagnostic(pulsar_dirs, grids.sky.sky_dirs)

    assert auto_response.shape == (2, 4)
    assert cross_power.shape == (2, 4, 4)
    np.testing.assert_allclose(cross_power, np.swapaxes(cross_power, 1, 2), atol=1.0e-12)
    assert hd["offdiag_correlation"][0] > 0.95
    assert hd["offdiag_rms_fractional_residual"][0] < 0.3


def test_pixel_integrated_background_does_not_receive_a_second_area_factor(small_config):
    pulsar_dirs = unit_vector_from_lonlat(
        np.array([0.0, 80.0, 170.0, 260.0]),
        np.array([20.0, -15.0, 30.0, -25.0]),
    )
    amplitudes = []
    for nside in (4, 8):
        config = replace(small_config, sky=SkyConfig(nside=nside, use_healpy_if_available=False))
        grids = build_grids(config)
        integrated_map = np.full(
            (1, grids.sky.sky_dirs.shape[0]),
            grids.sky.pixel_area_sr,
            dtype=float,
        )
        _, cross = project_background_map(integrated_map, pulsar_dirs, grids.sky.sky_dirs)
        amplitudes.append(float(np.sqrt(np.mean(cross[0] ** 2))))
    assert abs(amplitudes[1] / amplitudes[0] - 1.0) < 0.08



def test_anisotropy_and_dual_polarization_diagnostics_are_emitted(small_config):
    config = replace(small_config, sky=SkyConfig(nside=4, use_healpy_if_available=False))
    grids = build_grids(config)
    pulsar_dirs = unit_vector_from_lonlat(
        np.array([10.0, 140.0, 250.0]),
        np.array([5.0, -35.0, 25.0]),
    )
    background_map = np.vstack(
        [
            np.ones(grids.sky.sky_dirs.shape[0], dtype=float),
            1.0 + 0.4 * grids.sky.sky_dirs[:, 2],
        ]
    )

    dual = dual_polarization_response(background_map, pulsar_dirs, grids.sky.sky_dirs)
    _, cross_power = project_background_map(background_map, pulsar_dirs, grids.sky.sky_dirs)
    diagnostics = anisotropy_response_diagnostics(background_map, cross_power, pulsar_dirs, grids.sky.sky_dirs)

    assert dual["plus"].shape == (2, 3, grids.sky.sky_dirs.shape[0])
    assert dual["cross"].shape == (2, 3, grids.sky.sky_dirs.shape[0])
    assert diagnostics["anisotropy_contrast_per_frequency"][1] > diagnostics["anisotropy_contrast_per_frequency"][0]
    assert diagnostics["cross_power_residual_to_hd_per_frequency"].shape == (2,)


def test_directional_mode_summary_is_rank_aware_for_underconstrained_arrays():
    edge_midpoint_direction = np.asarray(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=float,
    )
    hd_pairs = np.asarray([0.2, 0.1, 0.3], dtype=float)
    pair_cross_power = np.asarray([[0.5, -0.2, 0.1]], dtype=float)

    summary = observable_directional_mode_summary_from_pairs(
        pair_cross_power,
        hd_pairs,
        edge_midpoint_direction,
    )

    coefficients = np.asarray(summary["observable_directional_mode_coefficients_per_frequency"], dtype=float).reshape(-1, 8)[0]
    active_labels = list(summary["active_mode_labels"])
    rank = int(np.asarray(summary["observable_directional_mode_rank"]).reshape(-1)[0])
    mode_labels = list(summary["mode_labels"][:8])
    inactive_indices = [index for index, label in enumerate(mode_labels) if label not in active_labels]

    assert rank <= edge_midpoint_direction.shape[0]
    assert len(active_labels) == rank
    np.testing.assert_allclose(coefficients[inactive_indices], 0.0, atol=1.0e-12)


def test_directional_mode_summary_recovers_injected_low_order_pair_signal():
    pulsar_dirs = unit_vector_from_lonlat(
        np.array([0.0, 70.0, 140.0, 220.0, 300.0], dtype=float),
        np.array([20.0, -25.0, 35.0, -10.0, 15.0], dtype=float),
    )
    edge_index = np.asarray([(i, j) for i in range(len(pulsar_dirs)) for j in range(i + 1, len(pulsar_dirs))], dtype=int)
    midpoint = pulsar_dirs[edge_index[:, 0]] + pulsar_dirs[edge_index[:, 1]]
    midpoint /= np.linalg.norm(midpoint, axis=1, keepdims=True)
    x = midpoint[:, 0]
    z = midpoint[:, 2]

    injected = 1.4 * x + 0.6 * (0.5 * (3.0 * z**2 - 1.0))
    hd_pairs = np.zeros_like(injected)
    summary = observable_directional_mode_summary_from_pairs(
        injected[None, :],
        hd_pairs,
        midpoint,
    )

    coefficients = np.asarray(summary["observable_directional_mode_coefficients_per_frequency"], dtype=float).reshape(-1, 8)[0]
    mode_labels = list(summary["mode_labels"][:8])
    coefficient_map = {label: float(coefficients[index]) for index, label in enumerate(mode_labels)}

    assert float(np.asarray(summary["observable_directional_mode_dipole_norm_per_frequency"]).reshape(-1)[0]) > 0.5
    assert float(np.asarray(summary["observable_directional_mode_quadrupole_norm_per_frequency"]).reshape(-1)[0]) > 0.1
    assert coefficient_map["dipole_x"] > 0.5
    assert coefficient_map["quadrupole_z2"] > 0.1
    assert float(np.asarray(summary["observable_directional_mode_reconstruction_residual_rms_per_frequency"]).reshape(-1)[0]) < 1.0e-10
    feature_labels = list(summary["feature_labels"])
    feature_vector = np.asarray(summary["observable_directional_mode_features_per_frequency"], dtype=float).reshape(-1, len(feature_labels))[0]
    assert len(feature_labels) > len(summary["mode_labels"])
    assert "active_rank_fraction" in feature_labels
    assert "directional_to_residual_snr" in feature_labels
    assert "coeff_shape_dipole_x" in feature_labels
    assert np.all(np.isfinite(feature_vector))


def test_directional_mode_summary_accepts_cross_statistic_matrix_and_keeps_rank_consistency():
    pulsar_dirs = unit_vector_from_lonlat(
        np.array([0.0, 90.0, 180.0, 270.0], dtype=float),
        np.array([20.0, -20.0, 25.0, -15.0], dtype=float),
    )
    cross_statistic = np.array(
        [
            [1.0, 0.3, -0.1, 0.2],
            [0.3, 1.1, 0.25, -0.15],
            [-0.1, 0.25, 0.9, 0.4],
            [0.2, -0.15, 0.4, 1.2],
        ],
        dtype=float,
    )
    summary = observable_directional_mode_summary(cross_statistic, pulsar_dirs)

    rank = int(np.asarray(summary["observable_directional_mode_rank"]).reshape(-1)[0])
    active_labels = list(summary["active_mode_labels"])
    coefficients = np.asarray(summary["observable_directional_mode_coefficients_per_frequency"], dtype=float)
    inactive_indices = [
        index for index, label in enumerate(summary["mode_labels"][:8]) if label not in active_labels
    ]

    assert len(active_labels) == rank
    np.testing.assert_allclose(coefficients[:, inactive_indices], 0.0, atol=1.0e-12)


def test_anisotropy_diagnostics_report_mapping_stability_and_systematics_separability():
    pulsar_dirs = unit_vector_from_lonlat(
        np.array([0.0, 70.0, 140.0, 220.0, 300.0], dtype=float),
        np.array([20.0, -25.0, 35.0, -10.0, 15.0], dtype=float),
    )
    edge_index = np.asarray([(i, j) for i in range(len(pulsar_dirs)) for j in range(i + 1, len(pulsar_dirs))], dtype=int)
    midpoint = pulsar_dirs[edge_index[:, 0]] + pulsar_dirs[edge_index[:, 1]]
    midpoint /= np.linalg.norm(midpoint, axis=1, keepdims=True)
    x = midpoint[:, 0]
    z = midpoint[:, 2]

    background_pairs_f0 = 1.2 * x + 0.5 * (0.5 * (3.0 * z**2 - 1.0))
    background_pairs_f1 = 2.0 * background_pairs_f0
    systematics_pairs = 1.1 * midpoint[:, 1] * midpoint[:, 2]
    n_pulsars = len(pulsar_dirs)
    background_cross = np.zeros((2, n_pulsars, n_pulsars), dtype=float)
    systematics_cross = np.eye(n_pulsars, dtype=float)
    for pair_index, (i, j) in enumerate(edge_index):
        background_cross[0, i, j] = background_cross[0, j, i] = background_pairs_f0[pair_index]
        background_cross[1, i, j] = background_cross[1, j, i] = background_pairs_f1[pair_index]
        systematics_cross[i, j] = systematics_cross[j, i] = systematics_pairs[pair_index]

    anisotropy_contrast = np.array([0.2, 0.4], dtype=float)
    background_map = np.stack(
        [
            1.0 + anisotropy_contrast[0] * np.linspace(-0.5, 0.5, 12),
            1.0 + anisotropy_contrast[1] * np.linspace(-0.5, 0.5, 12),
        ],
        axis=0,
    )
    sky_dirs = unit_vector_from_lonlat(
        np.linspace(0.0, 330.0, 12, dtype=float),
        np.linspace(-60.0, 60.0, 12, dtype=float),
    )

    diagnostics = anisotropy_response_diagnostics(
        background_map,
        background_cross,
        pulsar_dirs,
        sky_dirs,
        b_BH=2.0,
        systematics_cross_power=systematics_cross,
    )

    stability = diagnostics["mapping_stability"]
    separability = diagnostics["systematics_separability"]
    rank_consistency = diagnostics["rank_consistency"]

    np.testing.assert_allclose(
        np.asarray(stability["directional_response_per_anisotropy_contrast"], dtype=float)[0],
        np.asarray(stability["directional_response_per_anisotropy_contrast"], dtype=float)[1],
        rtol=1.0e-6,
        atol=1.0e-12,
    )
    assert float(np.max(np.abs(np.asarray(separability["background_vs_systematics_directional_cosine_similarity_per_frequency"], dtype=float)))) < 0.6
    assert int(np.asarray(rank_consistency["active_mode_count_matches_rank"], dtype=int).reshape(-1)[0]) == 1
    assert float(np.max(np.asarray(rank_consistency["inactive_mode_max_abs_coefficient_per_frequency"], dtype=float))) < 1.0e-12
