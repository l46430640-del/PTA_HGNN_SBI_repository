import math

import numpy as np

from pta_sbi_hgnn.mass_side_effective_direction_figure import (
    directional_projection_metrics,
    _angle_deg,
    _normalize_direction,
)


def test_directional_projection_metrics_prefers_true_direction():
    truth = np.asarray(
        [
            [0.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [1.0, 1.0],
        ],
        dtype=float,
    )
    pred = truth.copy()
    pred[:, 0] += 0.4
    theta = np.asarray([0.0, math.pi / 2.0], dtype=float)
    metrics = directional_projection_metrics(truth, pred, theta_grid=theta)
    assert metrics["projection_mae"][1] < metrics["projection_mae"][0]


def test_angle_deg_matches_mass_side_direction_convention():
    direction = _normalize_direction(np.asarray([0.181, 0.983], dtype=float))
    angle = _angle_deg(direction)
    assert 79.0 < angle < 80.5
