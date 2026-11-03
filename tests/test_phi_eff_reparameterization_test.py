from __future__ import annotations

import numpy as np

from pta_sbi_hgnn.phi_eff_reparameterization_test import (
    PhiCandidate,
    evaluate_candidate,
    is_admissible_normalization_side,
    is_meaningfully_compensated,
    normalize_weights,
)


def test_normalize_weights_keeps_positive_phi_component() -> None:
    phi, beta = normalize_weights(-1.0, 1.0)
    assert phi > 0.0
    assert beta < 0.0
    np.testing.assert_allclose(np.hypot(phi, beta), 1.0)


def test_admissible_requires_phi_dominance_and_beta_compensation() -> None:
    assert is_admissible_normalization_side(0.8, -0.6)
    assert not is_admissible_normalization_side(0.4, -0.9)
    assert not is_admissible_normalization_side(1.0, 0.0)


def test_meaningfully_compensated_rejects_nearly_raw_phi() -> None:
    assert is_meaningfully_compensated(0.707, -0.707)
    assert not is_meaningfully_compensated(0.998, -0.070)


def test_evaluate_candidate_returns_expected_metrics() -> None:
    z_phi_truth = np.array([-1.0, 0.0, 1.0])
    z_beta_truth = np.array([0.5, 0.0, -0.5])
    z_phi_samples = z_phi_truth[:, None] + np.array([[-0.1, 0.0, 0.1]])
    z_beta_samples = z_beta_truth[:, None] + np.array([[-0.05, 0.0, 0.05]])
    candidate = PhiCandidate("test", 1.0, -0.1, "test", True)

    metrics = evaluate_candidate(
        candidate,
        z_phi_truth=z_phi_truth,
        z_beta_truth=z_beta_truth,
        z_phi_samples=z_phi_samples,
        z_beta_samples=z_beta_samples,
    )

    assert metrics["name"] == "test"
    assert metrics["nmae"] < 0.05
    assert metrics["coverage_90"] == 1.0
    assert np.isfinite(metrics["headline_score"])
    assert "meaningfully_compensated" in metrics
