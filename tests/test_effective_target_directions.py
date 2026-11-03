from __future__ import annotations

import numpy as np

from pta_sbi_hgnn.effective_target_directions import (
    EffectiveTargetContext,
    PHI_EFF_BETA_WEIGHT,
    PHI_EFF_PHI_WEIGHT,
    derive_logm_from_phi_m_eff,
    m_eff_from_phi_logm,
    phi_eff_from_beta_phi,
    transform_reduced_targets,
)


def _context() -> EffectiveTargetContext:
    return EffectiveTargetContext(
        beta_mean=2.5,
        beta_std=0.5,
        phi_mean=100.0,
        phi_std=20.0,
        logm_mean=0.0,
        logm_std=0.2,
    )


def test_phi_eff_matches_fixed_linear_combination() -> None:
    ctx = _context()
    beta = np.array([2.0, 2.5, 3.0], dtype=float)
    phi = np.array([80.0, 100.0, 120.0], dtype=float)
    expected = PHI_EFF_PHI_WEIGHT * ((phi - ctx.phi_mean) / ctx.phi_std) + PHI_EFF_BETA_WEIGHT * (
        (beta - ctx.beta_mean) / ctx.beta_std
    )
    actual = phi_eff_from_beta_phi(beta, phi, context=ctx)
    assert np.allclose(actual, expected)


def test_logm_is_recovered_from_phi_and_m_eff() -> None:
    ctx = _context()
    phi = np.array([90.0, 110.0], dtype=float)
    logm = np.array([-0.2, 0.4], dtype=float)
    meff = m_eff_from_phi_logm(phi, logm, context=ctx)
    recovered = derive_logm_from_phi_m_eff(phi, meff, context=ctx)
    assert np.allclose(recovered, logm)


def test_transform_reduced_targets_replaces_phi_with_phi_eff() -> None:
    ctx = _context()
    reduced = np.array(
        [
            [2.0, 80.0, -0.5],
            [2.5, 100.0, 0.0],
            [3.0, 120.0, 0.5],
        ],
        dtype=float,
    )
    transformed = transform_reduced_targets(reduced, context=ctx)
    assert transformed.shape == reduced.shape
    assert np.allclose(transformed[:, 0], reduced[:, 0])
    assert np.allclose(transformed[:, 2], reduced[:, 2])
    assert np.allclose(transformed[:, 1], phi_eff_from_beta_phi(reduced[:, 0], reduced[:, 1], context=ctx))
