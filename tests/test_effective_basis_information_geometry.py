from __future__ import annotations

import numpy as np

from pta_sbi_hgnn.effective_basis_information_geometry import (
    _eigvecs_from_covariance,
    _unit,
    alignment,
)


def test_alignment_is_sign_invariant() -> None:
    reference = np.array([1.0, -1.0])
    assert np.isclose(alignment(reference, -reference), 1.0)


def test_unit_rejects_zero_vector() -> None:
    try:
        _unit(np.zeros(2))
    except ValueError:
        return
    raise AssertionError("Expected ValueError for zero vector.")


def test_eigvecs_identify_small_variance_direction() -> None:
    rng = np.random.default_rng(42)
    narrow = rng.normal(0.0, 0.1, size=256)
    wide = rng.normal(0.0, 1.0, size=256)
    samples = np.column_stack([narrow, wide])

    eigs = _eigvecs_from_covariance(samples)
    precision_axis = np.asarray(eigs["precision_major_eigenvector"], dtype=float)

    assert alignment(precision_axis, np.array([1.0, 0.0])) > 0.95
    assert eigs["condition_number"] > 10.0
