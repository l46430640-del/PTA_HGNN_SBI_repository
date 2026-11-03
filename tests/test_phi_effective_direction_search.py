from __future__ import annotations

import numpy as np

from pta_sbi_hgnn.effective_target_directions import EffectiveTargetContext
from pta_sbi_hgnn.phi_effective_direction_search import _score_direction


def test_phi_effective_direction_score_runs_without_heavy_assets() -> None:
    rng = np.random.default_rng(2026)
    truth = rng.normal(size=(32, 2))
    mean = truth + rng.normal(scale=0.1, size=truth.shape)
    samples = mean[:, None, :] + rng.normal(scale=0.2, size=(32, 64, 2))
    context = EffectiveTargetContext(0.0, 1.0, 0.0, 1.0, 0.0, 1.0)
    score = _score_direction(
        context=context,
        benchmark_raw_truth=truth,
        benchmark_raw_pred=mean,
        external_raw_truth=truth,
        external_raw_mean=mean,
        external_raw_samples=samples,
        phi_weight=2.0**-0.5,
        beta_weight=-(2.0**-0.5),
    )
    assert score.phi_weight > 0.0
    assert score.beta_weight < 0.0
    assert np.isfinite(score.total_score)
    assert 0.0 <= score.external_coverage_90 <= 1.0
