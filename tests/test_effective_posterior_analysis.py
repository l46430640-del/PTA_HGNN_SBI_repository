from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np

import pta_sbi_hgnn.effective_posterior_analysis as module
from pta_sbi_hgnn.effective_target_directions import EffectiveTargetContext


def test_load_effective_benchmark_test_returns_phi_eff_targets_from_synthetic_fixture(tmp_path, monkeypatch):
    result_path = tmp_path / "benchmark_results.json"
    result_path.write_text(
        json.dumps(
            {
                "dataset": {"dataset_path": "synthetic.npz", "dataset_index_path": None},
                "split": {"train_fraction": 0.5, "val_fraction": 0.0, "seed": 1, "shuffle": False},
            }
        ),
        encoding="utf-8",
    )
    config = SimpleNamespace(
        output_dir=str(tmp_path),
        output_filename=result_path.name,
        feature_field="total_cross_power_pairs",
        target_names=("beta", "phi_star", "m_eff"),
        auxiliary_fields=(),
    )
    raw_truth = np.asarray(
        [[2.0, 100.0, -0.5], [2.3, 120.0, 0.0], [2.7, 140.0, 0.5], [3.0, 160.0, 1.0]],
        dtype=float,
    )
    split = SimpleNamespace(features=np.ones((4, 2)), targets=raw_truth, n_samples=4)
    prediction = raw_truth + np.asarray([0.02, 1.0, 0.03])

    monkeypatch.setattr(module, "load_benchmark_config", lambda _path: config)
    monkeypatch.setattr(module, "load_hgnn_v1_benchmark_dataset", lambda *args, **kwargs: object())
    monkeypatch.setattr(module, "build_benchmark_splits", lambda *args, **kwargs: {"test": split})
    monkeypatch.setattr(module, "_build_benchmark_model", lambda _result: SimpleNamespace(predict=lambda _features: prediction))
    monkeypatch.setattr(
        module,
        "load_effective_target_context",
        lambda: EffectiveTargetContext(
            beta_mean=2.5,
            beta_std=0.5,
            phi_mean=130.0,
            phi_std=25.0,
            logm_mean=0.0,
            logm_std=1.0,
        ),
    )

    payload = module.load_effective_benchmark_test(tmp_path / "config.yaml")
    assert payload["target_names"] == ("beta", "phi_eff", "m_eff")
    assert payload["truth"].shape == payload["prediction"].shape == (4, 3)
    assert payload["raw_truth"].shape == payload["raw_prediction"].shape == (4, 3)
    assert np.isfinite(payload["truth"]).all()
    assert np.isfinite(payload["prediction"]).all()
