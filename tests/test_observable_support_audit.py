import numpy as np

from pta_sbi_hgnn.observable_support_audit import (
    _build_hard_regime_map,
    _classify_route,
    _stratified_design_validation_split,
)


def test_stratified_design_validation_split_preserves_groups() -> None:
    labels = {
        "good_sample": np.asarray([True, True, False, False, False, False]),
        "head_mass_failure": np.asarray([False, False, True, True, False, False]),
        "b_BH_failure": np.asarray([False, False, False, False, True, True]),
        "mixed_failure": np.asarray([False, False, False, False, False, False]),
        "beta_only_failure": np.asarray([False, False, False, False, False, False]),
        "other_or_intermediate": np.asarray([False, False, False, False, False, False]),
        "unsafe": np.asarray([False, False, True, True, True, True]),
    }
    split = _stratified_design_validation_split(labels, design_fraction=0.5, seed=2026)
    assert split["design"].size == 3
    assert split["validation"].size == 3
    assert set(split["design"].tolist()).isdisjoint(set(split["validation"].tolist()))


def test_hard_regime_map_selects_underweighted_cells_and_normalizes_weights() -> None:
    train = np.asarray(
        [
            [0.0, 0.0, 0.0, 0.0],
            [0.1, 0.1, 0.0, 0.0],
            [0.2, 0.2, 0.0, 0.0],
            [1.0, 1.0, 1.0, 1.0],
            [1.1, 1.1, 1.0, 1.0],
            [1.2, 1.2, 1.0, 1.0],
            [2.0, 2.0, 2.0, 2.0],
            [2.1, 2.1, 2.0, 2.0],
            [2.2, 2.2, 2.0, 2.0],
        ],
        dtype=float,
    )
    train_unsafe = np.asarray([False, False, False, False, False, False, True, False, False])
    external = np.asarray(
        [
            [2.0, 2.0, 2.0, 2.0],
            [2.1, 2.1, 2.0, 2.0],
            [2.2, 2.2, 2.0, 2.0],
            [0.1, 0.1, 0.0, 0.0],
        ],
        dtype=float,
    )
    external_unsafe = np.asarray([True, True, True, False])
    design_mask = np.asarray([True, True, True, True])
    result = _build_hard_regime_map(
        train,
        train_unsafe,
        external,
        external_unsafe,
        design_mask,
        feature_labels=["a", "b", "c", "d"],
        bin_count=3,
        min_train_count_per_cell=1,
        min_design_unsafe_per_cell=1,
        max_selected_cells=2,
        selected_train_fraction_cap=0.60,
        weight_target_mass_floor=0.30,
        weight_target_mass_ceiling=0.50,
    )
    assert result["selected_cells"]
    assert np.isclose(np.mean(result["sample_weights"]), 1.0)
    assert result["selected_target_sampling_mass"] >= result["selected_train_fraction"]


def test_classify_route_prefers_underweighted_when_support_gap_is_small() -> None:
    route = _classify_route(
        block_support={
            "cadence_summary": {
                "support_distance_ratio_fail_to_good": 1.02,
                "train_all_vs_external_design_unsafe": {"max_normalized_wasserstein": 0.10},
            },
            "systematics_observable_features": {
                "support_distance_ratio_fail_to_good": 1.01,
                "train_all_vs_external_design_unsafe": {"max_normalized_wasserstein": 0.12},
            },
        },
        hard_regime_map={
            "external_design_unsafe_low_support_fraction": 0.05,
            "external_design_unsafe_underweighted_fraction": 0.45,
        },
    )
    assert route["recommended_route"] == "support_exists_but_underweighted"
