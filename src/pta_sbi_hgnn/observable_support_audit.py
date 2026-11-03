from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .io import write_output
from .sbi_4d_routed import _abs_z_from_evaluation, classify_failure_typology


GROUP_ORDER: tuple[str, ...] = (
    "good_sample",
    "head_mass_failure",
    "b_BH_failure",
    "mixed_failure",
    "beta_only_failure",
    "other_or_intermediate",
)

SUPPORT_FEATURE_LABELS: tuple[str, ...] = (
    "coherence_corr_mean",
    "coherence_lowband_corr_mean",
    "coherence_highband_cleaned_corr_mean",
    "common_fraction_mean",
    "cadence_std",
    "cadence_range",
    "span_std",
    "span_range",
)

HARD_CELL_FEATURE_LABELS: tuple[str, ...] = (
    "coherence_corr_mean",
    "common_fraction_mean",
    "cadence_std",
    "cadence_range",
)

SYSTEMATICS_LABEL_TO_INDEX = {
    "coherence_corr_mean": 0,
    "coherence_lowband_corr_mean": 2,
    "coherence_highband_cleaned_corr_mean": 4,
    "common_fraction_mean": 5,
    "cadence_std": 11,
    "cadence_range": 12,
    "span_std": 13,
    "span_range": 14,
}

SYSTEMATICS_FULL_LABELS: tuple[str, ...] = (
    "coherence_corr_mean",
    "coherence_corr_std",
    "coherence_lowband_corr_mean",
    "coherence_common_local_logratio_mean",
    "coherence_highband_cleaned_corr_mean",
    "common_fraction_mean",
    "low_band_common_logrms_mean",
    "systematics_dir_mode_0",
    "systematics_dir_mode_1",
    "systematics_dir_mode_2",
    "systematics_dir_mode_3",
    "cadence_std",
    "cadence_range",
    "span_std",
    "span_range",
)


@dataclass(frozen=True)
class ObservableSupportAuditConfig:
    train_oof_asset_path: str
    external_adapted_dataset_path: str
    external_results_path: str
    output_dir: str
    design_fraction: float = 0.5
    split_seed: int = 2026
    hard_cell_bin_count: int = 3
    min_train_count_per_cell: int = 64
    min_design_unsafe_per_cell: int = 2
    max_selected_cells: int = 6
    selected_train_fraction_cap: float = 0.30
    weight_target_mass_floor: float = 0.30
    weight_target_mass_ceiling: float = 0.50
    summary_filename: str = "observable_support_audit_summary.md"
    output_filename: str = "observable_support_audit_results.json"
    design_artifact_filename: str = "observable_support_design_artifact.json"
    train_weight_asset_filename: str = "observable_support_train_weights.npz"


def default_observable_support_audit_config() -> ObservableSupportAuditConfig:
    root = Path(__file__).resolve().parents[2]
    return ObservableSupportAuditConfig(
        train_oof_asset_path=str(
            root / "outputs" / "sbi_4d_routed_specialist_wsl_16384_bal_v1" / "oof_failure_asset.npz"
        ),
        external_adapted_dataset_path=str(
            root / "outputs" / "failure_typology_embedding_mainline" / "adapted_dataset" / "adapted_benchmark_dataset.npz"
        ),
        external_results_path=str(
            root / "outputs" / "sbi_4d_external_test_wsl_256_bal_cdf0p25_z0p01" / "external_test_results.json"
        ),
        output_dir=str(root / "outputs" / "observable_support_audit_mainline"),
    )


def _load_npz(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(Path(path), allow_pickle=True) as handle:
        return {key: np.asarray(handle[key]) for key in handle.files}


def _safe_quantile(values: np.ndarray, q: float) -> float:
    return float(np.quantile(np.asarray(values, dtype=float), q))


def _empirical_cdf_ks(train: np.ndarray, compare: np.ndarray) -> float:
    train_sorted = np.sort(np.asarray(train, dtype=float))
    compare_sorted = np.sort(np.asarray(compare, dtype=float))
    points = np.unique(np.concatenate([train_sorted, compare_sorted]))
    train_cdf = np.searchsorted(train_sorted, points, side="right") / max(1, train_sorted.size)
    compare_cdf = np.searchsorted(compare_sorted, points, side="right") / max(1, compare_sorted.size)
    return float(np.max(np.abs(train_cdf - compare_cdf)))


def _normalized_wasserstein(train: np.ndarray, compare: np.ndarray) -> float:
    train_values = np.sort(np.asarray(train, dtype=float))
    compare_values = np.sort(np.asarray(compare, dtype=float))
    n = max(int(train_values.size), int(compare_values.size))
    q = np.linspace(0.0, 1.0, max(2, n), dtype=float)
    train_interp = np.interp(q, np.linspace(0.0, 1.0, max(2, train_values.size), dtype=float), train_values)
    compare_interp = np.interp(q, np.linspace(0.0, 1.0, max(2, compare_values.size), dtype=float), compare_values)
    iqr = _safe_quantile(train_values, 0.75) - _safe_quantile(train_values, 0.25)
    if abs(iqr) <= 1.0e-12:
        iqr = float(np.std(train_values)) if float(np.std(train_values)) > 1.0e-12 else 1.0
    return float(np.mean(np.abs(train_interp - compare_interp)) / iqr)


def _compute_block_shift_summary(train: np.ndarray, compare: np.ndarray, labels: list[str]) -> dict[str, Any]:
    x_train = np.asarray(train, dtype=float).reshape(len(train), -1)
    x_compare = np.asarray(compare, dtype=float).reshape(len(compare), -1)
    per_feature: list[dict[str, Any]] = []
    for feature_index in range(x_train.shape[1]):
        train_values = x_train[:, feature_index]
        compare_values = x_compare[:, feature_index]
        q10 = _safe_quantile(train_values, 0.10)
        q90 = _safe_quantile(train_values, 0.90)
        per_feature.append(
            {
                "feature": labels[feature_index] if feature_index < len(labels) else f"feature_{feature_index}",
                "normalized_wasserstein": _normalized_wasserstein(train_values, compare_values),
                "ks": _empirical_cdf_ks(train_values, compare_values),
                "tail_low_delta": float(np.mean(compare_values < q10) - 0.10),
                "tail_high_delta": float(np.mean(compare_values > q90) - 0.10),
            }
        )
    ranked = sorted(
        per_feature,
        key=lambda item: (
            float(item["normalized_wasserstein"]),
            float(item["ks"]),
            abs(float(item["tail_low_delta"])) + abs(float(item["tail_high_delta"])),
        ),
        reverse=True,
    )
    return {
        "feature_count": int(x_train.shape[1]),
        "mean_normalized_wasserstein": float(np.mean([item["normalized_wasserstein"] for item in per_feature])),
        "max_normalized_wasserstein": float(np.max([item["normalized_wasserstein"] for item in per_feature])),
        "mean_ks": float(np.mean([item["ks"] for item in per_feature])),
        "max_ks": float(np.max([item["ks"] for item in per_feature])),
        "top_shifted_features": ranked[:5],
    }


def _min_distances(query: np.ndarray, reference: np.ndarray, *, chunk: int = 64) -> np.ndarray:
    q = np.asarray(query, dtype=float)
    r = np.asarray(reference, dtype=float)
    distances: list[np.ndarray] = []
    for start in range(0, q.shape[0], chunk):
        batch = q[start : start + chunk]
        squared = np.sum((batch[:, None, :] - r[None, :, :]) ** 2, axis=2)
        distances.append(np.sqrt(np.min(squared, axis=1)))
    return np.concatenate(distances, axis=0) if distances else np.zeros((0,), dtype=float)


def _build_bridge_summary(adapted_arrays: dict[str, np.ndarray]) -> np.ndarray:
    eps = 1.0e-30
    foreground_power = np.asarray(adapted_arrays["split_foreground_power_total"], dtype=float).reshape(len(adapted_arrays["split_foreground_power_total"]), -1)
    background_power = np.asarray(adapted_arrays["split_background_power_total"], dtype=float).reshape(len(adapted_arrays["split_background_power_total"]), -1)
    foreground_fourth = np.asarray(adapted_arrays["split_foreground_fourth_total"], dtype=float).reshape(len(adapted_arrays["split_foreground_fourth_total"]), -1)
    angular_physics = np.asarray(adapted_arrays["angular_physics_features"], dtype=float).reshape(len(adapted_arrays["angular_physics_features"]), -1)
    systematics = np.asarray(adapted_arrays["systematics_observable_features"], dtype=float).reshape(len(adapted_arrays["systematics_observable_features"]), -1)
    fg_bg_logratio = np.log10((np.mean(foreground_power, axis=1) + eps) / (np.mean(background_power, axis=1) + eps))
    shot_proxy = np.log10(
        (np.mean(foreground_fourth, axis=1) + eps)
        / (np.square(np.mean(foreground_power, axis=1)) + eps)
        + eps
    )
    anisotropy_strength = np.mean(angular_physics[:, [1, 2, 3, 7]], axis=1)
    anisotropy_delta = angular_physics[:, 8]
    systematics_strength = np.mean(systematics[:, [0, 2, 5]], axis=1)
    return np.stack(
        [
            fg_bg_logratio,
            shot_proxy,
            anisotropy_strength,
            anisotropy_delta,
            systematics_strength,
            fg_bg_logratio * anisotropy_strength,
            shot_proxy * anisotropy_strength,
            fg_bg_logratio * systematics_strength,
            shot_proxy * systematics_strength,
        ],
        axis=1,
    )


def _load_external_labels(external_results_path: str | Path) -> tuple[dict[str, np.ndarray], np.ndarray]:
    payload = json.loads(Path(external_results_path).read_text(encoding="utf-8"))
    evaluation = {
        "truth": np.asarray(payload["posterior_examples"]["truth"], dtype=float),
        "posterior_mean": np.asarray(payload["posterior_examples"]["posterior_mean"], dtype=float),
        "posterior_std": np.asarray(payload["posterior_examples"]["posterior_std"], dtype=float),
        "posterior_cdf_at_truth": np.asarray(payload["posterior_examples"]["posterior_cdf_at_truth"], dtype=float),
    }
    abs_z = _abs_z_from_evaluation(evaluation)
    return classify_failure_typology(abs_z), abs_z


def _stratified_design_validation_split(
    labels: dict[str, np.ndarray],
    *,
    design_fraction: float,
    seed: int,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(int(seed))
    design_indices: list[int] = []
    validation_indices: list[int] = []
    assigned = np.zeros(len(np.asarray(labels["unsafe"], dtype=bool)), dtype=bool)
    for group in GROUP_ORDER:
        group_indices = np.flatnonzero(np.asarray(labels[group], dtype=bool))
        if group_indices.size == 0:
            continue
        shuffled = np.asarray(group_indices, dtype=int)
        rng.shuffle(shuffled)
        if shuffled.size == 1:
            n_design = 1
        else:
            raw = int(round(float(shuffled.size) * float(design_fraction)))
            n_design = min(shuffled.size - 1, max(1, raw))
        design_indices.extend(shuffled[:n_design].tolist())
        validation_indices.extend(shuffled[n_design:].tolist())
        assigned[shuffled] = True
    remainder = np.flatnonzero(~assigned)
    if remainder.size > 0:
        rng.shuffle(remainder)
        split = int(round(float(remainder.size) * float(design_fraction)))
        design_indices.extend(remainder[:split].tolist())
        validation_indices.extend(remainder[split:].tolist())
    return {
        "design": np.asarray(sorted(set(design_indices)), dtype=int),
        "validation": np.asarray(sorted(set(validation_indices)), dtype=int),
    }


def _subset_counts(labels: dict[str, np.ndarray], indices: np.ndarray) -> dict[str, int]:
    return {
        group: int(np.sum(np.asarray(labels[group], dtype=bool)[indices]))
        for group in GROUP_ORDER
    }


def _select_feature_block(values: np.ndarray, feature_labels: tuple[str, ...]) -> tuple[np.ndarray, list[str]]:
    indices = [SYSTEMATICS_LABEL_TO_INDEX[label] for label in feature_labels]
    return np.asarray(values, dtype=float)[:, indices], list(feature_labels)


def _digitize_with_edges(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    bins = np.zeros_like(values, dtype=int)
    for feature_index in range(values.shape[1]):
        bins[:, feature_index] = np.digitize(values[:, feature_index], edges[:, feature_index], right=False)
    return bins


def _cell_key(row: np.ndarray, labels: list[str]) -> str:
    return "__".join(f"{label}:{int(value)}" for label, value in zip(labels, row.tolist(), strict=True))


def _build_hard_regime_map(
    train_features: np.ndarray,
    train_unsafe: np.ndarray,
    external_features: np.ndarray,
    external_design_unsafe: np.ndarray,
    external_design_mask: np.ndarray,
    *,
    feature_labels: list[str],
    bin_count: int,
    min_train_count_per_cell: int,
    min_design_unsafe_per_cell: int,
    max_selected_cells: int,
    selected_train_fraction_cap: float,
    weight_target_mass_floor: float,
    weight_target_mass_ceiling: float,
) -> dict[str, Any]:
    if bin_count != 3:
        raise ValueError("Only tertile hard-cell mapping is currently supported.")
    edges = np.quantile(np.asarray(train_features, dtype=float), [1.0 / 3.0, 2.0 / 3.0], axis=0)
    train_bins = _digitize_with_edges(np.asarray(train_features, dtype=float), edges)
    external_bins = _digitize_with_edges(np.asarray(external_features, dtype=float), edges)

    train_all_count = int(train_bins.shape[0])
    train_unsafe_rate_global = float(np.mean(np.asarray(train_unsafe, dtype=bool)))
    external_design_indices = np.flatnonzero(np.asarray(external_design_mask, dtype=bool))
    design_unsafe_mask = np.asarray(external_design_unsafe, dtype=bool)
    external_design_unsafe_count = int(np.sum(design_unsafe_mask))

    cell_rows: list[dict[str, Any]] = []
    selected_train_mask = np.zeros(train_bins.shape[0], dtype=bool)
    ext_unsafe_in_low_support = 0
    ext_unsafe_in_underweighted = 0

    unique_rows = {tuple(row) for row in train_bins.tolist()}
    unique_rows.update(tuple(row) for row in external_bins[external_design_indices].tolist())
    for row_tuple in sorted(unique_rows):
        row = np.asarray(row_tuple, dtype=int)
        key = _cell_key(row, feature_labels)
        train_mask = np.all(train_bins == row[None, :], axis=1)
        ext_design_mask = np.zeros(external_bins.shape[0], dtype=bool)
        ext_design_mask[external_design_indices] = np.all(external_bins[external_design_indices] == row[None, :], axis=1)
        train_count = int(np.sum(train_mask))
        train_unsafe_count = int(np.sum(np.asarray(train_unsafe, dtype=bool)[train_mask]))
        ext_design_count = int(np.sum(ext_design_mask))
        ext_design_unsafe_count_cell = int(np.sum(np.asarray(external_design_unsafe, dtype=bool)[ext_design_mask]))
        train_rate = float(train_count / max(train_all_count, 1))
        train_unsafe_rate = float(train_unsafe_count / max(train_count, 1))
        ext_design_unsafe_rate = float(ext_design_unsafe_count_cell / max(ext_design_count, 1))
        low_support = train_count < int(min_train_count_per_cell)
        mismatch_score = (
            max(0.0, ext_design_unsafe_rate - train_unsafe_rate)
            * float(ext_design_unsafe_count_cell)
        )
        if low_support:
            ext_unsafe_in_low_support += ext_design_unsafe_count_cell
        if (not low_support) and ext_design_unsafe_rate > train_unsafe_rate + 0.10:
            ext_unsafe_in_underweighted += ext_design_unsafe_count_cell
        cell_rows.append(
            {
                "cell_key": key,
                "feature_bins": {label: int(value) for label, value in zip(feature_labels, row.tolist(), strict=True)},
                "train_count": train_count,
                "train_rate": train_rate,
                "train_unsafe_count": train_unsafe_count,
                "train_unsafe_rate": train_unsafe_rate,
                "external_design_count": ext_design_count,
                "external_design_unsafe_count": ext_design_unsafe_count_cell,
                "external_design_unsafe_rate": ext_design_unsafe_rate,
                "low_support": bool(low_support),
                "mismatch_score": float(mismatch_score),
            }
        )

    ranked = sorted(
        [
            row
            for row in cell_rows
            if row["train_count"] >= int(min_train_count_per_cell)
            and row["external_design_unsafe_count"] >= int(min_design_unsafe_per_cell)
            and row["mismatch_score"] > 0.0
        ],
        key=lambda item: (
            float(item["mismatch_score"]),
            float(item["external_design_unsafe_rate"] - item["train_unsafe_rate"]),
            int(item["external_design_unsafe_count"]),
        ),
        reverse=True,
    )
    selected_cells: list[dict[str, Any]] = []
    cumulative_train_fraction = 0.0
    for row in ranked:
        proposed_fraction = cumulative_train_fraction + float(row["train_rate"])
        if selected_cells and proposed_fraction > float(selected_train_fraction_cap):
            break
        selected_cells.append(row)
        cumulative_train_fraction = proposed_fraction
        if len(selected_cells) >= max(1, int(max_selected_cells)):
            break
    if not selected_cells and ranked:
        selected_cells = [ranked[0]]
    selected_keys = {str(item["cell_key"]) for item in selected_cells}
    for row in selected_cells:
        row_bins = np.asarray([row["feature_bins"][label] for label in feature_labels], dtype=int)
        selected_train_mask |= np.all(train_bins == row_bins[None, :], axis=1)

        selected_train_fraction = float(np.mean(selected_train_mask))
    if selected_train_fraction <= 0.0:
        sample_weights = np.ones(train_bins.shape[0], dtype=float)
        target_mass = 0.0
    else:
        target_mass = min(
            float(max(2.0 * selected_train_fraction, float(weight_target_mass_floor))),
            float(weight_target_mass_ceiling),
        )
        selected_weight = target_mass / selected_train_fraction
        nonselected_weight = (1.0 - target_mass) / max(1.0 - selected_train_fraction, 1.0e-12)
        sample_weights = np.where(selected_train_mask, selected_weight, nonselected_weight).astype(float)
    return {
        "feature_labels": feature_labels,
        "bin_edges": edges.astype(float),
        "cell_rows": cell_rows,
        "selected_cells": selected_cells,
        "selected_train_mask": selected_train_mask,
        "sample_weights": sample_weights,
        "selected_train_fraction": selected_train_fraction,
        "selected_target_sampling_mass": float(target_mass),
        "external_design_unsafe_low_support_fraction": float(ext_unsafe_in_low_support / max(external_design_unsafe_count, 1)),
        "external_design_unsafe_underweighted_fraction": float(ext_unsafe_in_underweighted / max(external_design_unsafe_count, 1)),
        "global_train_unsafe_rate": train_unsafe_rate_global,
    }


def _classify_route(
    *,
    block_support: dict[str, Any],
    hard_regime_map: dict[str, Any],
) -> dict[str, str | float]:
    cadence_ratio = float(block_support["cadence_summary"]["support_distance_ratio_fail_to_good"])
    systematics_ratio = float(block_support["systematics_observable_features"]["support_distance_ratio_fail_to_good"])
    low_support_fraction = float(hard_regime_map["external_design_unsafe_low_support_fraction"])
    underweighted_fraction = float(hard_regime_map["external_design_unsafe_underweighted_fraction"])
    max_shift = float(
        max(
            block_support["cadence_summary"]["train_all_vs_external_design_unsafe"]["max_normalized_wasserstein"],
            block_support["systematics_observable_features"]["train_all_vs_external_design_unsafe"]["max_normalized_wasserstein"],
        )
    )
    if low_support_fraction >= 0.25 and max(cadence_ratio, systematics_ratio) >= 1.15:
        route = "support_deficit"
        rationale = "external design failures occupy materially low-support train cells"
    elif low_support_fraction < 0.15 and underweighted_fraction >= 0.35:
        route = "support_exists_but_underweighted"
        rationale = "external design failures mostly lie inside train support but are enriched in cells not flagged as hard by train OOF"
    elif low_support_fraction >= 0.25:
        route = "external_only_regime"
        rationale = "external design failures remain concentrated in train-sparse cells without a stable in-support analogue"
    else:
        route = "support_exists_but_underweighted"
        rationale = "support gap is weak while hard-cell mismatch remains the dominant signal"
    return {
        "recommended_route": route,
        "rationale": rationale,
        "cadence_support_distance_ratio_fail_to_good": cadence_ratio,
        "systematics_support_distance_ratio_fail_to_good": systematics_ratio,
        "external_design_unsafe_low_support_fraction": low_support_fraction,
        "external_design_unsafe_underweighted_fraction": underweighted_fraction,
        "max_train_all_vs_external_design_unsafe_shift": max_shift,
    }


def _render_summary(
    config: ObservableSupportAuditConfig,
    *,
    split_counts: dict[str, dict[str, int]],
    block_support: dict[str, Any],
    hard_regime_map: dict[str, Any],
    route: dict[str, str | float],
) -> str:
    lines = [
        "# Observable Support Audit Summary",
        "",
        f"- train_oof_asset: `{config.train_oof_asset_path}`",
        f"- external_adapted_dataset: `{config.external_adapted_dataset_path}`",
        f"- external_results: `{config.external_results_path}`",
        f"- design_fraction: {config.design_fraction:.2f}",
        f"- split_seed: {config.split_seed}",
        "",
        "## External Split Counts",
        "",
    ]
    for split_name, counts in split_counts.items():
        lines.append(f"### {split_name}")
        lines.append("")
        for group in GROUP_ORDER:
            lines.append(f"- {group}: {counts[group]}")
        lines.append("")
    lines.extend(
        [
            "## Recommended Route",
            "",
            f"- recommended_route: `{route['recommended_route']}`",
            f"- rationale: {route['rationale']}",
            f"- external_design_unsafe_low_support_fraction: {float(route['external_design_unsafe_low_support_fraction']):.3f}",
            f"- external_design_unsafe_underweighted_fraction: {float(route['external_design_unsafe_underweighted_fraction']):.3f}",
            "",
            "## Block Support",
            "",
        ]
    )
    for block_name, payload in block_support.items():
        lines.append(f"### {block_name}")
        lines.append("")
        lines.append(
            f"- fail_to_trainall_nn_mean: {payload['external_design_unsafe_support_distance_mean']:.4f}; "
            f"good_to_trainall_nn_mean: {payload['external_design_good_support_distance_mean']:.4f}; "
            f"ratio={payload['support_distance_ratio_fail_to_good']:.3f}"
        )
        lines.append(
            f"- train_all_vs_external_design_unsafe: mean_w/IQR={payload['train_all_vs_external_design_unsafe']['mean_normalized_wasserstein']:.3f}, "
            f"max_w/IQR={payload['train_all_vs_external_design_unsafe']['max_normalized_wasserstein']:.3f}, "
            f"max_ks={payload['train_all_vs_external_design_unsafe']['max_ks']:.3f}"
        )
        lines.append(
            f"- train_unsafe_vs_external_design_unsafe: mean_w/IQR={payload['train_unsafe_vs_external_design_unsafe']['mean_normalized_wasserstein']:.3f}, "
            f"max_w/IQR={payload['train_unsafe_vs_external_design_unsafe']['max_normalized_wasserstein']:.3f}, "
            f"max_ks={payload['train_unsafe_vs_external_design_unsafe']['max_ks']:.3f}"
        )
        top = payload["train_all_vs_external_design_unsafe"]["top_shifted_features"][0]
        lines.append(
            f"- top_shifted_feature: {top['feature']} (w/IQR={top['normalized_wasserstein']:.3f}, ks={top['ks']:.3f})"
        )
        lines.append("")
    lines.extend(
        [
            "## Hard Regime Map",
            "",
            f"- feature_labels: {', '.join(hard_regime_map['feature_labels'])}",
            f"- selected_train_fraction: {hard_regime_map['selected_train_fraction']:.3f}",
            f"- selected_target_sampling_mass: {hard_regime_map['selected_target_sampling_mass']:.3f}",
            "",
            "### Selected Cells",
            "",
        ]
    )
    for row in hard_regime_map["selected_cells"]:
        lines.append(
            f"- {row['cell_key']}: train_count={row['train_count']}, train_unsafe_rate={row['train_unsafe_rate']:.3f}, "
            f"ext_design_count={row['external_design_count']}, ext_design_unsafe_rate={row['external_design_unsafe_rate']:.3f}, "
            f"mismatch_score={row['mismatch_score']:.3f}"
        )
    if not hard_regime_map["selected_cells"]:
        lines.append("- none")
    return "\n".join(lines) + "\n"


def run_observable_support_audit(config: ObservableSupportAuditConfig) -> dict[str, Any]:
    train_asset = _load_npz(config.train_oof_asset_path)
    external_adapted = _load_npz(config.external_adapted_dataset_path)
    external_labels, _ = _load_external_labels(config.external_results_path)

    splits = _stratified_design_validation_split(
        external_labels,
        design_fraction=float(config.design_fraction),
        seed=int(config.split_seed),
    )
    design_mask = np.zeros(len(np.asarray(external_labels["unsafe"], dtype=bool)), dtype=bool)
    validation_mask = np.zeros_like(design_mask)
    design_mask[splits["design"]] = True
    validation_mask[splits["validation"]] = True
    split_counts = {
        "design": _subset_counts(external_labels, splits["design"]),
        "validation": _subset_counts(external_labels, splits["validation"]),
    }

    train_blocks = {
        "cadence_summary": np.asarray(train_asset["cadence_summary"], dtype=float),
        "systematics_observable_features": np.asarray(train_asset["systematics_observables"], dtype=float),
        "bridge_summary": np.asarray(train_asset["bridge_summary"], dtype=float),
    }
    external_blocks = {
        "cadence_summary": np.asarray(external_adapted["cadence_summary"], dtype=float),
        "systematics_observable_features": np.asarray(external_adapted["systematics_observable_features"], dtype=float),
        "bridge_summary": _build_bridge_summary(external_adapted),
    }
    block_labels = {
        "cadence_summary": [f"cadence_summary_{index}" for index in range(train_blocks["cadence_summary"].shape[1])],
        "systematics_observable_features": list(SYSTEMATICS_FULL_LABELS),
        "bridge_summary": [
            "fg_bg_logratio",
            "shot_proxy",
            "anisotropy_strength",
            "anisotropy_delta",
            "systematics_strength",
            "fg_bg_x_anisotropy",
            "shot_x_anisotropy",
            "fg_bg_x_systematics",
            "shot_x_systematics",
        ],
    }
    train_good = np.asarray(train_asset["good_sample"], dtype=int).astype(bool)
    train_unsafe = np.asarray(train_asset["unsafe_labels"], dtype=int).astype(bool)
    external_good = np.asarray(external_labels["good_sample"], dtype=bool)
    external_design_unsafe = np.asarray(external_labels["unsafe"], dtype=bool) & design_mask
    external_design_good = np.asarray(external_good, dtype=bool) & design_mask

    block_support: dict[str, Any] = {}
    for block_name in ("cadence_summary", "systematics_observable_features", "bridge_summary"):
        train_values = np.asarray(train_blocks[block_name], dtype=float)
        external_values = np.asarray(external_blocks[block_name], dtype=float)
        labels = block_labels[block_name]
        train_mean = np.mean(train_values, axis=0)
        train_scale = np.std(train_values, axis=0)
        train_scale = np.where(train_scale > 1.0e-12, train_scale, 1.0)
        standardized_train = (train_values - train_mean) / train_scale
        standardized_external = (external_values - train_mean) / train_scale
        fail_dists = _min_distances(standardized_external[external_design_unsafe], standardized_train)
        good_dists = _min_distances(standardized_external[external_design_good], standardized_train)
        block_support[block_name] = {
            "external_design_unsafe_support_distance_mean": float(np.mean(fail_dists)) if fail_dists.size > 0 else 0.0,
            "external_design_good_support_distance_mean": float(np.mean(good_dists)) if good_dists.size > 0 else 0.0,
            "support_distance_ratio_fail_to_good": float(
                (np.mean(fail_dists) / max(np.mean(good_dists), 1.0e-12)) if good_dists.size > 0 else 1.0
            ),
            "train_all_vs_external_design_unsafe": _compute_block_shift_summary(
                train_values,
                external_values[external_design_unsafe],
                labels,
            ),
            "train_good_vs_external_design_unsafe": _compute_block_shift_summary(
                train_values[train_good],
                external_values[external_design_unsafe],
                labels,
            ),
            "train_unsafe_vs_external_design_unsafe": _compute_block_shift_summary(
                train_values[train_unsafe],
                external_values[external_design_unsafe],
                labels,
            ),
        }

    train_hard_features, hard_feature_labels = _select_feature_block(
        np.asarray(train_asset["systematics_observables"], dtype=float),
        HARD_CELL_FEATURE_LABELS,
    )
    external_hard_features, _ = _select_feature_block(
        np.asarray(external_adapted["systematics_observable_features"], dtype=float),
        HARD_CELL_FEATURE_LABELS,
    )
    hard_regime_map = _build_hard_regime_map(
        train_hard_features,
        train_unsafe,
        external_hard_features,
        np.asarray(external_labels["unsafe"], dtype=bool),
        design_mask,
        feature_labels=hard_feature_labels,
        bin_count=int(config.hard_cell_bin_count),
        min_train_count_per_cell=int(config.min_train_count_per_cell),
        min_design_unsafe_per_cell=int(config.min_design_unsafe_per_cell),
        max_selected_cells=int(config.max_selected_cells),
        selected_train_fraction_cap=float(config.selected_train_fraction_cap),
        weight_target_mass_floor=float(config.weight_target_mass_floor),
        weight_target_mass_ceiling=float(config.weight_target_mass_ceiling),
    )
    route = _classify_route(block_support=block_support, hard_regime_map=hard_regime_map)

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    sample_weights = np.asarray(hard_regime_map["sample_weights"], dtype=float)
    np.savez(
        output_dir / config.train_weight_asset_filename,
        sample_ids=np.asarray(train_asset["sample_ids"], dtype=str),
        sample_weights=sample_weights,
        selected_mask=np.asarray(hard_regime_map["selected_train_mask"], dtype=np.int8),
    )

    design_artifact = {
        "recommended_route": route["recommended_route"],
        "split_seed": int(config.split_seed),
        "design_indices": splits["design"],
        "validation_indices": splits["validation"],
        "hard_cell_feature_labels": hard_regime_map["feature_labels"],
        "hard_cell_bin_edges": hard_regime_map["bin_edges"],
        "selected_cells": hard_regime_map["selected_cells"],
        "selected_train_fraction": hard_regime_map["selected_train_fraction"],
        "selected_target_sampling_mass": hard_regime_map["selected_target_sampling_mass"],
        "train_weight_asset_path": str(output_dir / config.train_weight_asset_filename),
    }
    write_output(design_artifact, str(output_dir), config.design_artifact_filename)

    result = {
        "inputs": {
            "train_oof_asset_path": config.train_oof_asset_path,
            "external_adapted_dataset_path": config.external_adapted_dataset_path,
            "external_results_path": config.external_results_path,
        },
        "split_counts": split_counts,
        "design_indices": splits["design"],
        "validation_indices": splits["validation"],
        "block_support": block_support,
        "hard_regime_map": {
            "feature_labels": hard_regime_map["feature_labels"],
            "selected_train_fraction": hard_regime_map["selected_train_fraction"],
            "selected_target_sampling_mass": hard_regime_map["selected_target_sampling_mass"],
            "external_design_unsafe_low_support_fraction": hard_regime_map["external_design_unsafe_low_support_fraction"],
            "external_design_unsafe_underweighted_fraction": hard_regime_map["external_design_unsafe_underweighted_fraction"],
            "selected_cells": hard_regime_map["selected_cells"],
            "cell_rows": hard_regime_map["cell_rows"],
        },
        "recommended_route": route,
        "artifacts": {
            "design_artifact_path": str(output_dir / config.design_artifact_filename),
            "train_weight_asset_path": str(output_dir / config.train_weight_asset_filename),
        },
    }
    write_output(result, str(output_dir), config.output_filename)
    summary = _render_summary(
        config,
        split_counts=split_counts,
        block_support=block_support,
        hard_regime_map=hard_regime_map,
        route=route,
    )
    (output_dir / config.summary_filename).write_text(summary, encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit train-vs-external observable support and build train weights.")
    parser.add_argument("--train-oof-asset-path", default=None)
    parser.add_argument("--external-adapted-dataset-path", default=None)
    parser.add_argument("--external-results-path", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--design-fraction", type=float, default=None)
    parser.add_argument("--split-seed", type=int, default=None)
    args = parser.parse_args()

    config = default_observable_support_audit_config()
    updates = dict(config.__dict__)
    if args.train_oof_asset_path:
        updates["train_oof_asset_path"] = str(args.train_oof_asset_path)
    if args.external_adapted_dataset_path:
        updates["external_adapted_dataset_path"] = str(args.external_adapted_dataset_path)
    if args.external_results_path:
        updates["external_results_path"] = str(args.external_results_path)
    if args.output_dir:
        updates["output_dir"] = str(args.output_dir)
    if args.design_fraction is not None:
        updates["design_fraction"] = float(args.design_fraction)
    if args.split_seed is not None:
        updates["split_seed"] = int(args.split_seed)
    run_observable_support_audit(ObservableSupportAuditConfig(**updates))


if __name__ == "__main__":
    main()
