from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .observable_support_audit import (
    HARD_CELL_FEATURE_LABELS,
    SYSTEMATICS_FULL_LABELS,
    SYSTEMATICS_LABEL_TO_INDEX,
    _build_bridge_summary,
    _compute_block_shift_summary,
    _load_external_labels,
    _load_npz,
)


GROUP_ORDER: tuple[str, ...] = (
    "good_sample",
    "head_mass_failure",
    "b_BH_failure",
    "mixed_failure",
    "beta_only_failure",
    "other_or_intermediate",
)


@dataclass(frozen=True)
class ObservableSupportGapAuditConfig:
    train_oof_asset_path: str
    train_adapted_dataset_path: str
    external_adapted_dataset_path: str
    external_results_path: str
    output_dir: str
    output_filename: str = "observable_support_gap_audit_results.json"
    summary_filename: str = "observable_support_gap_audit_summary.md"
    hard_cell_bin_count: int = 3
    low_density_rate_threshold: float = 0.02
    support_deficit_fraction_threshold: float = 0.35
    external_only_rate_threshold: float = 0.005
    external_only_max_rate_threshold: float = 0.01
    misaligned_l1_threshold: float = 0.25
    principal_mass_target: float = 0.50
    min_target_cells: int = 5
    max_target_cells: int = 8


def default_observable_support_gap_audit_config() -> ObservableSupportGapAuditConfig:
    root = Path(__file__).resolve().parents[2]
    return ObservableSupportGapAuditConfig(
        train_oof_asset_path=str(
            root / "outputs" / "sbi_4d_routed_specialist_wsl_16384_bal_v1" / "oof_failure_asset.npz"
        ),
        train_adapted_dataset_path=str(
            root / "outputs" / "hgnn_train_residual_realism_wsl_16384_formal" / "adapted_dataset" / "adapted_benchmark_dataset.npz"
        ),
        external_adapted_dataset_path=str(
            root / "outputs" / "failure_typology_embedding_mainline" / "adapted_dataset" / "adapted_benchmark_dataset.npz"
        ),
        external_results_path=str(
            root / "outputs" / "sbi_4d_external_test_wsl_256_bal_cdf0p25_z0p01" / "external_test_results.json"
        ),
        output_dir=str(root / "outputs" / "observable_support_gap_audit_mainline"),
    )


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    defaults = default_observable_support_gap_audit_config()
    parser = argparse.ArgumentParser(description="Audit train-vs-external observable support gaps for 4D SBI.")
    parser.add_argument("--train-oof-asset", default=defaults.train_oof_asset_path)
    parser.add_argument("--train-adapted-dataset", default=defaults.train_adapted_dataset_path)
    parser.add_argument("--external-adapted-dataset", default=defaults.external_adapted_dataset_path)
    parser.add_argument("--external-results", default=defaults.external_results_path)
    parser.add_argument("--output-dir", default=defaults.output_dir)
    return parser.parse_args(argv)


def load_observable_support_gap_audit_config(argv: list[str] | None = None) -> ObservableSupportGapAuditConfig:
    args = _parse_args(argv)
    return ObservableSupportGapAuditConfig(
        train_oof_asset_path=str(args.train_oof_asset).strip(),
        train_adapted_dataset_path=str(args.train_adapted_dataset).strip(),
        external_adapted_dataset_path=str(args.external_adapted_dataset).strip(),
        external_results_path=str(args.external_results).strip(),
        output_dir=str(args.output_dir).strip(),
    )


def _safe_quantile(values: np.ndarray, q: float) -> float:
    return float(np.quantile(np.asarray(values, dtype=float), q))


def _build_hard_feature_matrix(systematics: np.ndarray) -> np.ndarray:
    array = np.asarray(systematics, dtype=float)
    columns = [SYSTEMATICS_LABEL_TO_INDEX[label] for label in HARD_CELL_FEATURE_LABELS]
    return np.asarray(array[:, columns], dtype=float)


def _compute_bin_edges(train_features: np.ndarray, *, bin_count: int) -> list[list[float]]:
    edges: list[list[float]] = []
    for feature_index in range(train_features.shape[1]):
        values = np.asarray(train_features[:, feature_index], dtype=float)
        feature_edges: list[float] = []
        for quantile_index in range(1, bin_count):
            edge = _safe_quantile(values, float(quantile_index) / float(bin_count))
            if feature_edges and edge <= feature_edges[-1]:
                edge = feature_edges[-1]
            feature_edges.append(float(edge))
        edges.append(feature_edges)
    return edges


def _assign_bins(values: np.ndarray, edges: list[list[float]]) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    bins = np.zeros_like(array, dtype=int)
    for feature_index, feature_edges in enumerate(edges):
        if not feature_edges:
            continue
        bins[:, feature_index] = np.digitize(array[:, feature_index], np.asarray(feature_edges, dtype=float), right=False)
    return np.asarray(bins, dtype=int)


def _cell_key(bin_values: np.ndarray) -> str:
    return "__".join(
        f"{label}:{int(bin_value)}"
        for label, bin_value in zip(HARD_CELL_FEATURE_LABELS, np.asarray(bin_values, dtype=int), strict=True)
    )


def _mask_to_dict(asset: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {
        label: np.asarray(asset[label], dtype=bool)
        for label in GROUP_ORDER + ("unsafe",)
        if label in asset
    }


def _build_cell_stats(
    train_bins: np.ndarray,
    train_all_mask: np.ndarray,
    train_unsafe_mask: np.ndarray,
    external_bins: np.ndarray,
    external_failure_mask: np.ndarray,
    external_good_mask: np.ndarray,
) -> list[dict[str, Any]]:
    train_keys = np.asarray([_cell_key(row) for row in train_bins], dtype=object)
    external_keys = np.asarray([_cell_key(row) for row in external_bins], dtype=object)
    all_keys = sorted(set(train_keys.tolist()) | set(external_keys.tolist()))
    rows: list[dict[str, Any]] = []
    n_train = max(1, int(np.sum(train_all_mask)))
    n_train_unsafe = max(1, int(np.sum(train_unsafe_mask)))
    n_ext_failure = max(1, int(np.sum(external_failure_mask)))
    n_ext_good = max(1, int(np.sum(external_good_mask)))
    for key in all_keys:
        train_cell = train_keys == key
        external_cell = external_keys == key
        train_count = int(np.sum(train_cell & train_all_mask))
        train_unsafe_count = int(np.sum(train_cell & train_unsafe_mask))
        ext_failure_count = int(np.sum(external_cell & external_failure_mask))
        ext_good_count = int(np.sum(external_cell & external_good_mask))
        rows.append(
            {
                "cell_key": key,
                "feature_bins": {
                    label: int(value.split(":")[1])
                    for label, value in zip(HARD_CELL_FEATURE_LABELS, key.split("__"), strict=True)
                },
                "train_count": train_count,
                "train_rate": float(train_count / n_train),
                "train_unsafe_count": train_unsafe_count,
                "train_unsafe_rate": float(train_unsafe_count / max(1, train_count)),
                "train_unsafe_mass": float(train_unsafe_count / n_train_unsafe),
                "external_failure_count": ext_failure_count,
                "external_failure_rate": float(ext_failure_count / n_ext_failure),
                "external_good_count": ext_good_count,
                "external_good_rate": float(ext_good_count / n_ext_good),
            }
        )
    rows.sort(
        key=lambda item: (
            float(item["external_failure_rate"]),
            float(item["external_failure_count"]),
            -float(item["train_rate"]),
        ),
        reverse=True,
    )
    return rows


def _occupancy_distribution(rows: list[dict[str, Any]], key: str) -> dict[str, float]:
    distribution = {str(row["cell_key"]): float(row[key]) for row in rows}
    total = float(sum(distribution.values()))
    if total <= 1.0e-12:
        return {cell_key: 0.0 for cell_key in distribution}
    return {cell_key: value / total for cell_key, value in distribution.items()}


def _l1_drift(left: dict[str, float], right: dict[str, float]) -> float:
    keys = set(left) | set(right)
    return float(sum(abs(float(left.get(key, 0.0)) - float(right.get(key, 0.0))) for key in keys))


def _select_target_cells(
    rows: list[dict[str, Any]],
    *,
    min_cells: int,
    max_cells: int,
    principal_mass_target: float,
) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    cumulative_mass = 0.0
    for row in rows:
        if int(row["external_failure_count"]) <= 0:
            continue
        selected.append(dict(row))
        cumulative_mass += float(row["external_failure_rate"])
        if len(selected) >= min_cells and cumulative_mass >= principal_mass_target:
            break
        if len(selected) >= max_cells:
            break
    return selected[:max_cells]


def _route_classification(
    *,
    rows: list[dict[str, Any]],
    train_failure_distribution: dict[str, float],
    external_failure_distribution: dict[str, float],
    config: ObservableSupportGapAuditConfig,
) -> dict[str, Any]:
    low_support_rows = [
        row for row in rows
        if float(row["external_failure_rate"]) > 0.0 and float(row["train_rate"]) < float(config.low_density_rate_threshold)
    ]
    low_support_fraction = float(sum(float(row["external_failure_rate"]) for row in low_support_rows))
    principal_cells = _select_target_cells(
        rows,
        min_cells=int(config.min_target_cells),
        max_cells=int(config.max_target_cells),
        principal_mass_target=float(config.principal_mass_target),
    )
    principal_rates = [float(row["train_rate"]) for row in principal_cells] if principal_cells else []
    external_only = bool(
        principal_cells
        and float(sum(float(row["external_failure_rate"]) for row in principal_cells)) >= float(config.principal_mass_target)
        and float(np.mean(principal_rates)) < float(config.external_only_rate_threshold)
        and float(np.max(principal_rates)) < float(config.external_only_max_rate_threshold)
    )
    occupancy_l1 = _l1_drift(train_failure_distribution, external_failure_distribution)
    if external_only:
        recommended_route = "external_only_regime"
        rationale = "external failure principal cells are nearly empty in train-generated support"
    elif low_support_fraction >= float(config.support_deficit_fraction_threshold):
        recommended_route = "support_deficit"
        rationale = "external unsafe mass is concentrated in train low-density cells"
    elif occupancy_l1 > float(config.misaligned_l1_threshold):
        recommended_route = "support_exists_but_misaligned"
        rationale = "train and external unsafe occupancy differ materially on the same hard-regime map"
    else:
        recommended_route = "support_exists_but_misaligned"
        rationale = "support gap is weak but train/external unsafe geometry still does not align cleanly"
    return {
        "recommended_route": recommended_route,
        "rationale": rationale,
        "external_failure_low_support_fraction": low_support_fraction,
        "train_external_failure_occupancy_l1": occupancy_l1,
        "principal_cells": principal_cells,
    }


def _external_block_arrays(external_adapted: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {
        "cadence_summary": np.asarray(external_adapted["cadence_summary"], dtype=float),
        "systematics_observable_features": np.asarray(external_adapted["systematics_observable_features"], dtype=float),
        "bridge_summary": _build_bridge_summary(external_adapted),
    }


def run_observable_support_gap_audit(config: ObservableSupportGapAuditConfig) -> dict[str, Any]:
    train_oof = _load_npz(config.train_oof_asset_path)
    train_masks = _mask_to_dict(train_oof)
    external_adapted = _load_npz(config.external_adapted_dataset_path)
    external_labels, _ = _load_external_labels(config.external_results_path)

    train_systematics = np.asarray(train_oof["systematics_observables"], dtype=float)
    external_systematics = np.asarray(external_adapted["systematics_observable_features"], dtype=float)
    train_hard = _build_hard_feature_matrix(train_systematics)
    external_hard = _build_hard_feature_matrix(external_systematics)
    bin_edges = _compute_bin_edges(train_hard, bin_count=int(config.hard_cell_bin_count))
    train_bins = _assign_bins(train_hard, bin_edges)
    external_bins = _assign_bins(external_hard, bin_edges)

    train_failure_mask = np.asarray(train_masks["head_mass_failure"] | train_masks["b_BH_failure"] | train_masks["mixed_failure"], dtype=bool)
    external_failure_mask = np.asarray(
        external_labels["head_mass_failure"] | external_labels["b_BH_failure"] | external_labels["mixed_failure"],
        dtype=bool,
    )
    external_good_mask = np.asarray(external_labels["good_sample"], dtype=bool)

    rows = _build_cell_stats(
        train_bins,
        np.ones(train_bins.shape[0], dtype=bool),
        train_failure_mask,
        external_bins,
        external_failure_mask,
        external_good_mask,
    )
    train_failure_distribution = _occupancy_distribution(rows, "train_unsafe_mass")
    external_failure_distribution = _occupancy_distribution(rows, "external_failure_rate")
    route = _route_classification(
        rows=rows,
        train_failure_distribution=train_failure_distribution,
        external_failure_distribution=external_failure_distribution,
        config=config,
    )

    block_summaries = {}
    train_blocks = {
        "cadence_summary": np.asarray(train_oof["cadence_summary"], dtype=float),
        "systematics_observable_features": train_systematics,
        "bridge_summary": np.asarray(train_oof["bridge_summary"], dtype=float),
    }
    external_blocks = _external_block_arrays(external_adapted)
    block_labels = {
        "cadence_summary": [f"cadence_summary_{index}" for index in range(train_blocks["cadence_summary"].shape[1])],
        "systematics_observable_features": list(SYSTEMATICS_FULL_LABELS),
        "bridge_summary": [
            "fg_bg_logratio",
            "shot_proxy",
            "anisotropy_strength",
            "anisotropy_delta",
            "systematics_strength",
            "fg_bg_logratio_x_anisotropy_strength",
            "shot_proxy_x_anisotropy_strength",
            "fg_bg_logratio_x_systematics_strength",
            "shot_proxy_x_systematics_strength",
        ],
    }
    for block_name, train_values in train_blocks.items():
        compare_values = np.asarray(external_blocks[block_name][external_failure_mask], dtype=float)
        block_summaries[block_name] = _compute_block_shift_summary(
            np.asarray(train_values[train_failure_mask], dtype=float),
            compare_values,
            block_labels[block_name],
        )

    target_cells = route["principal_cells"]
    results = {
        "train_oof_asset_path": str(Path(config.train_oof_asset_path)),
        "train_adapted_dataset_path": str(Path(config.train_adapted_dataset_path)),
        "external_adapted_dataset_path": str(Path(config.external_adapted_dataset_path)),
        "external_results_path": str(Path(config.external_results_path)),
        "hard_cell_feature_labels": list(HARD_CELL_FEATURE_LABELS),
        "hard_cell_bin_edges": bin_edges,
        "recommended_route": route["recommended_route"],
        "rationale": route["rationale"],
        "external_failure_low_support_fraction": route["external_failure_low_support_fraction"],
        "train_external_failure_occupancy_l1": route["train_external_failure_occupancy_l1"],
        "target_cells": target_cells,
        "top_mismatch_cells": rows[:10],
        "block_shift_summaries": block_summaries,
        "counts": {
            "train_failure_count": int(np.sum(train_failure_mask)),
            "external_failure_count": int(np.sum(external_failure_mask)),
            "external_good_count": int(np.sum(external_good_mask)),
        },
    }

    lines = [
        "# Observable support gap audit summary",
        "",
        f"- train_oof_asset: `{Path(config.train_oof_asset_path).resolve().as_posix()}`",
        f"- train_adapted_dataset: `{Path(config.train_adapted_dataset_path).resolve().as_posix()}`",
        f"- external_adapted_dataset: `{Path(config.external_adapted_dataset_path).resolve().as_posix()}`",
        f"- external_results: `{Path(config.external_results_path).resolve().as_posix()}`",
        "",
        "## Route decision",
        "",
        f"- recommended_route: `{route['recommended_route']}`",
        f"- rationale: {route['rationale']}",
        f"- external_failure_low_support_fraction: {route['external_failure_low_support_fraction']:.3f}",
        f"- train_external_failure_occupancy_l1: {route['train_external_failure_occupancy_l1']:.3f}",
        "",
        "## Top mismatch cells",
        "",
    ]
    for row in rows[:10]:
        lines.append(
            "- "
            + f"{row['cell_key']}: train_rate={row['train_rate']:.4f}, "
            + f"train_unsafe_rate={row['train_unsafe_rate']:.3f}, "
            + f"external_failure_count={row['external_failure_count']}, "
            + f"external_failure_rate={row['external_failure_rate']:.3f}"
        )
    lines.extend(["", "## Target cells", ""])
    for row in target_cells:
        lines.append(
            "- "
            + f"{row['cell_key']}: train_rate={row['train_rate']:.4f}, "
            + f"train_unsafe_rate={row['train_unsafe_rate']:.3f}, "
            + f"external_failure_rate={row['external_failure_rate']:.3f}"
        )
    lines.extend(["", "## Block shifts", ""])
    for block_name, payload in block_summaries.items():
        top_feature = payload["top_shifted_features"][0] if payload["top_shifted_features"] else None
        lines.extend(
            [
                f"### {block_name}",
                "",
                f"- mean_w/IQR: {payload['mean_normalized_wasserstein']:.3f}",
                f"- max_w/IQR: {payload['max_normalized_wasserstein']:.3f}",
                f"- max_ks: {payload['max_ks']:.3f}",
                (
                    f"- top_shifted_feature: {top_feature['feature']} "
                    f"(w/IQR={top_feature['normalized_wasserstein']:.3f}, ks={top_feature['ks']:.3f})"
                    if top_feature is not None
                    else "- top_shifted_feature: n/a"
                ),
                "",
            ]
        )

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / config.output_filename).write_text(json.dumps(results, indent=2), encoding="utf-8")
    (output_dir / config.summary_filename).write_text("\n".join(lines), encoding="utf-8")
    return results


def main(argv: list[str] | None = None) -> int:
    config = load_observable_support_gap_audit_config(argv)
    run_observable_support_gap_audit(config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
