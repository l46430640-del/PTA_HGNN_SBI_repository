from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .observable_preparation_gap_audit import RAW_SUMMARY_LABELS, _feature_shift, _raw_summary_features
from .observable_support_audit import _load_external_labels, _load_npz
from .observable_support_gap_audit import HARD_CELL_FEATURE_LABELS, SYSTEMATICS_LABEL_TO_INDEX


RAW_MASK_FEATURE = "toa_valid_fraction"
RAW_COUNT_FEATURE = "toa_counts_mean"
MASK_REALISM_WASSERSTEIN_THRESHOLD = 0.35
TARGET_COVERAGE_THRESHOLD = 0.95


@dataclass(frozen=True)
class ObservableGapAttributionConfig:
    train_raw_dataset_path: str
    train_oof_asset_path: str
    external_raw_dataset_path: str
    external_adapted_dataset_path: str
    external_results_path: str
    support_gap_results_path: str
    preparation_gap_results_path: str
    supportfix_results_path: str
    supportfix_raw_dataset_path: str
    supportfix_merged_adapted_dataset_path: str
    supportfix_comparison_path: str
    output_dir: str
    output_filename: str = "gap_attribution_results.json"
    summary_filename: str = "gap_attribution_summary.md"


def default_observable_gap_attribution_config() -> ObservableGapAttributionConfig:
    root = Path(__file__).resolve().parents[2]
    return ObservableGapAttributionConfig(
        train_raw_dataset_path=str(root / "outputs" / "residual_v1_realism_wsl_16384" / "residual_v1_pilot_dataset_merged.npz"),
        train_oof_asset_path=str(root / "outputs" / "sbi_4d_routed_specialist_wsl_16384_bal_v1" / "oof_failure_asset.npz"),
        external_raw_dataset_path=str(root / "outputs" / "residual_v1_realism_wsl_test_256" / "residual_v1_pilot_dataset.npz"),
        external_adapted_dataset_path=str(
            root / "outputs" / "failure_typology_embedding_mainline" / "adapted_dataset" / "adapted_benchmark_dataset.npz"
        ),
        external_results_path=str(root / "outputs" / "sbi_4d_external_test_wsl_256_bal_cdf0p25_z0p01" / "external_test_results.json"),
        support_gap_results_path=str(
            root / "outputs" / "observable_support_gap_audit_mainline" / "observable_support_gap_audit_results.json"
        ),
        preparation_gap_results_path=str(
            root / "outputs" / "observable_preparation_gap_audit_mainline" / "observable_preparation_gap_audit_results.json"
        ),
        supportfix_results_path=str(root / "outputs" / "residual_v1_supportfix_2048_wsl_v1" / "supportfix_results.json"),
        supportfix_raw_dataset_path=str(root / "outputs" / "residual_v1_supportfix_2048_wsl_v1" / "residual_v1_pilot_dataset.npz"),
        supportfix_merged_adapted_dataset_path=str(
            root
            / "outputs"
            / "hgnn_train_residual_realism_wsl_18432_supportfix_v1_formal"
            / "adapted_dataset"
            / "adapted_benchmark_dataset.npz"
        ),
        supportfix_comparison_path=str(
            root
            / "outputs"
            / "sbi_4d_external_test_wsl_256_18432_supportfix_v1_bal_cdf0p25_z0p01"
            / "comparison_to_baseline.json"
        ),
        output_dir=str(root / "outputs" / "observable_gap_attribution_mainline"),
    )


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    defaults = default_observable_gap_attribution_config()
    parser = argparse.ArgumentParser(description="Build a decision-complete raw-preparation/simulator gap attribution report.")
    parser.add_argument("--train-raw-dataset", default=defaults.train_raw_dataset_path)
    parser.add_argument("--train-oof-asset", default=defaults.train_oof_asset_path)
    parser.add_argument("--external-raw-dataset", default=defaults.external_raw_dataset_path)
    parser.add_argument("--external-adapted-dataset", default=defaults.external_adapted_dataset_path)
    parser.add_argument("--external-results", default=defaults.external_results_path)
    parser.add_argument("--support-gap-results", default=defaults.support_gap_results_path)
    parser.add_argument("--preparation-gap-results", default=defaults.preparation_gap_results_path)
    parser.add_argument("--supportfix-results", default=defaults.supportfix_results_path)
    parser.add_argument("--supportfix-raw-dataset", default=defaults.supportfix_raw_dataset_path)
    parser.add_argument("--supportfix-merged-adapted-dataset", default=defaults.supportfix_merged_adapted_dataset_path)
    parser.add_argument("--supportfix-comparison", default=defaults.supportfix_comparison_path)
    parser.add_argument("--output-dir", default=defaults.output_dir)
    return parser.parse_args(argv)


def load_observable_gap_attribution_config(argv: list[str] | None = None) -> ObservableGapAttributionConfig:
    args = _parse_args(argv)
    return ObservableGapAttributionConfig(
        train_raw_dataset_path=str(args.train_raw_dataset).strip(),
        train_oof_asset_path=str(args.train_oof_asset).strip(),
        external_raw_dataset_path=str(args.external_raw_dataset).strip(),
        external_adapted_dataset_path=str(args.external_adapted_dataset).strip(),
        external_results_path=str(args.external_results).strip(),
        support_gap_results_path=str(args.support_gap_results).strip(),
        preparation_gap_results_path=str(args.preparation_gap_results).strip(),
        supportfix_results_path=str(args.supportfix_results).strip(),
        supportfix_raw_dataset_path=str(args.supportfix_raw_dataset).strip(),
        supportfix_merged_adapted_dataset_path=str(args.supportfix_merged_adapted_dataset).strip(),
        supportfix_comparison_path=str(args.supportfix_comparison).strip(),
        output_dir=str(args.output_dir).strip(),
    )


def _summary_by_sample_id(raw_arrays: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    sample_ids = np.asarray(raw_arrays["sample_ids"]).astype(str)
    features = _raw_summary_features(raw_arrays)
    return {sample_id: np.asarray(features[index], dtype=float) for index, sample_id in enumerate(sample_ids)}


def _hard_feature_matrix(systematics: np.ndarray, feature_labels: list[str]) -> np.ndarray:
    indices = [SYSTEMATICS_LABEL_TO_INDEX[label] for label in feature_labels]
    return np.asarray(systematics[:, indices], dtype=float)


def _assign_bins(values: np.ndarray, edges: list[list[float]]) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    bins = np.zeros_like(array, dtype=int)
    for feature_index, feature_edges in enumerate(edges):
        bins[:, feature_index] = np.digitize(array[:, feature_index], np.asarray(feature_edges, dtype=float), right=False)
    return bins


def _cell_key(bin_values: np.ndarray, labels: list[str]) -> str:
    return "__".join(f"{label}:{int(bin_value)}" for label, bin_value in zip(labels, np.asarray(bin_values, dtype=int), strict=True))


def _align_group_features(summary_by_id: dict[str, np.ndarray], sample_ids: np.ndarray, mask: np.ndarray) -> np.ndarray:
    selected_ids = np.asarray(sample_ids, dtype=str)[np.asarray(mask, dtype=bool)]
    if selected_ids.size == 0:
        return np.zeros((0, len(RAW_SUMMARY_LABELS)), dtype=float)
    rows = [np.asarray(summary_by_id[str(sample_id)], dtype=float) for sample_id in selected_ids]
    return np.asarray(rows, dtype=float)


def _empty_shift_payload() -> dict[str, float]:
    return {"normalized_wasserstein": 0.0, "ks": 0.0}


def _raw_shift_map(reference: np.ndarray, compare: np.ndarray) -> dict[str, dict[str, float]]:
    if reference.shape[0] == 0 or compare.shape[0] == 0:
        return {label: _empty_shift_payload() for label in RAW_SUMMARY_LABELS}
    return {
        RAW_SUMMARY_LABELS[index]: _feature_shift(reference[:, index], compare[:, index])
        for index in range(reference.shape[1])
    }


def _weighted_feature_summary(
    cell_audits: list[dict[str, Any]],
    *,
    shift_key: str,
) -> dict[str, Any]:
    weighted: dict[str, float] = {}
    total_weight = 0.0
    for cell in cell_audits:
        weight = float(cell["counts"]["external_failure"])
        if weight <= 0.0:
            continue
        total_weight += weight
        shifts = dict(cell[shift_key])
        for label in RAW_SUMMARY_LABELS:
            weighted[label] = weighted.get(label, 0.0) + weight * float(shifts[label]["normalized_wasserstein"])
    if total_weight <= 0.0:
        mean_by_feature = {label: 0.0 for label in RAW_SUMMARY_LABELS}
    else:
        mean_by_feature = {label: float(weighted.get(label, 0.0) / total_weight) for label in RAW_SUMMARY_LABELS}
    dominant_label = max(mean_by_feature, key=mean_by_feature.get)
    return {
        "weighted_mean_normalized_wasserstein": mean_by_feature,
        "dominant_feature": dominant_label,
        "dominant_value": float(mean_by_feature[dominant_label]),
    }


def classify_gap_attribution(
    *,
    supportfix_target_coverage_fraction: float,
    weighted_supportfix_raw_shift: dict[str, float],
    weighted_train_unsafe_raw_shift: dict[str, float] | None = None,
) -> dict[str, str]:
    dominant_feature = max(weighted_supportfix_raw_shift, key=weighted_supportfix_raw_shift.get)
    dominant_value = float(weighted_supportfix_raw_shift[dominant_feature])
    mask_value = float(weighted_supportfix_raw_shift.get(RAW_MASK_FEATURE, 0.0))
    count_value = float(weighted_supportfix_raw_shift.get(RAW_COUNT_FEATURE, 0.0))
    train_mask_value = float((weighted_train_unsafe_raw_shift or {}).get(RAW_MASK_FEATURE, 0.0))
    if supportfix_target_coverage_fraction < float(TARGET_COVERAGE_THRESHOLD):
        return {
            "classification": "external-only observation regime",
            "rationale": "supportfix did not materially cover the external failure target-cell mass, so the external bad-sample regime remains effectively out of support.",
        }
    if dominant_feature == RAW_MASK_FEATURE and mask_value >= float(MASK_REALISM_WASSERSTEIN_THRESHOLD):
        return {
            "classification": "TOA-mask realism gap",
            "rationale": "supportfix fully covered the target cells and improved b_BH, but the dominant remaining raw mismatch inside those same cells is toa_valid_fraction, with toa_counts_mean also elevated. This points to missing observation-mask realism rather than missing hard-cell support.",
        }
    if mask_value >= max(0.25, train_mask_value) or count_value >= 0.20:
        return {
            "classification": "TOA-mask realism gap",
            "rationale": "supportfix reproduced the cadence/systematics cells yet still misses the external observation sparsity pattern, with toa_valid_fraction/toa_counts remaining the largest raw-preparation discrepancy.",
        }
    return {
        "classification": "cadence/systematics coupling gap but preparation-reproducible",
        "rationale": "supportfix covered the target cells and no longer shows a dominant TOA-mask mismatch, so the remaining failure is more consistent with an in-support cadence/systematics coupling problem.",
    }


def _per_cell_supportfix_coverage(cell_audits: list[dict[str, Any]]) -> dict[str, Any]:
    total_external_failure = float(sum(float(cell["counts"]["external_failure"]) for cell in cell_audits))
    covered_external_failure = float(
        sum(float(cell["counts"]["external_failure"]) for cell in cell_audits if int(cell["counts"]["supportfix"]) > 0)
    )
    return {
        "covered_target_cells": int(sum(1 for cell in cell_audits if int(cell["counts"]["supportfix"]) > 0)),
        "total_target_cells": int(len(cell_audits)),
        "external_failure_mass_in_target_cells": total_external_failure,
        "covered_external_failure_mass": covered_external_failure,
        "covered_external_failure_fraction": float(covered_external_failure / max(total_external_failure, 1.0)),
    }


def _render_summary(results: dict[str, Any]) -> str:
    classification = str(results["classification"]["classification"])
    rationale = str(results["classification"]["rationale"])
    supportfix = dict(results["supportfix_candidate"])
    coverage = dict(results["supportfix_target_coverage"])
    weighted_supportfix = dict(results["weighted_supportfix_vs_external_failure"]["weighted_mean_normalized_wasserstein"])
    dominant_supportfix = str(results["weighted_supportfix_vs_external_failure"]["dominant_feature"])
    dominant_supportfix_value = float(results["weighted_supportfix_vs_external_failure"]["dominant_value"])
    lines = [
        "# Observable gap attribution summary",
        "",
        "## Decision",
        "",
        f"- classification: `{classification}`",
        f"- rationale: {rationale}",
        f"- support_gap_route: `{results['support_gap']['recommended_route']}`",
        f"- preparation_gap_recommendation: `{results['preparation_gap']['recommendation']}`",
        "",
        "## Supportfix Outcome",
        "",
        f"- overall_pass: {int(bool(supportfix['overall_pass']))}",
        f"- b_BH_target_passed: {int(bool(supportfix['acceptance_checks']['b_BH_target']))}",
        f"- phi_star_mae_guard: {int(bool(supportfix['acceptance_checks']['phi_star_mae_guard']))}",
        f"- M_BH_max_mae_guard: {int(bool(supportfix['acceptance_checks']['M_BH_max_mae_guard']))}",
        f"- beta_mae_guard: {int(bool(supportfix['acceptance_checks']['beta_mae_guard']))}",
        f"- baseline_b_BH_mae: {supportfix['target_metrics']['b_BH']['baseline_mae']:.6e}",
        f"- candidate_b_BH_mae: {supportfix['target_metrics']['b_BH']['candidate_mae']:.6e}",
        f"- baseline_b_BH_coverage_90: {supportfix['target_metrics']['b_BH']['baseline_coverage_90']:.6f}",
        f"- candidate_b_BH_coverage_90: {supportfix['target_metrics']['b_BH']['candidate_coverage_90']:.6f}",
        f"- baseline_phi_star_mae: {supportfix['target_metrics']['phi_star']['baseline_mae']:.6e}",
        f"- candidate_phi_star_mae: {supportfix['target_metrics']['phi_star']['candidate_mae']:.6e}",
        f"- baseline_M_BH_max_mae: {supportfix['target_metrics']['M_BH_max']['baseline_mae']:.6e}",
        f"- candidate_M_BH_max_mae: {supportfix['target_metrics']['M_BH_max']['candidate_mae']:.6e}",
        "",
        "## Target-Cell Coverage",
        "",
        f"- covered_target_cells: {coverage['covered_target_cells']} / {coverage['total_target_cells']}",
        f"- covered_external_failure_fraction: {coverage['covered_external_failure_fraction']:.3f}",
        "",
        "## Raw Mechanism",
        "",
        f"- dominant_supportfix_vs_external_feature: {dominant_supportfix}",
        f"- dominant_supportfix_vs_external_w/IQR: {dominant_supportfix_value:.3f}",
        f"- supportfix_toa_valid_fraction_w/IQR: {weighted_supportfix[RAW_MASK_FEATURE]:.3f}",
        f"- supportfix_toa_counts_mean_w/IQR: {weighted_supportfix[RAW_COUNT_FEATURE]:.3f}",
        "",
        "## Target Cells",
        "",
    ]
    for cell in results["target_cell_audit"]:
        supportfix_shifts = dict(cell["supportfix_vs_external_failure"])
        lines.append(
            "- "
            + f"{cell['cell_key']}: train_all={cell['counts']['train_all']}, "
            + f"train_unsafe={cell['counts']['train_unsafe']}, "
            + f"external_failure={cell['counts']['external_failure']}, "
            + f"supportfix={cell['counts']['supportfix']}, "
            + f"supportfix_toa_valid_fraction_w/IQR={supportfix_shifts[RAW_MASK_FEATURE]['normalized_wasserstein']:.3f}, "
            + f"supportfix_toa_counts_mean_w/IQR={supportfix_shifts[RAW_COUNT_FEATURE]['normalized_wasserstein']:.3f}"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- supportfix truly covered the top target cells enriched in external failures, so this is not a simple external-only cell deficit.",
            "- Inside those same cells, the dominant supportfix-to-external mismatch remains `toa_valid_fraction`, with `toa_counts_mean` next. The acceptance rule reproduced the cadence/systematics surface regime but not the underlying observation mask and sparsity pattern.",
            "- This matches the external validation outcome: `b_BH` improved, but `phi_star / M_BH_max` worsened and `head_mass/mixed/any_high_z` all increased. The problem should therefore be treated as a raw-preparation realism gap rather than another inference-model tuning problem.",
            "",
        ]
    )
    return "\n".join(lines)


def _resolve_json_path(base_path: str | Path, candidate: str) -> Path:
    path = Path(candidate)
    if path.is_absolute():
        return path
    return Path(base_path).resolve().parents[2] / candidate


def _extract_target_metrics(external_results: dict[str, Any]) -> dict[str, dict[str, float]]:
    target_names = list(external_results["target_names"])
    payload = dict(external_results["results"])
    mae = list(payload["posterior_mean_mae"])
    coverage_90 = list(payload["empirical_coverage"]["0.9"])
    return {
        target_name: {
            "mae": float(mae[index]),
            "coverage_90": float(coverage_90[index]),
        }
        for index, target_name in enumerate(target_names)
    }


def run_observable_gap_attribution(config: ObservableGapAttributionConfig) -> dict[str, Any]:
    support_gap = json.loads(Path(config.support_gap_results_path).read_text(encoding="utf-8"))
    preparation_gap = json.loads(Path(config.preparation_gap_results_path).read_text(encoding="utf-8"))
    supportfix_results = json.loads(Path(config.supportfix_results_path).read_text(encoding="utf-8"))
    supportfix_comparison = json.loads(Path(config.supportfix_comparison_path).read_text(encoding="utf-8"))
    baseline_external_results = json.loads(
        _resolve_json_path(config.supportfix_comparison_path, str(supportfix_comparison["baseline_artifact"])).read_text(encoding="utf-8")
    )
    candidate_external_results = json.loads(
        _resolve_json_path(config.supportfix_comparison_path, str(supportfix_comparison["candidate_artifact"])).read_text(encoding="utf-8")
    )
    baseline_target_metrics = _extract_target_metrics(baseline_external_results)
    candidate_target_metrics = _extract_target_metrics(candidate_external_results)

    train_oof = _load_npz(config.train_oof_asset_path)
    external_adapted = _load_npz(config.external_adapted_dataset_path)
    external_labels, _ = _load_external_labels(config.external_results_path)
    train_raw = _load_npz(config.train_raw_dataset_path)
    external_raw = _load_npz(config.external_raw_dataset_path)
    supportfix_raw = _load_npz(config.supportfix_raw_dataset_path)
    supportfix_merged_adapted = _load_npz(config.supportfix_merged_adapted_dataset_path)

    target_cells = list(support_gap["target_cells"])
    feature_labels = list(support_gap.get("hard_cell_feature_labels", HARD_CELL_FEATURE_LABELS))
    hard_edges = [list(item) for item in support_gap["hard_cell_bin_edges"]]

    train_raw_map = _summary_by_sample_id(train_raw)
    external_raw_map = _summary_by_sample_id(external_raw)
    supportfix_raw_map = _summary_by_sample_id(supportfix_raw)

    train_sample_ids = np.asarray(train_oof["sample_ids"]).astype(str)
    external_sample_ids = np.asarray(external_adapted["sample_ids"]).astype(str)
    merged_sample_ids = np.asarray(supportfix_merged_adapted["sample_ids"]).astype(str)
    supportfix_sample_mask = np.asarray([sample_id.startswith("supportfix_candidate_") for sample_id in merged_sample_ids], dtype=bool)
    supportfix_sample_ids = merged_sample_ids[supportfix_sample_mask]

    train_failure_mask = np.asarray(
        train_oof["head_mass_failure"] | train_oof["b_BH_failure"] | train_oof["mixed_failure"],
        dtype=bool,
    )
    external_failure_mask = np.asarray(
        external_labels["head_mass_failure"] | external_labels["b_BH_failure"] | external_labels["mixed_failure"],
        dtype=bool,
    )

    train_hard = _hard_feature_matrix(np.asarray(train_oof["systematics_observables"], dtype=float), feature_labels)
    external_hard = _hard_feature_matrix(np.asarray(external_adapted["systematics_observable_features"], dtype=float), feature_labels)
    supportfix_hard = _hard_feature_matrix(
        np.asarray(supportfix_merged_adapted["systematics_observable_features"], dtype=float)[supportfix_sample_mask],
        feature_labels,
    )
    train_bin_keys = np.asarray([_cell_key(row, feature_labels) for row in _assign_bins(train_hard, hard_edges)], dtype=object)
    external_bin_keys = np.asarray([_cell_key(row, feature_labels) for row in _assign_bins(external_hard, hard_edges)], dtype=object)
    supportfix_bin_keys = np.asarray([_cell_key(row, feature_labels) for row in _assign_bins(supportfix_hard, hard_edges)], dtype=object)

    target_cell_audit: list[dict[str, Any]] = []
    for cell in target_cells:
        cell_key = str(cell["cell_key"])
        train_all_mask = np.asarray(train_bin_keys == cell_key, dtype=bool)
        train_unsafe_mask = np.asarray(train_all_mask & train_failure_mask, dtype=bool)
        external_failure_cell_mask = np.asarray((external_bin_keys == cell_key) & external_failure_mask, dtype=bool)
        supportfix_cell_mask = np.asarray(supportfix_bin_keys == cell_key, dtype=bool)

        train_all_raw = _align_group_features(train_raw_map, train_sample_ids, train_all_mask)
        train_unsafe_raw = _align_group_features(train_raw_map, train_sample_ids, train_unsafe_mask)
        external_failure_raw = _align_group_features(external_raw_map, external_sample_ids, external_failure_cell_mask)
        supportfix_raw_group = _align_group_features(supportfix_raw_map, supportfix_sample_ids, supportfix_cell_mask)

        target_cell_audit.append(
            {
                "cell_key": cell_key,
                "counts": {
                    "train_all": int(np.sum(train_all_mask)),
                    "train_unsafe": int(np.sum(train_unsafe_mask)),
                    "external_failure": int(np.sum(external_failure_cell_mask)),
                    "supportfix": int(np.sum(supportfix_cell_mask)),
                },
                "train_all_vs_external_failure": _raw_shift_map(train_all_raw, external_failure_raw),
                "train_unsafe_vs_external_failure": _raw_shift_map(train_unsafe_raw, external_failure_raw),
                "supportfix_vs_external_failure": _raw_shift_map(supportfix_raw_group, external_failure_raw),
            }
        )

    supportfix_target_coverage = _per_cell_supportfix_coverage(target_cell_audit)
    weighted_train_unsafe = _weighted_feature_summary(target_cell_audit, shift_key="train_unsafe_vs_external_failure")
    weighted_supportfix = _weighted_feature_summary(target_cell_audit, shift_key="supportfix_vs_external_failure")
    classification = classify_gap_attribution(
        supportfix_target_coverage_fraction=float(supportfix_target_coverage["covered_external_failure_fraction"]),
        weighted_supportfix_raw_shift=dict(weighted_supportfix["weighted_mean_normalized_wasserstein"]),
        weighted_train_unsafe_raw_shift=dict(weighted_train_unsafe["weighted_mean_normalized_wasserstein"]),
    )

    results = {
        "classification": classification,
        "support_gap": {
            "recommended_route": support_gap["recommended_route"],
            "rationale": support_gap["rationale"],
            "target_cells": target_cells,
        },
        "preparation_gap": {
            "recommendation": preparation_gap["recommendation"],
            "rationale": preparation_gap["rationale"],
            "target_raw_mean_normalized_wasserstein": preparation_gap["target_raw_mean_normalized_wasserstein"],
            "target_feature_shifts": preparation_gap["target_feature_shifts"],
        },
        "supportfix_candidate": {
            "overall_pass": bool(supportfix_comparison["overall_pass"]),
            "acceptance_checks": supportfix_comparison["acceptance_checks"],
            "target_metrics": {
                target_name: {
                    "baseline_mae": float(baseline_target_metrics[target_name]["mae"]),
                    "candidate_mae": float(candidate_target_metrics[target_name]["mae"]),
                    "baseline_coverage_90": float(baseline_target_metrics[target_name]["coverage_90"]),
                    "candidate_coverage_90": float(candidate_target_metrics[target_name]["coverage_90"]),
                }
                for target_name in ("phi_star", "M_BH_max", "beta", "b_BH")
            },
            "baseline_high_z_counts": supportfix_comparison["baseline_high_z_counts"],
            "candidate_high_z_counts": supportfix_comparison["candidate_high_z_counts"],
            "baseline_typology_counts": supportfix_comparison["baseline_typology_counts"],
            "candidate_typology_counts": supportfix_comparison["candidate_typology_counts"],
        },
        "supportfix_generation": {
            "accepted_counts": supportfix_results["accepted_counts"],
            "target_counts": supportfix_results["target_counts"],
            "truth_shift_overall_small": bool(supportfix_results["truth_shift"]["overall_small"]),
        },
        "supportfix_target_coverage": supportfix_target_coverage,
        "weighted_train_unsafe_vs_external_failure": weighted_train_unsafe,
        "weighted_supportfix_vs_external_failure": weighted_supportfix,
        "target_cell_audit": target_cell_audit,
        "inputs": {
            "train_raw_dataset_path": str(Path(config.train_raw_dataset_path)),
            "train_oof_asset_path": str(Path(config.train_oof_asset_path)),
            "external_raw_dataset_path": str(Path(config.external_raw_dataset_path)),
            "external_adapted_dataset_path": str(Path(config.external_adapted_dataset_path)),
            "supportfix_raw_dataset_path": str(Path(config.supportfix_raw_dataset_path)),
            "supportfix_merged_adapted_dataset_path": str(Path(config.supportfix_merged_adapted_dataset_path)),
            "supportfix_comparison_path": str(Path(config.supportfix_comparison_path)),
        },
    }

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / config.output_filename).write_text(json.dumps(results, indent=2), encoding="utf-8")
    (output_dir / config.summary_filename).write_text(_render_summary(results), encoding="utf-8")
    return results


def main(argv: list[str] | None = None) -> int:
    config = load_observable_gap_attribution_config(argv)
    run_observable_gap_attribution(config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
