from __future__ import annotations

from dataclasses import dataclass
import argparse
import csv
import itertools
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

from .io import write_output


TARGET_PARAM_NAMES: tuple[str, str, str, str] = ("phi_star", "M_BH_max", "beta", "b_BH")
SOURCE_FAILURE_LABELS: tuple[str, ...] = ("b_BH_failure", "head_mass_failure", "mixed_failure")

MARGINAL_SMALL_WASSERSTEIN_MAX = 0.10
MARGINAL_SMALL_KS_MAX = 0.08
MARGINAL_SMALL_TAIL_DELTA_MAX = 0.03

MARGINAL_MATERIAL_WASSERSTEIN_MIN = 0.15
MARGINAL_MATERIAL_KS_MIN = 0.12
MARGINAL_MATERIAL_TAIL_DELTA_MIN = 0.05

JOINT_SMALL_L1_MAX = 0.15
JOINT_SMALL_DELTA_RHO_MAX = 0.10

JOINT_MATERIAL_L1_MIN = 0.25
JOINT_MATERIAL_DELTA_RHO_MIN = 0.15
JOINT_MATERIAL_CELL_RATIO_MIN = 2.5
JOINT_MATERIAL_CELL_RATE_MIN = 0.015


@dataclass(frozen=True)
class AuditDatasetSpec:
    label: str
    dataset_path: str
    dataset_index_path: str


@dataclass(frozen=True)
class TruthShiftAuditConfig:
    baseline_dataset_path: str
    baseline_dataset_index_path: str
    oof_asset_path: str
    compare_specs: tuple[AuditDatasetSpec, ...]
    output_dir: str
    output_filename: str = "truth_shift_audit_results.json"
    summary_filename: str = "truth_shift_audit_summary.md"
    top_cells_filename: str = "truth_shift_top_cells.csv"


def _default_compare_specs() -> tuple[AuditDatasetSpec, ...]:
    return (
        AuditDatasetSpec(
            label="densify_wsl_v1",
            dataset_path=r"outputs\residual_v1_targeted_densify_4096_wsl_v1\targeted_dataset\residual_v1_pilot_targeted_densified_dataset.npz",
            dataset_index_path=r"outputs\residual_v1_targeted_densify_4096_wsl_v1\targeted_dataset\dataset_index.json",
        ),
        AuditDatasetSpec(
            label="merged_targeted_v1",
            dataset_path=r"outputs\residual_v1_realism_wsl_20480_targeted_v1\residual_v1_pilot_dataset_merged.npz",
            dataset_index_path=r"outputs\residual_v1_realism_wsl_20480_targeted_v1\dataset_index_merged.json",
        ),
        AuditDatasetSpec(
            label="densify_wsl_v2",
            dataset_path=r"outputs\residual_v1_targeted_densify_4096_wsl_v2\targeted_dataset\residual_v1_pilot_targeted_densified_dataset.npz",
            dataset_index_path=r"outputs\residual_v1_targeted_densify_4096_wsl_v2\targeted_dataset\dataset_index.json",
        ),
        AuditDatasetSpec(
            label="merged_targeted_v2",
            dataset_path=r"outputs\residual_v1_realism_wsl_20480_targeted_v2\residual_v1_pilot_dataset_merged.npz",
            dataset_index_path=r"outputs\residual_v1_realism_wsl_20480_targeted_v2\dataset_index_merged.json",
        ),
    )


def default_truth_shift_audit_config() -> TruthShiftAuditConfig:
    return TruthShiftAuditConfig(
        baseline_dataset_path=r"outputs\residual_v1_realism_wsl_16384\residual_v1_pilot_dataset_merged.npz",
        baseline_dataset_index_path=r"outputs\residual_v1_realism_wsl_16384\dataset_index_merged.json",
        oof_asset_path=r"outputs\sbi_4d_routed_specialist_wsl_16384_bal_v1\oof_failure_asset.npz",
        compare_specs=_default_compare_specs(),
        output_dir=r"outputs\truth_shift_audit_20480_targeted_v1_v2",
    )


def _parse_compare_spec(raw_value: str) -> AuditDatasetSpec:
    token = raw_value.strip()
    if not token:
        raise ValueError("Expected a non-empty compare spec.")
    if "=" not in token or "::" not in token:
        raise ValueError(
            "Compare spec must use 'label=dataset_path::dataset_index_path'."
        )
    label, payload = token.split("=", 1)
    dataset_path, dataset_index_path = payload.split("::", 1)
    return AuditDatasetSpec(
        label=label.strip(),
        dataset_path=dataset_path.strip(),
        dataset_index_path=dataset_index_path.strip(),
    )


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    defaults = default_truth_shift_audit_config()
    parser = argparse.ArgumentParser(description="Audit truth-distribution drift between baseline 16k and targeted 20.48k datasets.")
    parser.add_argument("--baseline-dataset", default=defaults.baseline_dataset_path)
    parser.add_argument("--baseline-index", default=defaults.baseline_dataset_index_path)
    parser.add_argument("--oof-asset", default=defaults.oof_asset_path)
    parser.add_argument("--compare-spec", action="append", default=None, help="label=dataset_path::dataset_index_path")
    parser.add_argument("--output-dir", default=defaults.output_dir)
    return parser.parse_args(argv)


def load_truth_shift_audit_config(argv: list[str] | None = None) -> TruthShiftAuditConfig:
    args = _parse_args(argv)
    compare_specs = tuple(_default_compare_specs() if not args.compare_spec else (_parse_compare_spec(item) for item in args.compare_spec))
    return TruthShiftAuditConfig(
        baseline_dataset_path=str(args.baseline_dataset).strip(),
        baseline_dataset_index_path=str(args.baseline_index).strip(),
        oof_asset_path=str(args.oof_asset).strip(),
        compare_specs=tuple(compare_specs),
        output_dir=str(args.output_dir).strip(),
    )


def extract_target_truth_matrix(raw_arrays: dict[str, np.ndarray], *, target_names: tuple[str, ...] = TARGET_PARAM_NAMES) -> np.ndarray:
    if "core_parameter_names" not in raw_arrays or "core_parameters" not in raw_arrays:
        raise KeyError("Dataset must contain 'core_parameter_names' and 'core_parameters'.")
    core_parameter_names = [str(item) for item in np.asarray(raw_arrays["core_parameter_names"]).tolist()]
    core_parameters = np.asarray(raw_arrays["core_parameters"], dtype=float)
    if core_parameters.ndim != 2:
        raise ValueError(f"Expected core_parameters to be 2D, got shape {core_parameters.shape}.")
    columns: list[int] = []
    for target_name in target_names:
        if target_name not in core_parameter_names:
            raise KeyError(f"Target parameter {target_name!r} not found in core_parameter_names.")
        columns.append(int(core_parameter_names.index(target_name)))
    return np.asarray(core_parameters[:, columns], dtype=float)


def _safe_divide(numerator: float, denominator: float) -> float:
    if abs(denominator) <= 1.0e-12:
        return 0.0
    return float(numerator / denominator)


def _safe_quantile(values: np.ndarray, q: float) -> float:
    return float(np.quantile(np.asarray(values, dtype=float), q))


def _summarize_marginal(
    baseline_values: np.ndarray,
    compare_values: np.ndarray,
) -> dict[str, float]:
    baseline = np.asarray(baseline_values, dtype=float)
    compare = np.asarray(compare_values, dtype=float)
    baseline_mean = float(np.mean(baseline))
    baseline_std = float(np.std(baseline))
    baseline_median = float(np.median(baseline))
    baseline_iqr = float(_safe_quantile(baseline, 0.75) - _safe_quantile(baseline, 0.25))
    compare_mean = float(np.mean(compare))
    compare_std = float(np.std(compare))
    compare_median = float(np.median(compare))
    compare_iqr = float(_safe_quantile(compare, 0.75) - _safe_quantile(compare, 0.25))
    q10 = _safe_quantile(baseline, 0.10)
    q90 = _safe_quantile(baseline, 0.90)
    ks_statistic = float(stats.ks_2samp(baseline, compare, alternative="two-sided", mode="auto").statistic)
    wasserstein = float(stats.wasserstein_distance(baseline, compare))
    return {
        "baseline_mean": baseline_mean,
        "baseline_std": baseline_std,
        "baseline_median": baseline_median,
        "baseline_iqr": baseline_iqr,
        "compare_mean": compare_mean,
        "compare_std": compare_std,
        "compare_median": compare_median,
        "compare_iqr": compare_iqr,
        "mean_shift_over_baseline_std": _safe_divide(compare_mean - baseline_mean, baseline_std),
        "median_shift_over_baseline_iqr": _safe_divide(compare_median - baseline_median, baseline_iqr),
        "std_ratio": _safe_divide(compare_std, baseline_std if baseline_std > 0.0 else 1.0),
        "normalized_wasserstein": _safe_divide(wasserstein, baseline_iqr if baseline_iqr > 0.0 else 1.0),
        "ks_statistic": ks_statistic,
        "tail_mass_delta_low": float(np.mean(compare < q10) - 0.10),
        "tail_mass_delta_high": float(np.mean(compare > q90) - 0.10),
    }


def _pearson(values: np.ndarray, other: np.ndarray) -> float:
    a = np.asarray(values, dtype=float)
    b = np.asarray(other, dtype=float)
    if np.std(a) <= 1.0e-12 or np.std(b) <= 1.0e-12:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def _spearman(values: np.ndarray, other: np.ndarray) -> float:
    a = np.asarray(values, dtype=float)
    b = np.asarray(other, dtype=float)
    if np.std(a) <= 1.0e-12 or np.std(b) <= 1.0e-12:
        return 0.0
    correlation = stats.spearmanr(a, b).correlation
    if correlation is None or math.isnan(float(correlation)):
        return 0.0
    return float(correlation)


def _pairwise_joint_metrics(
    baseline_truth: np.ndarray,
    compare_truth: np.ndarray,
    *,
    target_names: tuple[str, ...],
) -> dict[str, dict[str, float]]:
    metrics: dict[str, dict[str, float]] = {}
    for left_index, right_index in itertools.combinations(range(len(target_names)), 2):
        left_name = target_names[left_index]
        right_name = target_names[right_index]
        label = f"{left_name}__{right_name}"
        base_left = baseline_truth[:, left_index]
        base_right = baseline_truth[:, right_index]
        compare_left = compare_truth[:, left_index]
        compare_right = compare_truth[:, right_index]
        baseline_pearson = _pearson(base_left, base_right)
        compare_pearson = _pearson(compare_left, compare_right)
        baseline_spearman = _spearman(base_left, base_right)
        compare_spearman = _spearman(compare_left, compare_right)
        metrics[label] = {
            "baseline_pearson": baseline_pearson,
            "compare_pearson": compare_pearson,
            "delta_pearson": compare_pearson - baseline_pearson,
            "baseline_spearman": baseline_spearman,
            "compare_spearman": compare_spearman,
            "delta_spearman": compare_spearman - baseline_spearman,
        }
    return metrics


def _tertile_edges(values: np.ndarray) -> tuple[float, float]:
    array = np.asarray(values, dtype=float)
    return (
        float(np.quantile(array, 1.0 / 3.0)),
        float(np.quantile(array, 2.0 / 3.0)),
    )


def _assign_tertile_bins(values: np.ndarray, *, lower: float, upper: float) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    bins = np.zeros(array.shape[0], dtype=int)
    bins[array >= lower] = 1
    bins[array >= upper] = 2
    return bins


def compute_occupancy_metrics(
    baseline_truth: np.ndarray,
    compare_truth: np.ndarray,
    *,
    target_names: tuple[str, ...] = TARGET_PARAM_NAMES,
) -> dict[str, Any]:
    baseline = np.asarray(baseline_truth, dtype=float)
    compare = np.asarray(compare_truth, dtype=float)
    if baseline.ndim != 2 or compare.ndim != 2 or baseline.shape[1] != compare.shape[1]:
        raise ValueError("Expected baseline and compare truth arrays with matching 2D shapes.")
    edges = [_tertile_edges(baseline[:, index]) for index in range(baseline.shape[1])]
    baseline_bins = np.stack(
        [_assign_tertile_bins(baseline[:, index], lower=edge[0], upper=edge[1]) for index, edge in enumerate(edges)],
        axis=1,
    )
    compare_bins = np.stack(
        [_assign_tertile_bins(compare[:, index], lower=edge[0], upper=edge[1]) for index, edge in enumerate(edges)],
        axis=1,
    )
    dims = tuple(3 for _ in range(baseline.shape[1]))
    baseline_linear = np.ravel_multi_index(baseline_bins.T, dims=dims)
    compare_linear = np.ravel_multi_index(compare_bins.T, dims=dims)
    baseline_counts = np.bincount(baseline_linear, minlength=int(np.prod(dims))).astype(float)
    compare_counts = np.bincount(compare_linear, minlength=int(np.prod(dims))).astype(float)
    baseline_rates = baseline_counts / max(1.0, float(np.sum(baseline_counts)))
    compare_rates = compare_counts / max(1.0, float(np.sum(compare_counts)))
    cell_rows: list[dict[str, Any]] = []
    for flat_index in range(int(np.prod(dims))):
        bins = np.unravel_index(flat_index, dims)
        cell_key = "_".join(f"{target_names[index]}{int(bin_index)}" for index, bin_index in enumerate(bins))
        base_rate = float(baseline_rates[flat_index])
        compare_rate = float(compare_rates[flat_index])
        ratio = math.inf if base_rate <= 1.0e-12 and compare_rate > 0.0 else _safe_divide(compare_rate, base_rate if base_rate > 0.0 else 1.0)
        row = {
            "cell_key": cell_key,
            "base_rate": base_rate,
            "compare_rate": compare_rate,
            "delta_rate": compare_rate - base_rate,
            "rate_ratio": ratio,
        }
        for index, bin_index in enumerate(bins):
            row[f"{target_names[index]}_bin"] = int(bin_index)
        cell_rows.append(row)
    cell_rows.sort(key=lambda item: (float(item["delta_rate"]), float(item["compare_rate"])), reverse=True)
    return {
        "edges": {
            target_names[index]: [float(edge[0]), float(edge[1])]
            for index, edge in enumerate(edges)
        },
        "l1_drift": float(np.sum(np.abs(compare_rates - baseline_rates))),
        "cell_rows": cell_rows,
    }


def _marginal_classification(metrics: dict[str, dict[str, float]]) -> dict[str, Any]:
    small = True
    material = False
    for result in metrics.values():
        if (
            float(result["normalized_wasserstein"]) > MARGINAL_SMALL_WASSERSTEIN_MAX
            or float(result["ks_statistic"]) > MARGINAL_SMALL_KS_MAX
            or abs(float(result["tail_mass_delta_low"])) > MARGINAL_SMALL_TAIL_DELTA_MAX
            or abs(float(result["tail_mass_delta_high"])) > MARGINAL_SMALL_TAIL_DELTA_MAX
        ):
            small = False
        if (
            float(result["normalized_wasserstein"]) > MARGINAL_MATERIAL_WASSERSTEIN_MIN
            or float(result["ks_statistic"]) > MARGINAL_MATERIAL_KS_MIN
            or abs(float(result["tail_mass_delta_low"])) > MARGINAL_MATERIAL_TAIL_DELTA_MIN
            or abs(float(result["tail_mass_delta_high"])) > MARGINAL_MATERIAL_TAIL_DELTA_MIN
        ):
            material = True
    return {"small": bool(small), "material": bool(material)}


def _joint_classification(
    pairwise_metrics: dict[str, dict[str, float]],
    occupancy_metrics: dict[str, Any],
) -> dict[str, Any]:
    small = float(occupancy_metrics["l1_drift"]) <= JOINT_SMALL_L1_MAX
    material = float(occupancy_metrics["l1_drift"]) > JOINT_MATERIAL_L1_MIN
    for result in pairwise_metrics.values():
        delta = max(abs(float(result["delta_pearson"])), abs(float(result["delta_spearman"])))
        if delta > JOINT_SMALL_DELTA_RHO_MAX:
            small = False
        if delta > JOINT_MATERIAL_DELTA_RHO_MIN:
            material = True
    for row in occupancy_metrics["cell_rows"]:
        if float(row["compare_rate"]) >= JOINT_MATERIAL_CELL_RATE_MIN:
            if float(row["base_rate"]) <= 1.0e-12 or float(row["rate_ratio"]) > JOINT_MATERIAL_CELL_RATIO_MIN:
                material = True
                break
    return {"small": bool(small), "material": bool(material)}


def _load_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _load_dataset_arrays(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=True) as handle:
        return {key: handle[key] for key in handle.files}


def _align_records(
    sample_ids: np.ndarray,
    dataset_index_path: str | Path,
) -> list[dict[str, Any] | None]:
    payload = _load_json(dataset_index_path)
    records_raw = payload.get("sample_records") if isinstance(payload, dict) else None
    if not isinstance(records_raw, list):
        return [None for _ in range(int(sample_ids.shape[0]))]
    record_by_id = {
        str(record.get("sample_id")): dict(record)
        for record in records_raw
        if isinstance(record, dict) and record.get("sample_id") is not None
    }
    return [record_by_id.get(str(sample_id)) for sample_id in sample_ids.tolist()]


def infer_source_failure_labels(oof_asset: dict[str, np.ndarray]) -> dict[str, str]:
    sample_ids = [str(item) for item in np.asarray(oof_asset["sample_ids"]).tolist()]
    labels: dict[str, str] = {}
    b_mask = np.asarray(oof_asset.get("b_BH_failure", np.zeros(len(sample_ids), dtype=int)), dtype=int).astype(bool)
    head_mask = np.asarray(oof_asset.get("head_mass_failure", np.zeros(len(sample_ids), dtype=int)), dtype=int).astype(bool)
    mixed_mask = np.asarray(oof_asset.get("mixed_failure", np.zeros(len(sample_ids), dtype=int)), dtype=int).astype(bool)
    beta_mask = np.asarray(oof_asset.get("beta_only_failure", np.zeros(len(sample_ids), dtype=int)), dtype=int).astype(bool)
    for index, sample_id in enumerate(sample_ids):
        if mixed_mask[index]:
            label = "mixed_failure"
        elif head_mask[index]:
            label = "head_mass_failure"
        elif b_mask[index]:
            label = "b_BH_failure"
        elif beta_mask[index]:
            label = "beta_only_failure"
        else:
            label = "other_or_intermediate"
        labels[sample_id] = label
    return labels


def resolve_record_failure_label(record: dict[str, Any] | None, source_failure_labels: dict[str, str]) -> str | None:
    if not isinstance(record, dict):
        return None
    explicit = record.get("densification_failure_target")
    if isinstance(explicit, str) and explicit.strip():
        return explicit.strip()
    source_sample_id = record.get("source_sample_id")
    if source_sample_id is None:
        return None
    return source_failure_labels.get(str(source_sample_id))


def _records_with_source_labels(
    truth: np.ndarray,
    records: list[dict[str, Any] | None],
    source_failure_labels: dict[str, str],
    *,
    target_names: tuple[str, ...],
) -> dict[str, Any]:
    subset_indices: list[int] = []
    subset_labels: list[str] = []
    for index, record in enumerate(records):
        label = resolve_record_failure_label(record, source_failure_labels)
        if label is None:
            continue
        subset_indices.append(index)
        subset_labels.append(label)
    label_counts: dict[str, int] = {}
    label_marginals: dict[str, dict[str, dict[str, float]]] = {}
    cell_counts: dict[str, int] = {}
    cell_marginals: dict[str, dict[str, float]] = {}
    if subset_indices:
        subset_truth = truth[np.asarray(subset_indices, dtype=int)]
        for label in sorted(set(subset_labels)):
            mask = np.asarray([item == label for item in subset_labels], dtype=bool)
            label_truth = subset_truth[mask]
            label_counts[label] = int(np.sum(mask))
            label_marginals[label] = {
                target_name: {
                    "mean": float(np.mean(label_truth[:, target_index])),
                    "median": float(np.median(label_truth[:, target_index])),
                    "q10": float(np.quantile(label_truth[:, target_index], 0.10)),
                    "q90": float(np.quantile(label_truth[:, target_index], 0.90)),
                }
                for target_index, target_name in enumerate(target_names)
            }
        for subset_index, record in zip(subset_indices, (records[index] for index in subset_indices)):
            if not isinstance(record, dict):
                continue
            cell_key = record.get("densification_cell")
            if not isinstance(cell_key, str) or not cell_key.strip():
                continue
            cell_key = cell_key.strip()
            cell_counts[cell_key] = int(cell_counts.get(cell_key, 0) + 1)
        for cell_key in sorted(cell_counts):
            cell_indices = [
                subset_index
                for subset_index in subset_indices
                if isinstance(records[subset_index], dict) and str(records[subset_index].get("densification_cell", "")).strip() == cell_key
            ]
            if not cell_indices:
                continue
            cell_truth = truth[np.asarray(cell_indices, dtype=int)]
            cell_marginals[cell_key] = {
                target_name: float(np.mean(cell_truth[:, target_index]))
                for target_index, target_name in enumerate(target_names)
            }
    return {
        "subset_n": int(len(subset_indices)),
        "label_counts": label_counts,
        "label_marginals": label_marginals,
        "cell_counts": cell_counts,
        "cell_mean_truth": cell_marginals,
    }


def _dataset_truth_and_records(spec: AuditDatasetSpec | tuple[str, str], *, dataset_index_path: str | None = None) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any] | None]]:
    if isinstance(spec, AuditDatasetSpec):
        dataset_path = spec.dataset_path
        dataset_index_path = spec.dataset_index_path
    else:
        dataset_path = spec[0]
    arrays = _load_dataset_arrays(dataset_path)
    truth = extract_target_truth_matrix(arrays)
    sample_ids = np.asarray(arrays["sample_ids"])
    records = _align_records(sample_ids, dataset_index_path) if dataset_index_path is not None else [None for _ in range(int(sample_ids.shape[0]))]
    return truth, sample_ids, records


def _audit_compare_dataset(
    baseline_truth: np.ndarray,
    compare_truth: np.ndarray,
    compare_records: list[dict[str, Any] | None],
    *,
    label: str,
    source_failure_labels: dict[str, str],
    target_names: tuple[str, ...],
) -> dict[str, Any]:
    marginal_metrics = {
        target_name: _summarize_marginal(baseline_truth[:, target_index], compare_truth[:, target_index])
        for target_index, target_name in enumerate(target_names)
    }
    pairwise_metrics = _pairwise_joint_metrics(baseline_truth, compare_truth, target_names=target_names)
    occupancy_metrics = compute_occupancy_metrics(baseline_truth, compare_truth, target_names=target_names)
    marginal_classification = _marginal_classification(marginal_metrics)
    joint_classification = _joint_classification(pairwise_metrics, occupancy_metrics)
    if marginal_classification["small"] and joint_classification["small"]:
        overall = "small"
    elif marginal_classification["material"] and joint_classification["material"]:
        overall = "material_both"
    elif marginal_classification["material"]:
        overall = "material_marginal"
    elif joint_classification["material"]:
        overall = "material_joint"
    else:
        overall = "intermediate"
    return {
        "label": label,
        "n_samples": int(compare_truth.shape[0]),
        "marginal_metrics": marginal_metrics,
        "pairwise_metrics": pairwise_metrics,
        "occupancy_metrics": {
            "edges": occupancy_metrics["edges"],
            "l1_drift": occupancy_metrics["l1_drift"],
            "top_shifted_cells": occupancy_metrics["cell_rows"][:10],
        },
        "source_failure_summary": _records_with_source_labels(
            compare_truth,
            compare_records,
            source_failure_labels,
            target_names=target_names,
        ),
        "classification": {
            "marginal_small": marginal_classification["small"],
            "marginal_material": marginal_classification["material"],
            "joint_small": joint_classification["small"],
            "joint_material": joint_classification["material"],
            "overall": overall,
        },
    }


def _write_top_cells_csv(compare_results: list[dict[str, Any]], output_path: Path) -> None:
    rows: list[dict[str, Any]] = []
    for result in compare_results:
        for row in result["occupancy_metrics"]["top_shifted_cells"]:
            rows.append(
                {
                    "compare_label": result["label"],
                    **row,
                }
            )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "compare_label",
        "cell_key",
        "base_rate",
        "compare_rate",
        "delta_rate",
        "rate_ratio",
        "phi_star_bin",
        "M_BH_max_bin",
        "beta_bin",
        "b_BH_bin",
    ]
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _write_summary(result: dict[str, Any], path: Path) -> None:
    lines = [
        "# Truth Shift Audit Summary",
        "",
        f"- baseline_dataset: `{result['baseline_dataset_path']}`",
        f"- baseline_dataset_index: `{result['baseline_dataset_index_path']}`",
        f"- oof_asset: `{result['oof_asset_path']}`",
        f"- baseline_n: {result['baseline_n_samples']}",
        "",
    ]
    for compare in result["compare_results"]:
        classification = compare["classification"]
        lines.extend(
            [
                f"## {compare['label']}",
                "",
                f"- n_samples: {compare['n_samples']}",
                f"- overall_classification: `{classification['overall']}`",
                f"- marginal_small: {int(bool(classification['marginal_small']))}",
                f"- marginal_material: {int(bool(classification['marginal_material']))}",
                f"- joint_small: {int(bool(classification['joint_small']))}",
                f"- joint_material: {int(bool(classification['joint_material']))}",
                f"- occupancy_l1_drift: {compare['occupancy_metrics']['l1_drift']:.4f}",
                "",
                "### Marginal Highlights",
                "",
            ]
        )
        for target_name in TARGET_PARAM_NAMES:
            marginal = compare["marginal_metrics"][target_name]
            lines.append(
                f"- {target_name}: wasserstein/IQR={marginal['normalized_wasserstein']:.4f}, KS={marginal['ks_statistic']:.4f}, tail_low={marginal['tail_mass_delta_low']:+.4f}, tail_high={marginal['tail_mass_delta_high']:+.4f}"
            )
        source_summary = compare["source_failure_summary"]
        lines.extend(
            [
                "",
                "### Source Failure Counts",
                "",
            ]
        )
        if source_summary["label_counts"]:
            for label, count in sorted(source_summary["label_counts"].items()):
                lines.append(f"- {label}: {count}")
        else:
            lines.append("- sourced_subset: none")
        lines.extend(
            [
                "",
                "### Top Shifted Cells",
                "",
            ]
        )
        for row in compare["occupancy_metrics"]["top_shifted_cells"][:5]:
            ratio = "inf" if math.isinf(float(row["rate_ratio"])) else f"{float(row['rate_ratio']):.3f}"
            lines.append(
                f"- {row['cell_key']}: base_rate={float(row['base_rate']):.4f}, compare_rate={float(row['compare_rate']):.4f}, delta={float(row['delta_rate']):+.4f}, ratio={ratio}"
            )
        lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def run_truth_shift_audit(config: TruthShiftAuditConfig) -> dict[str, Any]:
    baseline_truth, _, _ = _dataset_truth_and_records(
        AuditDatasetSpec(
            label="baseline",
            dataset_path=config.baseline_dataset_path,
            dataset_index_path=config.baseline_dataset_index_path,
        )
    )
    oof_asset = _load_dataset_arrays(config.oof_asset_path)
    source_failure_labels = infer_source_failure_labels(oof_asset)

    compare_results: list[dict[str, Any]] = []
    for spec in config.compare_specs:
        compare_truth, _, compare_records = _dataset_truth_and_records(spec)
        compare_results.append(
            _audit_compare_dataset(
                baseline_truth,
                compare_truth,
                compare_records,
                label=spec.label,
                source_failure_labels=source_failure_labels,
                target_names=TARGET_PARAM_NAMES,
            )
        )

    output_payload = {
        "baseline_dataset_path": str(Path(config.baseline_dataset_path)),
        "baseline_dataset_index_path": str(Path(config.baseline_dataset_index_path)),
        "oof_asset_path": str(Path(config.oof_asset_path)),
        "baseline_n_samples": int(baseline_truth.shape[0]),
        "compare_results": compare_results,
    }
    result_path = write_output(output_payload, config.output_dir, config.output_filename)
    summary_path = Path(config.output_dir) / config.summary_filename
    _write_summary(output_payload, summary_path)
    top_cells_path = Path(config.output_dir) / config.top_cells_filename
    _write_top_cells_csv(compare_results, top_cells_path)
    return {
        "result_path": result_path,
        "summary_path": summary_path,
        "top_cells_path": top_cells_path,
    }


def main(argv: list[str] | None = None) -> int:
    config = load_truth_shift_audit_config(argv)
    outputs = run_truth_shift_audit(config)
    print(str(outputs["result_path"]))
    print(str(outputs["summary_path"]))
    print(str(outputs["top_cells_path"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
