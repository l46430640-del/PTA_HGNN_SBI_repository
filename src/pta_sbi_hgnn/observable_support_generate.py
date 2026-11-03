from __future__ import annotations

import argparse
import json
import math
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from .hgnn_data_adapter import adapt_residual_v1_formal_dataset
from .residual_dataset import (
    ResidualSampleSpec,
    _config_from_snapshot,
    _generate_residual_dataset,
    _lhs_unit_batch,
    _pilot_population_overrides,
    _pilot_rejection_rule_matches,
    _pilot_unit_coordinates,
)


TARGET_PARAM_NAMES: tuple[str, ...] = ("phi_star", "M_BH_max", "beta", "b_BH")
MARGINAL_SMALL_WASSERSTEIN_MAX = 0.10
MARGINAL_SMALL_KS_MAX = 0.08
MARGINAL_SMALL_TAIL_DELTA_MAX = 0.03
JOINT_SMALL_L1_MAX = 0.10


@dataclass(frozen=True)
class ObservableSupportGenerateConfig:
    baseline_dataset_path: str
    baseline_dataset_index_path: str
    baseline_config_snapshot_path: str
    support_gap_results_path: str
    preparation_gap_results_path: str
    output_dir: str
    target_sample_count: int = 2048
    max_cell_fraction: float = 0.20
    acceptance_strategy: str = "observable_conditioned"
    candidate_batch_size: int = 128
    max_candidate_attempts: int = 8192
    base_seed: int = 880000
    dataset_filename: str = "residual_v1_pilot_dataset.npz"
    summary_filename: str = "supportfix_summary.md"
    result_filename: str = "supportfix_results.json"
    merged_output_dir: str | None = None
    merged_dataset_filename: str = "residual_v1_pilot_dataset_merged.npz"
    merged_index_filename: str = "dataset_index_merged.json"
    drift_summary_filename: str = "supportfix_truth_shift_summary.md"
    drift_results_filename: str = "supportfix_truth_shift_results.json"


def default_observable_support_generate_config() -> ObservableSupportGenerateConfig:
    root = Path(__file__).resolve().parents[2]
    return ObservableSupportGenerateConfig(
        baseline_dataset_path=str(root / "outputs" / "residual_v1_realism_wsl_16384" / "residual_v1_pilot_dataset_merged.npz"),
        baseline_dataset_index_path=str(root / "outputs" / "residual_v1_realism_wsl_16384" / "dataset_index_merged.json"),
        baseline_config_snapshot_path=str(root / "outputs" / "residual_v1_realism_wsl_16384" / "shard_00" / "config_snapshots.json"),
        support_gap_results_path=str(
            root / "outputs" / "observable_support_gap_audit_mainline" / "observable_support_gap_audit_results.json"
        ),
        preparation_gap_results_path=str(
            root / "outputs" / "observable_preparation_gap_audit_mainline" / "observable_preparation_gap_audit_results.json"
        ),
        output_dir=str(root / "outputs" / "residual_v1_supportfix_2048_v1"),
        merged_output_dir=str(root / "outputs" / "residual_v1_realism_wsl_18432_supportfix_v1"),
    )


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    defaults = default_observable_support_generate_config()
    parser = argparse.ArgumentParser(description="Generate a prior-preserving observable-conditioned support-fix shard.")
    parser.add_argument("--config", default=None, help="Optional YAML config overriding defaults.")
    parser.add_argument("--baseline-dataset", default=defaults.baseline_dataset_path)
    parser.add_argument("--baseline-index", default=defaults.baseline_dataset_index_path)
    parser.add_argument("--baseline-config-snapshot", default=defaults.baseline_config_snapshot_path)
    parser.add_argument("--support-gap-results", default=defaults.support_gap_results_path)
    parser.add_argument("--preparation-gap-results", default=defaults.preparation_gap_results_path)
    parser.add_argument("--output-dir", default=defaults.output_dir)
    parser.add_argument("--merged-output-dir", default=defaults.merged_output_dir)
    parser.add_argument("--target-sample-count", type=int, default=defaults.target_sample_count)
    parser.add_argument("--max-cell-fraction", type=float, default=defaults.max_cell_fraction)
    parser.add_argument("--candidate-batch-size", type=int, default=defaults.candidate_batch_size)
    parser.add_argument("--max-candidate-attempts", type=int, default=defaults.max_candidate_attempts)
    parser.add_argument("--base-seed", type=int, default=defaults.base_seed)
    return parser.parse_args(argv)


def _load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle) or {}
    if not isinstance(payload, dict):
        raise ValueError("Observable support generate config YAML top level must be a mapping.")
    return payload


def load_observable_support_generate_config(argv: list[str] | None = None) -> ObservableSupportGenerateConfig:
    args = _parse_args(argv)
    if args.config:
        raw = _load_yaml(args.config)
        return ObservableSupportGenerateConfig(
            baseline_dataset_path=str(raw.get("baseline_dataset_path", args.baseline_dataset)).strip(),
            baseline_dataset_index_path=str(raw.get("baseline_dataset_index_path", args.baseline_index)).strip(),
            baseline_config_snapshot_path=str(raw.get("baseline_config_snapshot_path", args.baseline_config_snapshot)).strip(),
            support_gap_results_path=str(raw.get("support_gap_results_path", args.support_gap_results)).strip(),
            preparation_gap_results_path=str(raw.get("preparation_gap_results_path", args.preparation_gap_results)).strip(),
            output_dir=str(raw.get("output_dir", args.output_dir)).strip(),
            target_sample_count=int(raw.get("target_sample_count", args.target_sample_count)),
            max_cell_fraction=float(raw.get("max_cell_fraction", args.max_cell_fraction)),
            acceptance_strategy=str(raw.get("acceptance_strategy", "observable_conditioned")).strip() or "observable_conditioned",
            candidate_batch_size=int(raw.get("candidate_batch_size", args.candidate_batch_size)),
            max_candidate_attempts=int(raw.get("max_candidate_attempts", args.max_candidate_attempts)),
            base_seed=int(raw.get("base_seed", args.base_seed)),
            merged_output_dir=str(raw.get("merged_output_dir", args.merged_output_dir)).strip() or None,
        )
    return ObservableSupportGenerateConfig(
        baseline_dataset_path=str(args.baseline_dataset).strip(),
        baseline_dataset_index_path=str(args.baseline_index).strip(),
        baseline_config_snapshot_path=str(args.baseline_config_snapshot).strip(),
        support_gap_results_path=str(args.support_gap_results).strip(),
        preparation_gap_results_path=str(args.preparation_gap_results).strip(),
        output_dir=str(args.output_dir).strip(),
        merged_output_dir=(str(args.merged_output_dir).strip() if args.merged_output_dir else None),
        target_sample_count=int(args.target_sample_count),
        max_cell_fraction=float(args.max_cell_fraction),
        candidate_batch_size=int(args.candidate_batch_size),
        max_candidate_attempts=int(args.max_candidate_attempts),
        base_seed=int(args.base_seed),
    )


def _load_npz(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(Path(path), allow_pickle=True) as handle:
        return {key: np.asarray(handle[key]) for key in handle.files}


def _load_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _safe_quantile(values: np.ndarray, q: float) -> float:
    return float(np.quantile(np.asarray(values, dtype=float), q))


def extract_target_truth_matrix(raw_arrays: dict[str, np.ndarray], *, target_names: tuple[str, ...] = TARGET_PARAM_NAMES) -> np.ndarray:
    core_parameter_names = [str(item) for item in np.asarray(raw_arrays["core_parameter_names"]).tolist()]
    core_parameters = np.asarray(raw_arrays["core_parameters"], dtype=float)
    columns = [int(core_parameter_names.index(target_name)) for target_name in target_names]
    return np.asarray(core_parameters[:, columns], dtype=float)


def _normalized_wasserstein(train: np.ndarray, compare: np.ndarray) -> float:
    train_values = np.sort(np.asarray(train, dtype=float))
    compare_values = np.sort(np.asarray(compare, dtype=float))
    n = max(int(train_values.size), int(compare_values.size), 2)
    q = np.linspace(0.0, 1.0, n, dtype=float)
    train_interp = np.interp(q, np.linspace(0.0, 1.0, max(2, train_values.size), dtype=float), train_values)
    compare_interp = np.interp(q, np.linspace(0.0, 1.0, max(2, compare_values.size), dtype=float), compare_values)
    iqr = _safe_quantile(train_values, 0.75) - _safe_quantile(train_values, 0.25)
    if abs(iqr) <= 1.0e-12:
        iqr = max(float(np.std(train_values)), 1.0)
    return float(np.mean(np.abs(train_interp - compare_interp)) / iqr)


def _empirical_cdf_ks(train: np.ndarray, compare: np.ndarray) -> float:
    train_sorted = np.sort(np.asarray(train, dtype=float))
    compare_sorted = np.sort(np.asarray(compare, dtype=float))
    points = np.unique(np.concatenate([train_sorted, compare_sorted]))
    train_cdf = np.searchsorted(train_sorted, points, side="right") / max(1, train_sorted.size)
    compare_cdf = np.searchsorted(compare_sorted, points, side="right") / max(1, compare_sorted.size)
    return float(np.max(np.abs(train_cdf - compare_cdf)))


def _summarize_marginal(baseline_values: np.ndarray, compare_values: np.ndarray) -> dict[str, float]:
    baseline = np.asarray(baseline_values, dtype=float)
    compare = np.asarray(compare_values, dtype=float)
    q10 = _safe_quantile(baseline, 0.10)
    q90 = _safe_quantile(baseline, 0.90)
    return {
        "normalized_wasserstein": _normalized_wasserstein(baseline, compare),
        "ks_statistic": _empirical_cdf_ks(baseline, compare),
        "tail_mass_delta_low": float(np.mean(compare < q10) - 0.10),
        "tail_mass_delta_high": float(np.mean(compare > q90) - 0.10),
    }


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


def _occupancy_distribution(truth: np.ndarray) -> dict[str, float]:
    edges = [_tertile_edges(truth[:, index]) for index in range(truth.shape[1])]
    keys: list[str] = []
    for sample_index in range(truth.shape[0]):
        sample_bins = []
        for feature_index in range(truth.shape[1]):
            lower, upper = edges[feature_index]
            sample_bins.append(int(_assign_tertile_bins(np.asarray([truth[sample_index, feature_index]]), lower=lower, upper=upper)[0]))
        keys.append("_".join(str(value) for value in sample_bins))
    unique, counts = np.unique(np.asarray(keys, dtype=object), return_counts=True)
    return {str(key): float(count / truth.shape[0]) for key, count in zip(unique.tolist(), counts.tolist(), strict=True)}


def _hard_feature_indices(support_gap: dict[str, Any]) -> list[int]:
    label_to_index = {
        "coherence_corr_mean": 0,
        "common_fraction_mean": 5,
        "cadence_std": 11,
        "cadence_range": 12,
    }
    return [label_to_index[str(label)] for label in support_gap["hard_cell_feature_labels"]]


def _cell_key(values: np.ndarray, labels: list[str]) -> str:
    return "__".join(f"{label}:{int(value)}" for label, value in zip(labels, np.asarray(values, dtype=int), strict=True))


def _assign_bins(values: np.ndarray, edges: list[list[float]]) -> np.ndarray:
    bins = np.zeros_like(values, dtype=int)
    for feature_index, feature_edges in enumerate(edges):
        bins[:, feature_index] = np.digitize(values[:, feature_index], np.asarray(feature_edges, dtype=float), right=False)
    return np.asarray(bins, dtype=int)


def _build_candidate_specs(
    *,
    batch_size: int,
    base_seed: int,
    accepted_so_far: int,
) -> tuple[list[ResidualSampleSpec], dict[str, dict[str, Any]]]:
    rng = np.random.default_rng(int(base_seed) + int(accepted_so_far) * 31 + 17)
    batch = _lhs_unit_batch(int(batch_size) * 2, len(TARGET_PARAM_NAMES) + 1, rng)
    sample_specs: list[ResidualSampleSpec] = []
    sample_metadata: dict[str, dict[str, Any]] = {}
    local_index = 0
    for unit_point in batch:
        if _pilot_rejection_rule_matches(unit_point):
            continue
        overrides = _pilot_population_overrides(unit_point)
        sample_id = f"supportfix_candidate_{accepted_so_far + local_index:05d}"
        spec = ResidualSampleSpec(
            sample_id=sample_id,
            seed=int(base_seed + accepted_so_far + local_index),
            population_overrides=overrides,
            note="Observable-conditioned support-fix candidate drawn from original pilot prior.",
        )
        sample_specs.append(spec)
        sample_metadata[sample_id] = {
            "sampling_source": "lhs_observable_conditioned_candidate",
            "pilot_unit_coordinates": _pilot_unit_coordinates(unit_point),
            "pilot_sampled_parameters": overrides,
        }
        local_index += 1
        if len(sample_specs) >= int(batch_size):
            break
    return sample_specs, sample_metadata


def _allocate_target_counts(target_cells: list[dict[str, Any]], *, total: int, max_cell_fraction: float) -> dict[str, int]:
    max_per_cell = int(math.ceil(float(total) * float(max_cell_fraction)))
    weights = np.asarray([max(float(cell.get("external_failure_rate", 0.0)), 1.0e-6) for cell in target_cells], dtype=float)
    weights = weights / np.sum(weights)
    raw = weights * float(total)
    counts = np.floor(raw).astype(int)
    counts = np.minimum(counts, max_per_cell)
    remainder = int(total - int(np.sum(counts)))
    order = np.argsort(-(raw - counts))
    while remainder > 0:
        advanced = False
        for index in order.tolist():
            if counts[index] >= max_per_cell:
                continue
            counts[index] += 1
            remainder -= 1
            advanced = True
            if remainder <= 0:
                break
        if not advanced:
            break
    return {str(target_cells[index]["cell_key"]): int(counts[index]) for index in range(len(target_cells))}


def _subset_dataset_arrays(raw_arrays: dict[str, np.ndarray], indices: np.ndarray) -> dict[str, np.ndarray]:
    subset: dict[str, np.ndarray] = {}
    n_samples = int(raw_arrays["sample_ids"].shape[0])
    chosen = np.asarray(indices, dtype=int)
    for key, value in raw_arrays.items():
        array = np.asarray(value)
        if array.ndim >= 1 and int(array.shape[0]) == n_samples:
            subset[key] = array[chosen]
        else:
            subset[key] = array
    return subset


def _pad_sample_array(key: str, values: np.ndarray, target_shape: tuple[int, ...]) -> np.ndarray:
    array = np.asarray(values)
    if tuple(array.shape[1:]) == tuple(target_shape):
        return array
    pad_width = [(0, 0)]
    for current, target in zip(array.shape[1:], target_shape, strict=True):
        if current > target:
            raise ValueError(f"Cannot pad array {key!r}: current shape {array.shape} exceeds target tail shape {target_shape}.")
        pad_width.append((0, int(target - current)))
    if array.dtype == np.bool_:
        fill_value = False
    elif key in {"toa_mjd", "toa_seconds", "observing_frequency_mhz"}:
        fill_value = np.nan
    else:
        fill_value = 0.0
    return np.pad(array, pad_width, mode="constant", constant_values=fill_value)


def _merge_raw_datasets(baseline_arrays: dict[str, np.ndarray], support_arrays: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    merged: dict[str, np.ndarray] = {}
    base_n = int(baseline_arrays["sample_ids"].shape[0])
    support_n = int(support_arrays["sample_ids"].shape[0])
    for key, base_value in baseline_arrays.items():
        base_array = np.asarray(base_value)
        support_array = np.asarray(support_arrays[key])
        if base_array.ndim >= 1 and int(base_array.shape[0]) == base_n and support_array.ndim >= 1 and int(support_array.shape[0]) == support_n:
            if base_array.ndim == support_array.ndim and tuple(base_array.shape[1:]) != tuple(support_array.shape[1:]):
                target_tail_shape = tuple(max(int(left), int(right)) for left, right in zip(base_array.shape[1:], support_array.shape[1:], strict=True))
                base_array = _pad_sample_array(key, base_array, target_tail_shape)
                support_array = _pad_sample_array(key, support_array, target_tail_shape)
            merged[key] = np.concatenate([base_array, support_array], axis=0)
        else:
            merged[key] = base_array
    return merged


def _truth_shift_summary(baseline_arrays: dict[str, np.ndarray], merged_arrays: dict[str, np.ndarray]) -> dict[str, Any]:
    baseline_truth = extract_target_truth_matrix(baseline_arrays, target_names=TARGET_PARAM_NAMES)
    merged_truth = extract_target_truth_matrix(merged_arrays, target_names=TARGET_PARAM_NAMES)
    marginal = {
        name: _summarize_marginal(baseline_truth[:, index], merged_truth[:, index])
        for index, name in enumerate(TARGET_PARAM_NAMES)
    }
    baseline_occupancy = _occupancy_distribution(baseline_truth)
    merged_occupancy = _occupancy_distribution(merged_truth)
    occupancy_keys = set(baseline_occupancy) | set(merged_occupancy)
    joint = {
        "occupancy": {
            "baseline": baseline_occupancy,
            "compare": merged_occupancy,
            "l1_drift": float(
                sum(abs(float(baseline_occupancy.get(key, 0.0)) - float(merged_occupancy.get(key, 0.0))) for key in occupancy_keys)
            ),
        }
    }
    marginal_small = all(
        float(payload["normalized_wasserstein"]) <= float(MARGINAL_SMALL_WASSERSTEIN_MAX)
        and float(payload["ks_statistic"]) <= float(MARGINAL_SMALL_KS_MAX)
        and abs(float(payload["tail_mass_delta_low"])) <= float(MARGINAL_SMALL_TAIL_DELTA_MAX)
        and abs(float(payload["tail_mass_delta_high"])) <= float(MARGINAL_SMALL_TAIL_DELTA_MAX)
        for payload in marginal.values()
    )
    joint_small = bool(float(joint["occupancy"]["l1_drift"]) <= float(JOINT_SMALL_L1_MAX))
    return {
        "marginal": marginal,
        "joint": joint,
        "marginal_small": bool(marginal_small),
        "joint_small": bool(joint_small),
        "overall_small": bool(marginal_small and joint_small),
    }


def run_observable_support_generate(config: ObservableSupportGenerateConfig) -> dict[str, Any]:
    support_gap = _load_json(config.support_gap_results_path)
    preparation_gap = _load_json(config.preparation_gap_results_path)
    if str(support_gap.get("recommended_route")) != "support_exists_but_misaligned":
        raise ValueError("Support-fix generation is only allowed for the support_exists_but_misaligned route.")
    if str(preparation_gap.get("recommendation")) != "simulator_can_generate_but_train_support_definition_misaligned":
        raise ValueError("Support-fix generation is only allowed when simulator_can_generate_but_train_support_definition_misaligned.")

    config_snapshots = _load_json(config.baseline_config_snapshot_path)
    if not isinstance(config_snapshots, list) or not config_snapshots or not isinstance(config_snapshots[0], dict):
        raise ValueError("baseline_config_snapshot_path must point to a non-empty config snapshot list.")
    base_config = _config_from_snapshot(dict(config_snapshots[0]))

    target_cells = list(support_gap.get("target_cells", []))
    target_counts = _allocate_target_counts(
        target_cells,
        total=int(config.target_sample_count),
        max_cell_fraction=float(config.max_cell_fraction),
    )
    if sum(target_counts.values()) < int(config.target_sample_count):
        raise ValueError("Unable to allocate target counts under the configured max_cell_fraction.")

    hard_labels = [str(label) for label in support_gap["hard_cell_feature_labels"]]
    hard_edges = [list(item) for item in support_gap["hard_cell_bin_edges"]]
    hard_indices = _hard_feature_indices(support_gap)
    accepted_specs: list[ResidualSampleSpec] = []
    accepted_metadata_by_id: dict[str, dict[str, Any]] = {}
    accepted_counts = {key: 0 for key in target_counts}
    attempts = 0

    while len(accepted_specs) < int(config.target_sample_count) and attempts < int(config.max_candidate_attempts):
        batch_specs, batch_metadata = _build_candidate_specs(
            batch_size=int(config.candidate_batch_size),
            base_seed=int(config.base_seed),
            accepted_so_far=attempts,
        )
        if not batch_specs:
            attempts += int(config.candidate_batch_size)
            continue
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_root = Path(temp_dir)
            batch_output_dir = temp_root / "raw"
            _generate_residual_dataset(
                base_config,
                batch_output_dir,
                dataset_version="residual_v1_supportfix_candidate_batch_v1",
                dataset_filename=config.dataset_filename,
                sample_specs=batch_specs,
                validate=False,
                validate_fn=None,
                sample_metadata_by_id=batch_metadata,
                persist_run_outputs=False,
            )
            adapt_residual_v1_formal_dataset(batch_output_dir, temp_root / "adapted")
            adapted_arrays = _load_npz(temp_root / "adapted" / "adapted_benchmark_dataset.npz")
            hard_features = np.asarray(adapted_arrays["systematics_observable_features"][:, hard_indices], dtype=float)
            cell_bins = _assign_bins(hard_features, hard_edges)
            cell_keys = [_cell_key(row, hard_labels) for row in cell_bins]
            for batch_index, cell_key in enumerate(cell_keys):
                if cell_key not in target_counts:
                    continue
                if accepted_counts[cell_key] >= int(target_counts[cell_key]):
                    continue
                spec = batch_specs[batch_index]
                accepted_specs.append(spec)
                accepted_counts[cell_key] += 1
                metadata = dict(batch_metadata[spec.sample_id])
                metadata["supportfix_target_cell"] = cell_key
                metadata["supportfix_acceptance_strategy"] = str(config.acceptance_strategy)
                accepted_metadata_by_id[spec.sample_id] = metadata
                if len(accepted_specs) >= int(config.target_sample_count):
                    break
        attempts += len(batch_specs)

    if len(accepted_specs) < int(config.target_sample_count):
        raise ValueError(
            f"Accepted only {len(accepted_specs)} support-fix samples after {attempts} attempts; target is {config.target_sample_count}."
        )

    output_dir = Path(config.output_dir)
    dataset_path = output_dir / config.dataset_filename
    dataset_index_path = output_dir / "dataset_index.json"
    if dataset_path.exists() and dataset_index_path.exists():
        support_generation = {
            "dataset_path": dataset_path,
            "dataset_index_path": dataset_index_path,
            "config_snapshots_path": output_dir / "config_snapshots.json",
            "run_environment_path": output_dir / "run_environment.json",
            "n_samples": int(config.target_sample_count),
        }
    else:
        support_generation = _generate_residual_dataset(
            base_config,
            output_dir,
            dataset_version="residual_v1_supportfix_v1",
            dataset_filename=config.dataset_filename,
            sample_specs=accepted_specs,
            validate=False,
            validate_fn=None,
            sample_metadata_by_id=accepted_metadata_by_id,
            extra_index_payload={
                "support_gap_results_path": str(Path(config.support_gap_results_path)),
                "preparation_gap_results_path": str(Path(config.preparation_gap_results_path)),
                "supportfix_target_counts": target_counts,
                "supportfix_accepted_counts": accepted_counts,
            },
            persist_run_outputs=False,
        )

    baseline_arrays = _load_npz(config.baseline_dataset_path)
    support_arrays = _load_npz(support_generation["dataset_path"])
    merged_arrays = _merge_raw_datasets(baseline_arrays, support_arrays)
    merged_output_dir = Path(config.merged_output_dir) if config.merged_output_dir is not None else output_dir / "merged"
    merged_output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(merged_output_dir / config.merged_dataset_filename, **merged_arrays)

    baseline_index = _load_json(config.baseline_dataset_index_path)
    support_index = _load_json(support_generation["dataset_index_path"])
    merged_index = {
        "dataset_version": "residual_v1_realism_supportfix_v1_merged",
        "dataset_path": str(merged_output_dir / config.merged_dataset_filename),
        "n_samples": int(merged_arrays["sample_ids"].shape[0]),
        "source_shards": [
            str(Path(config.baseline_dataset_path)),
            str(Path(support_generation["dataset_path"])),
        ],
        "source_dataset_paths": [
            str(Path(config.baseline_dataset_path)),
            str(Path(support_generation["dataset_path"])),
        ],
        "persist_run_outputs": False,
        "sample_records": list(baseline_index.get("sample_records", [])) + list(support_index.get("sample_records", [])),
        "sampling_design": {
            "supportfix_target_counts": target_counts,
            "supportfix_accepted_counts": accepted_counts,
            "support_gap_results_path": str(Path(config.support_gap_results_path)),
            "preparation_gap_results_path": str(Path(config.preparation_gap_results_path)),
        },
    }
    (merged_output_dir / config.merged_index_filename).write_text(json.dumps(merged_index, indent=2), encoding="utf-8")

    drift = _truth_shift_summary(baseline_arrays, merged_arrays)
    lines = [
        "# Support-fix truth shift summary",
        "",
        f"- baseline_dataset: `{Path(config.baseline_dataset_path).resolve().as_posix()}`",
        f"- supportfix_dataset: `{Path(support_generation['dataset_path']).resolve().as_posix()}`",
        f"- merged_dataset: `{(merged_output_dir / config.merged_dataset_filename).resolve().as_posix()}`",
        f"- overall_small: {int(drift['overall_small'])}",
        f"- marginal_small: {int(drift['marginal_small'])}",
        f"- joint_small: {int(drift['joint_small'])}",
        f"- occupancy_l1_drift: {drift['joint']['occupancy']['l1_drift']:.4f}",
        "",
        "## Marginal highlights",
        "",
    ]
    for name in TARGET_PARAM_NAMES:
        payload = drift["marginal"][name]
        lines.append(
            f"- {name}: wasserstein/IQR={payload['normalized_wasserstein']:.4f}, "
            f"KS={payload['ks_statistic']:.4f}, "
            f"tail_low={payload['tail_mass_delta_low']:+.4f}, "
            f"tail_high={payload['tail_mass_delta_high']:+.4f}"
        )
    (output_dir / config.result_filename).write_text(
        json.dumps(
            {
                "support_gap_results_path": str(Path(config.support_gap_results_path)),
                "preparation_gap_results_path": str(Path(config.preparation_gap_results_path)),
                "target_counts": target_counts,
                "accepted_counts": accepted_counts,
                "attempts": int(attempts),
                "n_generated": int(len(accepted_specs)),
                "dataset_path": str(Path(support_generation["dataset_path"])),
                "dataset_index_path": str(Path(support_generation["dataset_index_path"])),
                "merged_dataset_path": str(merged_output_dir / config.merged_dataset_filename),
                "merged_dataset_index_path": str(merged_output_dir / config.merged_index_filename),
                "truth_shift": drift,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (output_dir / config.summary_filename).write_text(
        "\n".join(
            [
                "# Support-fix generation summary",
                "",
                f"- support_gap_results: `{Path(config.support_gap_results_path).resolve().as_posix()}`",
                f"- preparation_gap_results: `{Path(config.preparation_gap_results_path).resolve().as_posix()}`",
                f"- target_sample_count: {config.target_sample_count}",
                f"- attempts: {attempts}",
                f"- acceptance_strategy: `{config.acceptance_strategy}`",
                "",
                "## Target counts",
                "",
                *[
                    f"- {cell_key}: target={target_counts[cell_key]}, accepted={accepted_counts.get(cell_key, 0)}"
                    for cell_key in target_counts
                ],
                "",
                "## Truth drift gate",
                "",
                *lines[1:],
            ]
        ),
        encoding="utf-8",
    )
    (output_dir / config.drift_results_filename).write_text(json.dumps(drift, indent=2), encoding="utf-8")
    (output_dir / config.drift_summary_filename).write_text("\n".join(lines), encoding="utf-8")
    return {
        "support_generation": support_generation,
        "merged_dataset_path": str(merged_output_dir / config.merged_dataset_filename),
        "merged_dataset_index_path": str(merged_output_dir / config.merged_index_filename),
        "truth_shift": drift,
    }


def main(argv: list[str] | None = None) -> int:
    config = load_observable_support_generate_config(argv)
    run_observable_support_generate(config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
