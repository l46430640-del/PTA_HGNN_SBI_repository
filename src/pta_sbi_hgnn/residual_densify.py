from __future__ import annotations

from dataclasses import dataclass, field
import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from .io import write_output
from .residual_dataset import (
    ResidualSampleSpec,
    _config_from_snapshot,
    _generate_residual_dataset,
)


@dataclass(frozen=True)
class ResidualDensifyConfig:
    oof_asset_path: str
    dataset_index_path: str
    config_snapshot_path: str
    output_dir: str
    densified_sample_count: int = 4096
    max_cells: int = 6
    allocation_strategy: str = "unsafe_rate_v1"
    max_cell_fraction: float = 1.0
    failure_type_quota: dict[str, float] = field(
        default_factory=lambda: {
            "mixed_failure": 0.34,
            "head_mass_failure": 0.33,
            "b_BH_failure": 0.33,
        }
    )
    base_seed: int = 460000
    seed: int = 2026
    generate_dataset: bool = True
    persist_run_outputs: bool = False
    validate: bool = False
    result_filename: str = "densification_plan.json"
    summary_filename: str = "densification_summary.md"


def _load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle) or {}
    if not isinstance(payload, dict):
        raise ValueError("Residual densify config YAML top level must be a mapping.")
    return payload


def load_residual_densify_config(path: str | Path) -> ResidualDensifyConfig:
    raw = _load_yaml(path)
    output = raw.get("output") or {}
    if not isinstance(output, dict):
        raise ValueError("'output' must be a mapping.")
    failure_type_quota_raw = raw.get("failure_type_quota")
    failure_type_quota: dict[str, float]
    if failure_type_quota_raw is None:
        failure_type_quota = {
            "mixed_failure": 0.34,
            "head_mass_failure": 0.33,
            "b_BH_failure": 0.33,
        }
    elif isinstance(failure_type_quota_raw, dict):
        failure_type_quota = {
            str(key): float(value)
            for key, value in failure_type_quota_raw.items()
        }
    else:
        raise ValueError("'failure_type_quota' must be a mapping when provided.")
    return ResidualDensifyConfig(
        oof_asset_path=str(raw.get("oof_asset_path", "")).strip(),
        dataset_index_path=str(raw.get("dataset_index_path", "")).strip(),
        config_snapshot_path=str(raw.get("config_snapshot_path", "")).strip(),
        output_dir=str(output.get("directory", "")).strip(),
        densified_sample_count=int(raw.get("densified_sample_count", 4096)),
        max_cells=int(raw.get("max_cells", 6)),
        allocation_strategy=str(raw.get("allocation_strategy", "unsafe_rate_v1")).strip() or "unsafe_rate_v1",
        max_cell_fraction=float(raw.get("max_cell_fraction", 1.0)),
        failure_type_quota=failure_type_quota,
        base_seed=int(raw.get("base_seed", 460000)),
        seed=int(raw.get("seed", 2026)),
        generate_dataset=bool(raw.get("generate_dataset", True)),
        persist_run_outputs=bool(raw.get("persist_run_outputs", False)),
        validate=bool(raw.get("validate", False)),
        result_filename=str(output.get("filename", "densification_plan.json")).strip() or "densification_plan.json",
        summary_filename=str(output.get("summary_filename", "densification_summary.md")).strip() or "densification_summary.md",
    )


def _load_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _load_snapshot(path: str | Path) -> dict[str, Any]:
    payload = _load_json(path)
    if not isinstance(payload, list) or not payload:
        raise ValueError("config_snapshot_path must point to a non-empty JSON list.")
    first = payload[0]
    if not isinstance(first, dict):
        raise ValueError("Expected config snapshots to be JSON objects.")
    return dict(first)


def _standardize(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    mean = np.mean(array)
    std = np.std(array)
    if std <= 0.0:
        return np.zeros_like(array, dtype=float)
    return (array - mean) / std


def _tertile_bins(values: np.ndarray) -> tuple[np.ndarray, tuple[float, float]]:
    array = np.asarray(values, dtype=float)
    lower = float(np.quantile(array, 1.0 / 3.0))
    upper = float(np.quantile(array, 2.0 / 3.0))
    bins = np.zeros(array.shape[0], dtype=int)
    bins[array >= lower] = 1
    bins[array >= upper] = 2
    return bins, (lower, upper)


def _build_context_score(bridge_summary: np.ndarray, cadence_summary: np.ndarray) -> np.ndarray:
    bridge = np.asarray(bridge_summary, dtype=float)
    cadence = np.asarray(cadence_summary, dtype=float)
    if bridge.ndim != 2 or bridge.shape[1] < 5:
        raise ValueError("bridge_summary must have at least 5 columns for cross_block_v1 context extraction.")
    if cadence.ndim != 2 or cadence.shape[1] < 2:
        raise ValueError("cadence_summary must be a 2D array with at least two columns.")
    cadence_std_index = 11 if cadence.shape[1] > 11 else cadence.shape[1] - 2
    cadence_range_index = 12 if cadence.shape[1] > 12 else cadence.shape[1] - 1
    systematics_strength = _standardize(bridge[:, 4])
    cadence_std = _standardize(cadence[:, cadence_std_index])
    cadence_range = _standardize(cadence[:, cadence_range_index])
    return (systematics_strength + cadence_std + cadence_range) / 3.0


def _cell_key(b_bin: int, anis_bin: int, context_bin: int) -> str:
    return f"b{b_bin}_anis{anis_bin}_ctx{context_bin}"


def _allocate_counts(total: int, cells: list[dict[str, Any]]) -> dict[str, int]:
    if total <= 0:
        return {}
    scores = np.asarray([max(0.0, float(cell["selection_score"])) for cell in cells], dtype=float)
    if np.sum(scores) <= 0.0:
        scores = np.asarray([float(cell["unsafe_count"]) for cell in cells], dtype=float)
    if np.sum(scores) <= 0.0:
        scores = np.ones(len(cells), dtype=float)
    weights = scores / np.sum(scores)
    raw = weights * float(total)
    counts = np.floor(raw).astype(int)
    remainder = int(total - int(np.sum(counts)))
    if remainder > 0:
        order = np.argsort(-(raw - counts))
        for index in order[:remainder].tolist():
            counts[index] += 1
    return {
        str(cells[index]["cell_key"]): int(counts[index])
        for index in range(len(cells))
        if int(counts[index]) > 0
    }


def _normalize_failure_type_quota(quota: dict[str, float]) -> dict[str, float]:
    normalized = {
        str(key): max(0.0, float(value))
        for key, value in quota.items()
        if str(key) in {"b_BH_failure", "head_mass_failure", "mixed_failure"}
    }
    if not normalized:
        normalized = {
            "mixed_failure": 0.34,
            "head_mass_failure": 0.33,
            "b_BH_failure": 0.33,
        }
    total = float(sum(normalized.values()))
    if total <= 0.0:
        raise ValueError("failure_type_quota must contain at least one positive entry.")
    return {key: value / total for key, value in normalized.items()}


def _allocate_capped_counts(
    total: int,
    cells: list[dict[str, Any]],
    *,
    score_key: str,
    fallback_key: str,
    capacity_by_cell: dict[str, int] | None = None,
) -> dict[str, int]:
    if total <= 0 or not cells:
        return {}
    capacities = {
        str(cell["cell_key"]): int(capacity_by_cell.get(str(cell["cell_key"]), total) if capacity_by_cell is not None else total)
        for cell in cells
    }
    counts = {str(cell["cell_key"]): 0 for cell in cells}
    available = [cell for cell in cells if capacities[str(cell["cell_key"])] > 0]
    if not available:
        return {}

    scores = np.asarray([max(0.0, float(cell.get(score_key, 0.0))) for cell in available], dtype=float)
    if np.sum(scores) <= 0.0:
        scores = np.asarray([max(0.0, float(cell.get(fallback_key, 0.0))) for cell in available], dtype=float)
    if np.sum(scores) <= 0.0:
        scores = np.ones(len(available), dtype=float)
    weights = scores / np.sum(scores)
    raw = weights * float(total)
    floors = np.floor(raw).astype(int)
    fractional = raw - floors

    assigned = 0
    for index, cell in enumerate(available):
        cell_key = str(cell["cell_key"])
        allowed = min(int(floors[index]), capacities[cell_key])
        counts[cell_key] = allowed
        assigned += allowed

    remainder = int(total - assigned)
    while remainder > 0:
        candidates = [
            (index, cell)
            for index, cell in enumerate(available)
            if counts[str(cell["cell_key"])] < capacities[str(cell["cell_key"])]
        ]
        if not candidates:
            break
        order = sorted(
            candidates,
            key=lambda item: (
                float(fractional[item[0]]),
                float(scores[item[0]]),
                -float(counts[str(item[1]["cell_key"])]),
            ),
            reverse=True,
        )
        advanced = False
        for index, cell in order:
            cell_key = str(cell["cell_key"])
            if counts[cell_key] >= capacities[cell_key]:
                continue
            counts[cell_key] += 1
            remainder -= 1
            advanced = True
            if remainder <= 0:
                break
        if not advanced:
            break
    return {key: value for key, value in counts.items() if value > 0}


def _build_cell_plan(config: ResidualDensifyConfig) -> dict[str, Any]:
    with np.load(config.oof_asset_path, allow_pickle=False) as handle:
        asset = {key: handle[key] for key in handle.files}
    dataset_index = _load_json(config.dataset_index_path)
    if not isinstance(dataset_index, dict):
        raise ValueError("dataset_index_path must point to a JSON object.")
    sample_records_raw = dataset_index.get("sample_records")
    if not isinstance(sample_records_raw, list):
        raise ValueError("dataset_index must contain a 'sample_records' list.")
    sample_records = [dict(record) for record in sample_records_raw if isinstance(record, dict)]
    if len(sample_records) != int(asset["sample_ids"].shape[0]):
        raise ValueError("OOF asset and dataset index must have matching sample counts.")

    sample_ids = [str(item) for item in asset["sample_ids"].tolist()]
    record_by_sample_id = {str(record["sample_id"]): record for record in sample_records}
    if any(sample_id not in record_by_sample_id for sample_id in sample_ids):
        raise ValueError("Every OOF asset sample_id must appear in the dataset index.")

    truth = np.asarray(asset["truth"], dtype=float)
    abs_z = np.asarray(asset["abs_z"], dtype=float)
    bridge_summary = np.asarray(asset["bridge_summary"], dtype=float)
    cadence_summary = np.asarray(asset["cadence_summary"], dtype=float)
    unsafe_labels = np.asarray(asset["unsafe_labels"], dtype=int).astype(bool)
    b_failure = np.asarray(asset["b_BH_failure"], dtype=int).astype(bool)
    head_mass_failure = np.asarray(asset["head_mass_failure"], dtype=int).astype(bool)
    mixed_failure = np.asarray(asset["mixed_failure"], dtype=int).astype(bool)

    b_truth = truth[:, 3]
    if bridge_summary.ndim != 2 or bridge_summary.shape[1] < 3:
        raise ValueError("bridge_summary must have at least 3 columns to extract anisotropy_strength.")
    anisotropy_score = np.asarray(bridge_summary[:, 2], dtype=float)
    context_score = _build_context_score(bridge_summary, cadence_summary)

    b_bins, b_edges = _tertile_bins(b_truth)
    anis_bins, anis_edges = _tertile_bins(anisotropy_score)
    context_bins, context_edges = _tertile_bins(context_score)

    global_unsafe_rate = float(np.mean(unsafe_labels))
    failure_type_quota = _normalize_failure_type_quota(dict(config.failure_type_quota))
    failure_masks = {
        "b_BH_failure": b_failure,
        "head_mass_failure": head_mass_failure,
        "mixed_failure": mixed_failure,
    }
    failure_priority = {
        "b_BH_failure": np.asarray(abs_z[:, 3], dtype=float),
        "head_mass_failure": np.max(np.asarray(abs_z[:, :2], dtype=float), axis=1),
        "mixed_failure": np.maximum(
            np.max(np.asarray(abs_z[:, :2], dtype=float), axis=1),
            np.asarray(abs_z[:, 3], dtype=float),
        ),
    }
    global_failure_rates = {
        name: float(np.mean(mask))
        for name, mask in failure_masks.items()
    }
    cell_entries: list[dict[str, Any]] = []
    selected_members_by_cell: dict[str, np.ndarray] = {}
    selected_members_by_cell_and_type: dict[str, dict[str, np.ndarray]] = {}
    for b_bin in range(3):
        for anis_bin in range(3):
            for context_bin in range(3):
                mask = (b_bins == b_bin) & (anis_bins == anis_bin) & (context_bins == context_bin)
                indices = np.flatnonzero(mask)
                if indices.size == 0:
                    continue
                unsafe_count = int(np.sum(unsafe_labels[indices]))
                b_failure_count = int(np.sum(b_failure[indices]))
                head_failure_count = int(np.sum(head_mass_failure[indices]))
                mixed_failure_count = int(np.sum(mixed_failure[indices]))
                head_mixed_count = int(np.sum((head_mass_failure | mixed_failure)[indices]))
                unsafe_rate = float(unsafe_count / indices.size)
                b_failure_rate = float(b_failure_count / indices.size)
                head_failure_rate = float(head_failure_count / indices.size)
                mixed_failure_rate = float(mixed_failure_count / indices.size)
                head_mixed_rate = float(head_mixed_count / indices.size)
                b_selection_score = max(0.0, b_failure_rate - global_failure_rates["b_BH_failure"]) * float(indices.size)
                b_selection_score += 0.5 * float(b_failure_count)
                head_selection_score = max(0.0, head_failure_rate - global_failure_rates["head_mass_failure"]) * float(indices.size)
                head_selection_score += 0.5 * float(head_failure_count)
                mixed_selection_score = max(0.0, mixed_failure_rate - global_failure_rates["mixed_failure"]) * float(indices.size)
                mixed_selection_score += 0.5 * float(mixed_failure_count)
                selection_score = max(0.0, unsafe_rate - global_unsafe_rate) * float(indices.size) + 0.5 * float(head_mixed_count)
                if config.allocation_strategy == "balanced_failure_v2":
                    selection_score = 0.0
                    for failure_name, quota_value in failure_type_quota.items():
                        type_selection_score = {
                            "b_BH_failure": b_selection_score,
                            "head_mass_failure": head_selection_score,
                            "mixed_failure": mixed_selection_score,
                        }[failure_name]
                        selection_score += float(quota_value) * float(type_selection_score)
                cell_key = _cell_key(b_bin, anis_bin, context_bin)
                cell_entries.append(
                    {
                        "cell_key": cell_key,
                        "b_bin": int(b_bin),
                        "anisotropy_bin": int(anis_bin),
                        "context_bin": int(context_bin),
                        "count": int(indices.size),
                        "unsafe_count": unsafe_count,
                        "unsafe_rate": unsafe_rate,
                        "b_failure_count": b_failure_count,
                        "b_failure_rate": b_failure_rate,
                        "head_mass_failure_count": head_failure_count,
                        "head_mass_failure_rate": head_failure_rate,
                        "mixed_failure_count": mixed_failure_count,
                        "mixed_failure_rate": mixed_failure_rate,
                        "head_mixed_count": head_mixed_count,
                        "head_mixed_rate": head_mixed_rate,
                        "mean_b_abs_z": float(np.mean(abs_z[indices, 3])),
                        "mean_any_abs_z": float(np.mean(np.max(abs_z[indices], axis=1))),
                        "b_BH_failure_selection_score": float(b_selection_score),
                        "head_mass_failure_selection_score": float(head_selection_score),
                        "mixed_failure_selection_score": float(mixed_selection_score),
                        "selection_score": float(selection_score),
                    }
                )
                preferred_members = indices[unsafe_labels[indices]]
                if preferred_members.size == 0:
                    preferred_members = indices
                selected_members_by_cell[cell_key] = np.asarray(preferred_members, dtype=int)
                selected_members_by_cell_and_type[cell_key] = {
                    failure_name: np.asarray(indices[failure_masks[failure_name][indices]], dtype=int)
                    for failure_name in failure_masks
                }

    cell_entries.sort(
        key=lambda item: (
            float(item["selection_score"]),
            float(item["unsafe_rate"]),
            float(item["head_mixed_rate"]),
            float(item["count"]),
        ),
        reverse=True,
    )
    if config.allocation_strategy == "balanced_failure_v2":
        max_cells = max(1, int(config.max_cells))
        type_quota_items = list(failure_type_quota.items())
        type_raw_cells = np.asarray([float(value) for _, value in type_quota_items], dtype=float) * float(max_cells)
        type_cell_counts = np.floor(type_raw_cells).astype(int)
        type_cell_remainder = int(max_cells - int(np.sum(type_cell_counts)))
        if type_cell_remainder > 0:
            order = np.argsort(-(type_raw_cells - type_cell_counts))
            for index in order[:type_cell_remainder].tolist():
                type_cell_counts[index] += 1
        chosen_cell_map: dict[str, dict[str, Any]] = {}
        for (failure_name, _), target_cells in zip(type_quota_items, type_cell_counts.tolist(), strict=True):
            if int(target_cells) <= 0:
                continue
            type_score_key = f"{failure_name}_selection_score"
            type_rate_key = {
                "b_BH_failure": "b_failure_rate",
                "head_mass_failure": "head_mass_failure_rate",
                "mixed_failure": "mixed_failure_rate",
            }[failure_name]
            ranked = sorted(
                cell_entries,
                key=lambda item: (
                    float(item[type_score_key]),
                    float(item[type_rate_key]),
                    float(item["count"]),
                ),
                reverse=True,
            )
            selected_for_type = 0
            for cell in ranked:
                if len(chosen_cell_map) >= max_cells:
                    break
                if float(cell[type_score_key]) <= 0.0:
                    continue
                cell_key = str(cell["cell_key"])
                if cell_key in chosen_cell_map:
                    continue
                chosen_cell_map[cell_key] = cell
                selected_for_type += 1
                if selected_for_type >= int(target_cells):
                    break
        if len(chosen_cell_map) < max_cells:
            for cell in cell_entries:
                if len(chosen_cell_map) >= max_cells:
                    break
                if float(cell["selection_score"]) <= 0.0 and chosen_cell_map:
                    continue
                chosen_cell_map.setdefault(str(cell["cell_key"]), cell)
        chosen_cells = list(chosen_cell_map.values())
    else:
        chosen_cells = [entry for entry in cell_entries if float(entry["selection_score"]) > 0.0][: max(1, int(config.max_cells))]
        if not chosen_cells:
            chosen_cells = cell_entries[: max(1, int(config.max_cells))]
    allocation: dict[str, int]
    allocation_by_failure_type: dict[str, dict[str, int]] = {}
    max_cell_capacity = max(1, int(np.ceil(float(config.max_cell_fraction) * float(config.densified_sample_count))))
    if config.allocation_strategy == "balanced_failure_v2":
        capacity_by_cell = {str(cell["cell_key"]): max_cell_capacity for cell in chosen_cells}
        type_quota_items = list(failure_type_quota.items())
        type_raw = np.asarray([float(value) for _, value in type_quota_items], dtype=float) * float(config.densified_sample_count)
        type_counts = np.floor(type_raw).astype(int)
        type_remainder = int(config.densified_sample_count - int(np.sum(type_counts)))
        if type_remainder > 0:
            order = np.argsort(-(type_raw - type_counts))
            for index in order[:type_remainder].tolist():
                type_counts[index] += 1
        allocation = {}
        for (failure_name, _), target_count in zip(type_quota_items, type_counts.tolist(), strict=True):
            if int(target_count) <= 0:
                allocation_by_failure_type[failure_name] = {}
                continue
            type_counts_by_cell = _allocate_capped_counts(
                int(target_count),
                chosen_cells,
                score_key=f"{failure_name}_selection_score",
                fallback_key=f"{failure_name}_count",
                capacity_by_cell=capacity_by_cell,
            )
            for cell_key, count in type_counts_by_cell.items():
                allocation[cell_key] = int(allocation.get(cell_key, 0) + count)
                capacity_by_cell[cell_key] = max(0, int(capacity_by_cell[cell_key] - count))
            allocation_by_failure_type[failure_name] = type_counts_by_cell
        allocated_total = int(sum(allocation.values()))
        remaining_total = int(config.densified_sample_count - allocated_total)
        if remaining_total > 0:
            fill_counts = _allocate_capped_counts(
                remaining_total,
                chosen_cells,
                score_key="selection_score",
                fallback_key="unsafe_count",
                capacity_by_cell=capacity_by_cell,
            )
            for cell_key, count in fill_counts.items():
                allocation[cell_key] = int(allocation.get(cell_key, 0) + count)
        for failure_name in failure_type_quota:
            allocation_by_failure_type.setdefault(failure_name, {})
    else:
        allocation = _allocate_counts(int(config.densified_sample_count), chosen_cells)

    chosen_cell_by_key = {str(cell["cell_key"]): dict(cell) for cell in chosen_cells}
    rng = np.random.default_rng(config.seed)
    sample_specs: list[ResidualSampleSpec] = []
    sample_metadata_by_id: dict[str, dict[str, Any]] = {}
    spec_manifest: list[dict[str, Any]] = []
    spec_index = 0
    cell_local_indices = {str(cell["cell_key"]): 0 for cell in chosen_cells}
    if config.allocation_strategy == "balanced_failure_v2":
        draw_plan: list[tuple[str, str | None, int]] = []
        for failure_name in failure_type_quota:
            for cell_key, count in allocation_by_failure_type.get(failure_name, {}).items():
                draw_plan.append((str(cell_key), str(failure_name), int(count)))
        for cell in chosen_cells:
            cell_key = str(cell["cell_key"])
            remaining = int(allocation.get(cell_key, 0))
            assigned = int(sum(count for plan_cell_key, _, count in draw_plan if plan_cell_key == cell_key))
            if remaining > assigned:
                draw_plan.append((cell_key, None, int(remaining - assigned)))
    else:
        draw_plan = [(str(cell["cell_key"]), None, int(allocation.get(str(cell["cell_key"]), 0))) for cell in chosen_cells]

    for cell_key, failure_name, n_allocated in draw_plan:
        if n_allocated <= 0:
            continue
        if failure_name is None:
            member_indices = np.asarray(selected_members_by_cell[cell_key], dtype=int)
            member_weights = np.asarray(abs_z[member_indices, 3], dtype=float)
        else:
            member_indices = np.asarray(selected_members_by_cell_and_type[cell_key][failure_name], dtype=int)
            member_weights = np.asarray(failure_priority[failure_name][member_indices], dtype=float)
        if member_indices.size == 0:
            member_indices = np.asarray(selected_members_by_cell[cell_key], dtype=int)
            member_weights = np.asarray(abs_z[member_indices, 3], dtype=float)
        if np.sum(member_weights) <= 0.0:
            member_weights = np.ones(member_indices.shape[0], dtype=float)
        probabilities = member_weights / np.sum(member_weights)
        draws = rng.choice(member_indices, size=n_allocated, replace=True, p=probabilities)
        for source_index in np.asarray(draws, dtype=int).tolist():
            cell = chosen_cell_by_key[cell_key]
            record = record_by_sample_id[sample_ids[source_index]]
            core_parameters = dict(record.get("core_parameters", {}))
            local_index = int(cell_local_indices[cell_key])
            cell_local_indices[cell_key] = local_index + 1
            sample_id = f"densify_{cell_key}_{local_index:04d}"
            seed = int(config.base_seed + spec_index)
            spec_index += 1
            spec = ResidualSampleSpec(
                sample_id=sample_id,
                seed=seed,
                population_overrides={str(key): float(value) for key, value in core_parameters.items()},
                note=f"Targeted densification from {cell_key} using source sample {sample_ids[source_index]}.",
            )
            sample_specs.append(spec)
            metadata = {
                "densification_cell": cell_key,
                "densification_cell_stats": dict(cell),
                "densification_failure_target": failure_name,
                "source_sample_id": str(sample_ids[source_index]),
                "source_core_parameters": {str(key): float(value) for key, value in core_parameters.items()},
                "source_mean_b_abs_z": float(abs_z[source_index, 3]),
                "source_mean_any_abs_z": float(np.max(abs_z[source_index])),
            }
            source_record_unit = record.get("pilot_unit_coordinates")
            if isinstance(source_record_unit, dict):
                metadata["source_pilot_unit_coordinates"] = {
                    str(key): float(value) for key, value in source_record_unit.items()
                }
            sample_metadata_by_id[sample_id] = metadata
            spec_manifest.append(
                {
                    "sample_id": sample_id,
                    "seed": seed,
                    "densification_cell": cell_key,
                    "densification_failure_target": failure_name,
                    "source_sample_id": str(sample_ids[source_index]),
                    "population_overrides": {str(key): float(value) for key, value in core_parameters.items()},
                }
            )

    return {
        "oof_asset_path": str(Path(config.oof_asset_path)),
        "dataset_index_path": str(Path(config.dataset_index_path)),
        "config_snapshot_path": str(Path(config.config_snapshot_path)),
        "global_unsafe_rate": global_unsafe_rate,
        "global_failure_rates": global_failure_rates,
        "allocation_strategy": str(config.allocation_strategy),
        "max_cell_fraction": float(config.max_cell_fraction),
        "failure_type_quota": failure_type_quota,
        "b_edges": [float(b_edges[0]), float(b_edges[1])],
        "anisotropy_edges": [float(anis_edges[0]), float(anis_edges[1])],
        "context_edges": [float(context_edges[0]), float(context_edges[1])],
        "cell_entries": cell_entries,
        "selected_cells": chosen_cells,
        "allocation": allocation,
        "allocation_by_failure_type": allocation_by_failure_type,
        "sample_specs": sample_specs,
        "sample_metadata_by_id": sample_metadata_by_id,
        "spec_manifest": spec_manifest,
    }


def _write_summary(plan: dict[str, Any], path: Path, dataset_result: dict[str, Any] | None) -> None:
    lines = [
        "# Targeted Densification Summary",
        "",
        f"- oof_asset: `{plan['oof_asset_path']}`",
        f"- dataset_index: `{plan['dataset_index_path']}`",
        f"- config_snapshots: `{plan['config_snapshot_path']}`",
        f"- allocation_strategy: `{plan['allocation_strategy']}`",
        f"- max_cell_fraction: {plan['max_cell_fraction']:.3f}",
        f"- global_unsafe_rate: {plan['global_unsafe_rate']:.4f}",
        f"- selected_cell_count: {len(plan['selected_cells'])}",
        f"- densified_sample_count: {len(plan['spec_manifest'])}",
        "",
        "## Selected Cells",
        "",
    ]
    for cell in plan["selected_cells"]:
        allocation = int(plan["allocation"].get(cell["cell_key"], 0))
        lines.append(
            f"- {cell['cell_key']}: alloc={allocation}, unsafe_rate={cell['unsafe_rate']:.4f}, b_rate={cell['b_failure_rate']:.4f}, head_rate={cell['head_mass_failure_rate']:.4f}, mixed_rate={cell['mixed_failure_rate']:.4f}, count={cell['count']}, selection_score={cell['selection_score']:.4f}"
        )
    if plan["allocation_by_failure_type"]:
        lines.extend(["", "## Allocation By Failure Type", ""])
        for failure_name, per_cell in plan["allocation_by_failure_type"].items():
            total = int(sum(int(value) for value in per_cell.values()))
            if not per_cell:
                lines.append(f"- {failure_name}: alloc=0")
                continue
            detail = ", ".join(
                f"{cell_key}:{int(count)}"
                for cell_key, count in sorted(per_cell.items())
            )
            lines.append(f"- {failure_name}: alloc={total}; {detail}")
    if dataset_result is not None:
        lines.extend(
            [
                "",
                "## Generated Dataset",
                "",
                f"- dataset_path: `{dataset_result['dataset_path']}`",
                f"- dataset_index_path: `{dataset_result['dataset_index_path']}`",
                f"- n_samples: {dataset_result['n_samples']}",
            ]
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def run_residual_densify(config: ResidualDensifyConfig) -> dict[str, Any]:
    if not config.oof_asset_path.strip():
        raise ValueError("'oof_asset_path' must be a non-empty string.")
    if not config.dataset_index_path.strip():
        raise ValueError("'dataset_index_path' must be a non-empty string.")
    if not config.config_snapshot_path.strip():
        raise ValueError("'config_snapshot_path' must be a non-empty string.")
    if not config.output_dir.strip():
        raise ValueError("'output.directory' must be a non-empty string.")
    if config.allocation_strategy not in {"unsafe_rate_v1", "balanced_failure_v2"}:
        raise ValueError("allocation_strategy must be one of {'unsafe_rate_v1', 'balanced_failure_v2'}.")
    if not (0.0 < float(config.max_cell_fraction) <= 1.0):
        raise ValueError("max_cell_fraction must be in (0, 1].")

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    plan = _build_cell_plan(config)
    manifest_path = output_dir / "densification_specs.json"
    manifest_path.write_text(json.dumps(plan["spec_manifest"], indent=2, ensure_ascii=False), encoding="utf-8")
    result_payload = {
        key: value
        for key, value in plan.items()
        if key not in {"sample_specs", "sample_metadata_by_id"}
    }
    result_payload["densification_specs_path"] = str(manifest_path)
    dataset_result = None
    if config.generate_dataset:
        base_config = _config_from_snapshot(_load_snapshot(config.config_snapshot_path))
        dataset_result = _generate_residual_dataset(
            base_config,
            output_dir / "targeted_dataset",
            dataset_version="residual_v1_pilot_targeted_densified_v1",
            dataset_filename="residual_v1_pilot_targeted_densified_dataset.npz",
            sample_specs=list(plan["sample_specs"]),
            validate=bool(config.validate),
            validate_fn=None,
            sample_metadata_by_id=dict(plan["sample_metadata_by_id"]),
            extra_index_payload={
                "densification_summary": {
                    "selected_cells": plan["selected_cells"],
                    "allocation": plan["allocation"],
                    "global_unsafe_rate": plan["global_unsafe_rate"],
                },
                "source_dataset_index_path": str(Path(config.dataset_index_path)),
                "source_oof_asset_path": str(Path(config.oof_asset_path)),
            },
            persist_run_outputs=bool(config.persist_run_outputs),
        )
        result_payload["generated_dataset"] = {
            "dataset_path": str(dataset_result["dataset_path"]),
            "dataset_index_path": str(dataset_result["dataset_index_path"]),
            "n_samples": int(dataset_result["n_samples"]),
        }
    result_path = write_output(result_payload, str(output_dir), config.result_filename)
    summary_path = output_dir / config.summary_filename
    _write_summary(result_payload, summary_path, dataset_result)
    return {
        "result_path": result_path,
        "summary_path": summary_path,
        "dataset_result": dataset_result,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build and optionally generate a targeted residual-v1 densification shard.")
    parser.add_argument("--config", required=True, help="Path to densification YAML config.")
    args = parser.parse_args(argv)
    config = load_residual_densify_config(args.config)
    outputs = run_residual_densify(config)
    print(str(outputs["result_path"]))
    print(str(outputs["summary_path"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
