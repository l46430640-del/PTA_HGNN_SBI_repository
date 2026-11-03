from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
RECOVERY_DIR = ROOT / "outputs" / "heavy_asset_recovery_0522"

TRAIN_DATASET_DIR = ROOT / "outputs" / "residual_v1_realism_wsl_16384"
TRAIN_DATASET_PATH = TRAIN_DATASET_DIR / "residual_v1_pilot_dataset_merged.npz"
TRAIN_INDEX_PATH = TRAIN_DATASET_DIR / "dataset_index_merged.json"

EXTERNAL_DATASET_DIR = ROOT / "outputs" / "residual_v1_realism_wsl_test_256"
EXTERNAL_DATASET_PATH = EXTERNAL_DATASET_DIR / "residual_v1_pilot_dataset.npz"

HGNN_OUTPUT_DIR = ROOT / "outputs" / "hgnn_train_residual_realism_wsl_16384_formal"
HGNN_CHECKPOINT_PATH = HGNN_OUTPUT_DIR / "hgnn_encoder_checkpoint.pt"

POSTERIOR_OUTPUT_DIR = ROOT / "outputs" / "sbi_reduced_astrophysical_mainline"
POSTERIOR_ARTIFACT_PATH = POSTERIOR_OUTPUT_DIR / "sbi_reduced_posterior_artifact.pt"

EXTERNAL_POSTERIOR_DIR = ROOT / "outputs" / "sbi_reduced_external_test_wsl_256_mainline"
EXTERNAL_POSTERIOR_PATH = EXTERNAL_POSTERIOR_DIR / "external_test_results.json"

BASE_CONFIG_PATH = ROOT / "configs" / "prototype_realism_minimal.yaml"
HGNN_TEMPLATE_CONFIG_PATH = ROOT / "configs" / "hgnn_train_residual_realism_formal.yaml"
SBI_CONFIG_PATH = ROOT / "configs" / "sbi_reduced_astrophysical_mainline.yaml"

HEAVY_ASSETS = {
    "training_dataset_16k": TRAIN_DATASET_PATH,
    "reduced_hgnn_checkpoint": HGNN_CHECKPOINT_PATH,
    "reduced_posterior_artifact": POSTERIOR_ARTIFACT_PATH,
    "external_dataset_256": EXTERNAL_DATASET_PATH,
    "external_posterior_result": EXTERNAL_POSTERIOR_PATH,
}

DATASET_REQUIRED_KEYS = (
    "sample_ids",
    "core_parameter_names",
    "core_parameters",
    "background_cross_power",
    "foreground_cross_power",
    "split_foreground_power_total",
    "split_background_power_total",
    "split_foreground_fourth_total",
    "anisotropy_contrast_per_frequency",
)


def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable(payload), indent=2, ensure_ascii=False), encoding="utf-8")


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path, *, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _asset_record(path: Path, *, hash_file: bool = False) -> dict[str, Any]:
    exists = path.exists()
    record: dict[str, Any] = {
        "path": path,
        "exists": bool(exists),
        "size_bytes": int(path.stat().st_size) if exists and path.is_file() else None,
        "last_write_time": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(path.stat().st_mtime))
        if exists
        else None,
    }
    if exists and path.is_file() and hash_file:
        record["sha256"] = _sha256(path)
    return record


def audit_assets(*, hash_files: bool = False) -> dict[str, Any]:
    records = {name: _asset_record(path, hash_file=hash_files) for name, path in HEAVY_ASSETS.items()}
    return {
        "ready": bool(all(record["exists"] for record in records.values())),
        "assets": records,
        "python_executable": sys.executable,
        "cwd": Path.cwd(),
        "time": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime()),
    }


def search_existing_assets(search_roots: list[Path]) -> dict[str, Any]:
    targets = {path.name: path for path in HEAVY_ASSETS.values()}
    found: dict[str, list[dict[str, Any]]] = {name: [] for name in targets}
    for root in search_roots:
        if not root.exists():
            continue
        for current_root, _, files in os.walk(root):
            current = Path(current_root)
            if ".git" in current.parts:
                continue
            for filename in files:
                if filename not in targets:
                    continue
                candidate = current / filename
                canonical = targets[filename]
                if candidate.resolve() == canonical.resolve():
                    continue
                found[filename].append(_asset_record(candidate, hash_file=False))
    return {
        "search_roots": search_roots,
        "matches": found,
        "restorable_exact_matches": {
            filename: [record for record in records if Path(record["path"]).is_file()]
            for filename, records in found.items()
        },
    }


@dataclass(frozen=True)
class ShardSpec:
    index: int
    start: int
    stop: int
    output_dir: Path


def _generate_dataset_shard_worker(
    config_path: str,
    shard: ShardSpec,
    sample_specs: list[Any],
    metadata_by_id: dict[str, dict[str, Any]],
    sampling_design: dict[str, Any],
) -> dict[str, Any]:
    from pta_sbi_hgnn.residual_dataset import _as_config, _generate_residual_dataset

    base_config = _as_config(config_path)
    shard_specs = sample_specs[shard.start : shard.stop]
    result = _generate_residual_dataset(
        base_config,
        shard.output_dir,
        dataset_version="residual_v1_pilot_recovery_shard",
        dataset_filename="residual_v1_pilot_dataset.npz",
        sample_specs=shard_specs,
        validate=False,
        validate_fn=None,
        sample_metadata_by_id=metadata_by_id,
        extra_index_payload={
            "sampling_design": sampling_design,
            "shard_index": int(shard.index),
            "global_start": int(shard.start),
            "global_stop": int(shard.stop),
        },
        persist_run_outputs=False,
    )
    return {
        "shard_index": int(shard.index),
        "start": int(shard.start),
        "stop": int(shard.stop),
        "dataset_path": result["dataset_path"],
        "dataset_index_path": result["dataset_index_path"],
        "config_snapshots_path": result["config_snapshots_path"],
        "n_samples": int(result["n_samples"]),
    }


def build_pilot_design(
    config_path: Path,
    n_samples: int,
    *,
    design: str = "memory_bounded_lhs",
) -> tuple[list[Any], dict[str, Any], dict[str, dict[str, Any]]]:
    if design == "maximin":
        return build_maximin_pilot_design(config_path, n_samples)
    if design == "memory_bounded_lhs":
        return build_memory_bounded_lhs_design(config_path, n_samples)
    raise ValueError(f"Unsupported pilot design: {design}")


def build_maximin_pilot_design(config_path: Path, n_samples: int) -> tuple[list[Any], dict[str, Any], dict[str, dict[str, Any]]]:
    from pta_sbi_hgnn.residual_dataset import _as_config, _build_residual_v1_pilot_sample_specs

    base_config = _as_config(config_path)
    return _build_residual_v1_pilot_sample_specs(base_config, n_samples=int(n_samples))


def build_memory_bounded_lhs_design(config_path: Path, n_samples: int) -> tuple[list[Any], dict[str, Any], dict[str, dict[str, Any]]]:
    from pta_sbi_hgnn.residual_dataset import (
        ResidualSampleSpec,
        _as_config,
        _lhs_unit_batch,
        _pairwise_min_distance,
        _pilot_anchor_unit_points,
        _pilot_parameter_names,
        _pilot_population_overrides,
        _pilot_rejection_rule_matches,
        _pilot_unit_coordinates,
    )

    base_config = _as_config(config_path)
    anchor_ids, anchor_points = _pilot_anchor_unit_points()
    if n_samples < len(anchor_ids):
        raise ValueError(f"Pilot sample count {n_samples} is smaller than the required anchor count {len(anchor_ids)}.")

    n_lhs_samples = int(n_samples) - len(anchor_ids)
    rng = np.random.default_rng(int(base_config.seed) + 20260409)
    accepted: list[np.ndarray] = []
    candidate_attempts = 0
    rejected_candidates = 0
    rejection_counts: dict[str, int] = {}
    batch_size = min(max(1024, n_lhs_samples // 16), 4096)
    while len(accepted) < n_lhs_samples:
        batch = _lhs_unit_batch(batch_size, len(_pilot_parameter_names()), rng)
        for unit_point in batch:
            candidate_attempts += 1
            matched_rules = _pilot_rejection_rule_matches(unit_point)
            if matched_rules:
                rejected_candidates += 1
                for rule_id in matched_rules:
                    rejection_counts[str(rule_id)] = rejection_counts.get(str(rule_id), 0) + 1
                continue
            accepted.append(np.asarray(unit_point, dtype=float))
            if len(accepted) >= n_lhs_samples:
                break
    selected_lhs = np.asarray(accepted[:n_lhs_samples], dtype=float)

    sample_specs: list[Any] = []
    sample_metadata_by_id: dict[str, dict[str, Any]] = {}
    for index, (sample_id, unit_point) in enumerate(zip(anchor_ids, anchor_points, strict=True)):
        overrides = _pilot_population_overrides(unit_point)
        sample_specs.append(
            ResidualSampleSpec(
                sample_id=sample_id,
                seed=int(base_config.seed + index),
                population_overrides=overrides,
                note="Pilot boundary anchor sample for residual v1 recovery QC.",
            )
        )
        sample_metadata_by_id[sample_id] = {
            "sampling_source": "anchor",
            "pilot_unit_coordinates": _pilot_unit_coordinates(unit_point),
            "pilot_sampled_parameters": overrides,
        }

    for lhs_index, unit_point in enumerate(selected_lhs):
        sample_id = f"pilot_lhs_{lhs_index:05d}"
        overrides = _pilot_population_overrides(unit_point)
        sample_specs.append(
            ResidualSampleSpec(
                sample_id=sample_id,
                seed=int(base_config.seed + len(anchor_ids) + lhs_index),
                population_overrides=overrides,
                note="Memory-bounded transformed-space LHS sample for residual v1 recovery.",
            )
        )
        sample_metadata_by_id[sample_id] = {
            "sampling_source": "lhs_memory_bounded",
            "pilot_unit_coordinates": _pilot_unit_coordinates(unit_point),
            "pilot_sampled_parameters": overrides,
        }

    all_unit_points = np.vstack([anchor_points, selected_lhs]) if selected_lhs.size else np.asarray(anchor_points, dtype=float)
    diagnostic_count = min(int(all_unit_points.shape[0]), 1024)
    lhs_diagnostic_count = min(int(selected_lhs.shape[0]), 1024)
    sampling_design = {
        "dataset_version": "residual_v1_pilot_memory_bounded_lhs_recovery",
        "sampling_method": (
            "memory-bounded transformed-space LHS with the same population-parameter mapping, "
            "boundary anchors, and hard rejection rules as the residual-v1 pilot design; "
            "global greedy maximin selection is intentionally skipped to avoid WSL memory blow-up at 16k samples"
        ),
        "n_samples_requested": int(n_samples),
        "n_anchor_samples": int(len(anchor_ids)),
        "n_lhs_samples": int(n_lhs_samples),
        "candidate_generation": {
            "candidate_attempts": int(candidate_attempts),
            "accepted_candidates_before_truncation": int(len(accepted)),
            "rejected_candidates": int(rejected_candidates),
            "rejection_ratio": float(rejected_candidates) / max(float(candidate_attempts), 1.0),
            "batch_size": int(batch_size),
        },
        "rejection_counts_by_rule": rejection_counts,
        "selected_design_min_distance_diagnostic": _pairwise_min_distance(all_unit_points[:diagnostic_count]),
        "selected_lhs_min_distance_diagnostic": _pairwise_min_distance(selected_lhs[:lhs_diagnostic_count]),
        "distance_diagnostic_sample_count": int(diagnostic_count),
    }
    return sample_specs, sampling_design, sample_metadata_by_id


def merge_dataset_shards(
    shard_records: list[dict[str, Any]],
    output_dir: Path,
    *,
    dataset_filename: str,
    index_filename: str,
    dataset_version: str,
    sampling_design: dict[str, Any],
) -> dict[str, Any]:
    ordered = sorted(shard_records, key=lambda item: int(item["shard_index"]))
    if not ordered:
        raise ValueError("No shard records were supplied for merging.")
    output_dir.mkdir(parents=True, exist_ok=True)

    shard_arrays: list[dict[str, np.ndarray]] = []
    shard_counts: list[int] = []
    for record in ordered:
        with np.load(Path(record["dataset_path"]), allow_pickle=False) as handle:
            arrays = {key: handle[key] for key in handle.files}
        count = int(arrays["sample_ids"].shape[0])
        shard_arrays.append(arrays)
        shard_counts.append(count)

    merged_arrays: dict[str, np.ndarray] = {}
    first = shard_arrays[0]
    first_count = shard_counts[0]
    for key, first_value in first.items():
        values = [arrays[key] for arrays in shard_arrays]
        if first_value.ndim >= 1 and first_value.shape[0] == first_count:
            merged_arrays[key] = _concatenate_sample_arrays(key, values)
        else:
            for value in values[1:]:
                if first_value.shape != value.shape:
                    raise ValueError(f"Cannot merge non-sample array {key!r}: shard values differ.")
                if np.issubdtype(first_value.dtype, np.number) and np.issubdtype(value.dtype, np.number):
                    matches = bool(np.allclose(first_value, value, equal_nan=True))
                else:
                    matches = bool(np.array_equal(first_value, value))
                if not matches:
                    raise ValueError(f"Cannot merge non-sample array {key!r}: shard values differ.")
            merged_arrays[key] = first_value

    dataset_path = output_dir / dataset_filename
    np.savez_compressed(dataset_path, **merged_arrays)

    merged_snapshots: list[dict[str, Any]] = []
    merged_records: list[dict[str, Any]] = []
    for record in ordered:
        snapshots = _load_json(Path(record["config_snapshots_path"]))
        index_payload = _load_json(Path(record["dataset_index_path"]))
        offset = len(merged_snapshots)
        merged_snapshots.extend(snapshots)
        for sample_record in index_payload.get("sample_records", []):
            item = dict(sample_record)
            item["config_snapshot_index"] = int(item.get("config_snapshot_index", 0)) + offset
            merged_records.append(item)

    config_snapshot_path = output_dir / "config_snapshots_merged.json"
    _write_json(config_snapshot_path, {"config_snapshots": merged_snapshots})
    # Also provide the legacy plain-list form for older utilities.
    config_snapshot_legacy_path = output_dir / "config_snapshots.json"
    config_snapshot_legacy_path.write_text(json.dumps(_jsonable(merged_snapshots), indent=2), encoding="utf-8")

    index_payload = {
        "dataset_version": dataset_version,
        "dataset_path": dataset_path,
        "n_samples": int(sum(shard_counts)),
        "sample_records": merged_records,
        "config_snapshot_path": config_snapshot_legacy_path,
        "config_snapshot_merged_object_path": config_snapshot_path,
        "sampling_design": sampling_design,
        "shards": ordered,
        "persist_run_outputs": False,
    }
    index_path = output_dir / index_filename
    _write_json(index_path, index_payload)
    return {
        "dataset_path": dataset_path,
        "dataset_index_path": index_path,
        "config_snapshot_path": config_snapshot_legacy_path,
        "n_samples": int(sum(shard_counts)),
        "shard_count": len(ordered),
    }


def _sample_pad_value(key: str, dtype: np.dtype[Any]) -> Any:
    if key in {"toa_mjd", "toa_seconds", "observing_frequency_mhz"}:
        return np.nan
    if np.issubdtype(dtype, np.bool_):
        return False
    if np.issubdtype(dtype, np.str_):
        return ""
    return 0


def _concatenate_sample_arrays(key: str, values: list[np.ndarray]) -> np.ndarray:
    reference = values[0]
    if all(value.shape[1:] == reference.shape[1:] for value in values):
        return np.concatenate(values, axis=0)

    ndim = reference.ndim
    if any(value.ndim != ndim for value in values):
        raise ValueError(f"Cannot merge sample array {key!r}: shard ranks differ.")

    max_shape = tuple(max(int(value.shape[axis]) for value in values) for axis in range(1, ndim))
    padded: list[np.ndarray] = []
    for value in values:
        target_shape = (int(value.shape[0]), *max_shape)
        fill = _sample_pad_value(key, value.dtype)
        block = np.full(target_shape, fill, dtype=value.dtype)
        slices = (slice(None),) + tuple(slice(0, int(value.shape[axis])) for axis in range(1, ndim))
        block[slices] = value
        padded.append(block)
    return np.concatenate(padded, axis=0)


def validate_dataset(path: Path, expected_n: int | None = None) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as handle:
        keys = set(handle.files)
        missing = [key for key in DATASET_REQUIRED_KEYS if key not in keys]
        n_samples = int(handle["sample_ids"].shape[0]) if "sample_ids" in keys else 0
        core_names = [str(item) for item in handle["core_parameter_names"].tolist()] if "core_parameter_names" in keys else []
        core_shape = tuple(int(item) for item in handle["core_parameters"].shape) if "core_parameters" in keys else ()
    return {
        "path": path,
        "exists": path.exists(),
        "n_samples": n_samples,
        "expected_n_samples": expected_n,
        "sample_count_ok": bool(expected_n is None or n_samples == expected_n),
        "missing_required_keys": missing,
        "core_parameter_names": core_names,
        "core_shape": core_shape,
        "ok": bool(path.exists() and not missing and (expected_n is None or n_samples == expected_n)),
    }


def generate_training_dataset(
    *,
    config_path: Path,
    n_samples: int,
    shard_size: int,
    workers: int,
    design: str,
    force: bool,
) -> dict[str, Any]:
    if TRAIN_DATASET_PATH.exists() and not force:
        return {"status": "skipped_existing", "validation": validate_dataset(TRAIN_DATASET_PATH, n_samples)}

    sample_specs, sampling_design, metadata_by_id = build_pilot_design(config_path, n_samples, design=design)
    shard_dir = RECOVERY_DIR / "training_shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    shards = [
        ShardSpec(index=i, start=start, stop=min(start + shard_size, n_samples), output_dir=shard_dir / f"shard_{i:03d}")
        for i, start in enumerate(range(0, n_samples, shard_size))
    ]

    records: list[dict[str, Any]] = []
    if workers <= 1:
        for shard in shards:
            records.append(
                _generate_dataset_shard_worker(str(config_path), shard, sample_specs, metadata_by_id, sampling_design)
            )
    else:
        with ProcessPoolExecutor(max_workers=int(workers)) as executor:
            futures = [
                executor.submit(
                    _generate_dataset_shard_worker,
                    str(config_path),
                    shard,
                    sample_specs,
                    metadata_by_id,
                    sampling_design,
                )
                for shard in shards
            ]
            for future in as_completed(futures):
                records.append(future.result())

    merge_result = merge_dataset_shards(
        records,
        TRAIN_DATASET_DIR,
        dataset_filename=TRAIN_DATASET_PATH.name,
        index_filename=TRAIN_INDEX_PATH.name,
        dataset_version="residual_v1_realism_wsl_16384_recovered",
        sampling_design=sampling_design,
    )
    validation = validate_dataset(TRAIN_DATASET_PATH, n_samples)
    return {"status": "generated", "merge": merge_result, "validation": validation}


def generate_external_dataset(*, config_path: Path, n_samples: int, force: bool) -> dict[str, Any]:
    if EXTERNAL_DATASET_PATH.exists() and not force:
        return {"status": "skipped_existing", "validation": validate_dataset(EXTERNAL_DATASET_PATH, n_samples)}
    from pta_sbi_hgnn.residual_dataset import generate_residual_v1_pilot_dataset

    result = generate_residual_v1_pilot_dataset(
        config_path,
        EXTERNAL_DATASET_DIR,
        n_samples=n_samples,
        validate=False,
        persist_run_outputs=False,
    )
    validation = validate_dataset(EXTERNAL_DATASET_PATH, n_samples)
    return {"status": "generated", "result": result, "validation": validation}


def train_hgnn_checkpoint(*, force: bool) -> dict[str, Any]:
    if HGNN_CHECKPOINT_PATH.exists() and not force:
        return {"status": "skipped_existing", "asset": _asset_record(HGNN_CHECKPOINT_PATH)}
    from pta_sbi_hgnn.hgnn_train import load_hgnn_train_config, run_hgnn_training, save_hgnn_training_outputs

    base_config = load_hgnn_train_config(HGNN_TEMPLATE_CONFIG_PATH)
    config = dataclasses.replace(
        base_config,
        dataset_path=str(TRAIN_DATASET_PATH),
        output_dir=str(HGNN_OUTPUT_DIR),
        batch_size=512,
        max_epochs=30,
        device="cpu",
    )
    result = run_hgnn_training(config)
    paths = save_hgnn_training_outputs(result, config)
    return {"status": "generated", "paths": paths, "asset": _asset_record(HGNN_CHECKPOINT_PATH)}


def train_reduced_posterior(*, force: bool) -> dict[str, Any]:
    if POSTERIOR_ARTIFACT_PATH.exists() and not force:
        return {"status": "skipped_existing", "asset": _asset_record(POSTERIOR_ARTIFACT_PATH)}
    from pta_sbi_hgnn.sbi_4d import load_sbi_4d_config, run_sbi_4d, save_sbi_4d_outputs

    config = load_sbi_4d_config(SBI_CONFIG_PATH)
    result = run_sbi_4d(config)
    paths = save_sbi_4d_outputs(result, config)
    return {"status": "generated", "paths": paths, "asset": _asset_record(POSTERIOR_ARTIFACT_PATH)}


def evaluate_external_posterior(*, force: bool, num_posterior_samples: int, max_evaluations: int) -> dict[str, Any]:
    if EXTERNAL_POSTERIOR_PATH.exists() and not force:
        return {"status": "skipped_existing", "asset": _asset_record(EXTERNAL_POSTERIOR_PATH)}
    from pta_sbi_hgnn.hgnn_data_adapter import adapt_residual_v1_formal_dataset
    from pta_sbi_hgnn.sbi_4d import evaluate_saved_sbi_4d_posterior

    EXTERNAL_POSTERIOR_DIR.mkdir(parents=True, exist_ok=True)
    adapted_paths = adapt_residual_v1_formal_dataset(
        EXTERNAL_DATASET_PATH,
        EXTERNAL_POSTERIOR_DIR / "adapted_external_dataset",
    )
    result = evaluate_saved_sbi_4d_posterior(
        POSTERIOR_ARTIFACT_PATH,
        dataset_path=str(adapted_paths["dataset_path"]),
        device="cpu",
        num_posterior_samples=int(num_posterior_samples),
        max_evaluations=int(max_evaluations),
        seed=2026,
    )
    result["raw_dataset_path"] = str(EXTERNAL_DATASET_PATH)
    result["adapted_dataset_path"] = str(adapted_paths["dataset_path"])
    _write_json(EXTERNAL_POSTERIOR_PATH, result)
    lines = [
        "# Reduced posterior external evaluation",
        "",
        f"- artifact: `{POSTERIOR_ARTIFACT_PATH.as_posix()}`",
        f"- dataset: `{EXTERNAL_DATASET_PATH.as_posix()}`",
        f"- n_evaluated: {result['n_evaluated']}",
        f"- targets: {', '.join(result['target_names'])}",
        "",
    ]
    coverage = result["results"]["empirical_coverage"]
    for i, target in enumerate(result["target_names"]):
        lines.extend(
            [
                f"## {target}",
                "",
                f"- posterior_mean_mae: {result['results']['posterior_mean_mae'][i]:.6e}",
                f"- posterior_std_mean: {result['results']['posterior_std_mean'][i]:.6e}",
                f"- coverage_90: {coverage['0.9'][i]:.3f}",
                "",
            ]
        )
    (EXTERNAL_POSTERIOR_DIR / "external_test_summary.md").write_text("\n".join(lines), encoding="utf-8")
    return {"status": "generated", "path": EXTERNAL_POSTERIOR_PATH, "asset": _asset_record(EXTERNAL_POSTERIOR_PATH)}


def restore_from_exact_matches(search_result: dict[str, Any], *, force: bool) -> dict[str, Any]:
    copied: dict[str, Any] = {}
    by_filename = {path.name: path for path in HEAVY_ASSETS.values()}
    for filename, canonical in by_filename.items():
        if canonical.exists() and not force:
            continue
        matches = search_result.get("restorable_exact_matches", {}).get(filename, [])
        if not matches:
            continue
        source = Path(matches[0]["path"])
        canonical.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, canonical)
        copied[filename] = {"source": source, "target": canonical, "sha256": _sha256(canonical)}
    return copied


def run(args: argparse.Namespace) -> dict[str, Any]:
    RECOVERY_DIR.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {
        "requested_stage": args.stage,
        "start_audit": audit_assets(hash_files=False),
        "steps": {},
    }

    if args.stage in {"all", "search"}:
        roots = [Path(item) for item in args.search_root]
        search_result = search_existing_assets(roots)
        copied = restore_from_exact_matches(search_result, force=args.force)
        manifest["steps"]["search"] = {"result": search_result, "copied": copied}
        _write_json(RECOVERY_DIR / "asset_restore_manifest.json", manifest)
        if args.stage == "search":
            manifest["end_audit"] = audit_assets(hash_files=False)
            _write_json(RECOVERY_DIR / "asset_restore_manifest.json", manifest)
            return manifest

    if args.stage in {"all", "datasets"}:
        manifest["steps"]["training_dataset"] = generate_training_dataset(
            config_path=BASE_CONFIG_PATH,
            n_samples=int(args.training_samples),
            shard_size=int(args.shard_size),
            workers=int(args.workers),
            design=str(args.training_design),
            force=bool(args.force),
        )
        _write_json(RECOVERY_DIR / "asset_restore_manifest.json", manifest)
        manifest["steps"]["external_dataset"] = generate_external_dataset(
            config_path=BASE_CONFIG_PATH,
            n_samples=int(args.external_samples),
            force=bool(args.force),
        )
        _write_json(RECOVERY_DIR / "asset_restore_manifest.json", manifest)

    if args.stage in {"all", "hgnn"}:
        manifest["steps"]["hgnn_checkpoint"] = train_hgnn_checkpoint(force=bool(args.force))
        _write_json(RECOVERY_DIR / "asset_restore_manifest.json", manifest)

    if args.stage in {"all", "posterior"}:
        manifest["steps"]["reduced_posterior"] = train_reduced_posterior(force=bool(args.force))
        _write_json(RECOVERY_DIR / "asset_restore_manifest.json", manifest)

    if args.stage in {"all", "external"}:
        manifest["steps"]["external_posterior"] = evaluate_external_posterior(
            force=bool(args.force),
            num_posterior_samples=int(args.num_posterior_samples),
            max_evaluations=int(args.max_evaluations),
        )
        _write_json(RECOVERY_DIR / "asset_restore_manifest.json", manifest)

    manifest["end_audit"] = audit_assets(hash_files=bool(args.hash_final_assets))
    _write_json(RECOVERY_DIR / "asset_restore_manifest.json", manifest)
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Recover missing heavy assets for the 0522 manuscript supplement.")
    parser.add_argument(
        "--stage",
        choices=("all", "search", "datasets", "hgnn", "posterior", "external", "audit"),
        default="all",
    )
    parser.add_argument("--training-samples", type=int, default=16384)
    parser.add_argument("--external-samples", type=int, default=256)
    parser.add_argument("--shard-size", type=int, default=256)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--training-design", choices=("memory_bounded_lhs", "maximin"), default="memory_bounded_lhs")
    parser.add_argument("--num-posterior-samples", type=int, default=256)
    parser.add_argument("--max-evaluations", type=int, default=256)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--hash-final-assets", action="store_true")
    parser.add_argument(
        "--search-root",
        action="append",
        default=[str(ROOT)],
        help="Root searched for exact filename matches before regeneration. Can be repeated.",
    )
    args = parser.parse_args(argv)

    if args.stage == "audit":
        payload = audit_assets(hash_files=bool(args.hash_final_assets))
        _write_json(RECOVERY_DIR / "asset_restore_manifest.json", {"end_audit": payload})
        print(json.dumps(_jsonable(payload), indent=2, ensure_ascii=False))
        return 0

    payload = run(args)
    print(json.dumps(_jsonable(payload.get("end_audit", payload)), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
