from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_PRIMARY_FEATURE_FIELD = "total_cross_power_pairs"
DEFAULT_TARGET_NAMES = ("phi_star", "epsilon0", "M_BH_max", "beta", "gamma", "b_BH")
_PHI_EFFECTIVE_TARGET = "phi_eff"
_MASS_SIDE_EFFECTIVE_TARGET = "m_eff"
_MASS_SIDE_LOGM_TARGET = "ell_M"
_MASS_SIDE_LOGM_PIVOT_MSUN = 1.0e10
_PHI_EFFECTIVE_PHI_WEIGHT = 1.0 / np.sqrt(2.0)
_PHI_EFFECTIVE_BETA_WEIGHT = -1.0 / np.sqrt(2.0)
_MASS_SIDE_PHI_WEIGHT = 0.2500595212499293
_MASS_SIDE_LOGM_WEIGHT = 0.9682304662797262
_DERIVED_TARGETS = {
    _PHI_EFFECTIVE_TARGET,
    _MASS_SIDE_EFFECTIVE_TARGET,
    _MASS_SIDE_LOGM_TARGET,
}


@dataclass(frozen=True)
class BenchmarkSplit:
    name: str
    indices: np.ndarray
    sample_ids: tuple[str, ...]
    sample_names: tuple[str, ...]
    targets: np.ndarray
    features: np.ndarray

    @property
    def n_samples(self) -> int:
        return int(self.indices.shape[0])


@dataclass(frozen=True)
class BenchmarkDataset:
    dataset_path: Path
    dataset_index_path: Path | None
    feature_field: str
    auxiliary_fields: tuple[str, ...]
    target_names: tuple[str, ...]
    sample_ids: tuple[str, ...]
    sample_names: tuple[str, ...]
    sample_notes: tuple[str, ...]
    target_matrix: np.ndarray
    primary_features: np.ndarray
    auxiliary_feature_blocks: dict[str, np.ndarray]
    feature_matrix: np.ndarray
    raw_arrays: dict[str, np.ndarray]
    dataset_index: dict[str, Any] | None

    @property
    def n_samples(self) -> int:
        return int(self.target_matrix.shape[0])

    @property
    def n_features(self) -> int:
        return int(self.feature_matrix.shape[1])

    def subset(self, indices: np.ndarray | list[int], name: str) -> BenchmarkSplit:
        selection = np.asarray(indices, dtype=int)
        return BenchmarkSplit(
            name=name,
            indices=selection,
            sample_ids=tuple(self.sample_ids[index] for index in selection.tolist()),
            sample_names=tuple(self.sample_names[index] for index in selection.tolist()),
            targets=self.target_matrix[selection],
            features=self.feature_matrix[selection],
        )


def _decode_string_array(array: np.ndarray) -> tuple[str, ...]:
    return tuple(str(item) for item in np.asarray(array).tolist())


def _load_npz_arrays(dataset_path: Path) -> dict[str, np.ndarray]:
    with np.load(dataset_path, allow_pickle=False) as handle:
        return {key: handle[key] for key in handle.files}


def _resolve_dataset_path(dataset_path_or_dir: str | Path) -> Path:
    candidate = Path(dataset_path_or_dir)
    if candidate.is_dir():
        candidate = candidate / "hgnn_v1_dataset.npz"
    if not candidate.exists():
        raise FileNotFoundError(f"HGNN v1 dataset not found: {candidate}")
    return candidate


def _infer_index_path(dataset_path: Path, dataset_index_path: str | Path | None) -> Path | None:
    if dataset_index_path is not None:
        candidate = Path(dataset_index_path)
        return candidate if candidate.exists() else None
    candidate = dataset_path.with_name("dataset_index.json")
    return candidate if candidate.exists() else None


def _load_dataset_index(index_path: Path | None) -> dict[str, Any] | None:
    if index_path is None:
        return None
    with index_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"Dataset index must be a JSON object: {index_path}")
    return payload


def _ensure_numeric_2d_feature(array: np.ndarray, n_samples: int, field_name: str) -> np.ndarray:
    candidate = np.asarray(array)
    if candidate.dtype.kind not in {"b", "i", "u", "f"}:
        raise TypeError(f"Feature field '{field_name}' must be numeric, got dtype={candidate.dtype}.")
    if candidate.ndim >= 1 and candidate.shape[0] == n_samples:
        return np.asarray(candidate, dtype=float).reshape(n_samples, -1)
    flattened = np.asarray(candidate, dtype=float).reshape(1, -1)
    return np.broadcast_to(flattened, (n_samples, flattened.shape[1])).copy()


def _build_sample_metadata(
    raw_arrays: dict[str, np.ndarray],
    dataset_index: dict[str, Any] | None,
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    sample_ids = _decode_string_array(raw_arrays["sample_ids"])
    default_notes = _decode_string_array(raw_arrays.get("sample_notes", np.asarray([""] * len(sample_ids), dtype=str)))
    sample_names = list(sample_ids)
    sample_notes = list(default_notes)

    if dataset_index is None:
        return tuple(sample_ids), tuple(sample_names), tuple(sample_notes)

    record_map: dict[str, dict[str, Any]] = {}
    sample_records = dataset_index.get("sample_records", [])
    if isinstance(sample_records, list):
        for item in sample_records:
            if not isinstance(item, dict):
                continue
            sample_id = item.get("sample_id")
            if sample_id is None:
                continue
            record_map[str(sample_id)] = item

    for index, sample_id in enumerate(sample_ids):
        record = record_map.get(sample_id)
        if record is None:
            continue
        sample_names[index] = str(
            record.get("sample_name")
            or record.get("name")
            or record.get("sample_spec_name")
            or record.get("sample_id")
            or sample_id
        )
        sample_notes[index] = str(record.get("note") or sample_notes[index])

    return tuple(sample_ids), tuple(sample_names), tuple(sample_notes)


def _select_target_matrix(
    raw_arrays: dict[str, np.ndarray],
    target_names: list[str] | tuple[str, ...] | None,
    derived_target_context: dict[str, float] | None = None,
) -> tuple[tuple[str, ...], np.ndarray]:
    available_target_names = _decode_string_array(raw_arrays["core_parameter_names"])
    requested = tuple(target_names) if target_names is not None else tuple(available_target_names)
    if not requested:
        raise ValueError("At least one benchmark target parameter must be selected.")

    target_lookup = {name: index for index, name in enumerate(available_target_names)}
    missing = [name for name in requested if name not in target_lookup and name not in _DERIVED_TARGETS]
    if missing:
        raise KeyError(
            "Requested benchmark targets are missing from dataset core parameters: " + ", ".join(missing)
        )

    core_parameters = np.asarray(raw_arrays["core_parameters"], dtype=float)
    context = derived_target_context or {}
    target_columns: list[np.ndarray] = []
    beta = None
    phi_star = None
    log_mbh = None
    for name in requested:
        if name in target_lookup:
            target_columns.append(core_parameters[:, target_lookup[name]])
            continue
        if name == _MASS_SIDE_LOGM_TARGET:
            if log_mbh is None:
                log_mbh = np.log10(
                    np.clip(core_parameters[:, target_lookup["M_BH_max"]] / _MASS_SIDE_LOGM_PIVOT_MSUN, 1.0e-30, None)
                )
            target_columns.append(log_mbh)
            continue
        if name == _PHI_EFFECTIVE_TARGET:
            if beta is None:
                beta = core_parameters[:, target_lookup["beta"]]
            if phi_star is None:
                phi_star = core_parameters[:, target_lookup["phi_star"]]
            beta_z = (beta - float(context.get("beta_mean", np.mean(beta)))) / max(
                float(context.get("beta_std", np.std(beta))), 1.0e-12
            )
            phi_z = (phi_star - float(context.get("phi_mean", np.mean(phi_star)))) / max(
                float(context.get("phi_std", np.std(phi_star))), 1.0e-12
            )
            target_columns.append(_PHI_EFFECTIVE_PHI_WEIGHT * phi_z + _PHI_EFFECTIVE_BETA_WEIGHT * beta_z)
            continue
        if name == _MASS_SIDE_EFFECTIVE_TARGET:
            if phi_star is None:
                phi_star = core_parameters[:, target_lookup["phi_star"]]
            if log_mbh is None:
                log_mbh = np.log10(
                    np.clip(core_parameters[:, target_lookup["M_BH_max"]] / _MASS_SIDE_LOGM_PIVOT_MSUN, 1.0e-30, None)
                )
            phi_z = (phi_star - float(context.get("phi_mean", np.mean(phi_star)))) / max(
                float(context.get("phi_std", np.std(phi_star))), 1.0e-12
            )
            logm_z = (log_mbh - float(context.get("logm_mean", np.mean(log_mbh)))) / max(
                float(context.get("logm_std", np.std(log_mbh))), 1.0e-12
            )
            target_columns.append(_MASS_SIDE_PHI_WEIGHT * phi_z + _MASS_SIDE_LOGM_WEIGHT * logm_z)
            continue

    target_matrix = np.stack(target_columns, axis=1)
    return requested, target_matrix


def load_hgnn_v1_benchmark_dataset(
    dataset_path_or_dir: str | Path,
    *,
    feature_field: str = DEFAULT_PRIMARY_FEATURE_FIELD,
    target_names: list[str] | tuple[str, ...] | None = None,
    auxiliary_fields: list[str] | tuple[str, ...] | None = None,
    dataset_index_path: str | Path | None = None,
    derived_target_context: dict[str, float] | None = None,
) -> BenchmarkDataset:
    dataset_path = _resolve_dataset_path(dataset_path_or_dir)
    raw_arrays = _load_npz_arrays(dataset_path)
    if "sample_ids" not in raw_arrays:
        raise KeyError(f"Dataset is missing required field 'sample_ids': {dataset_path}")
    if "core_parameter_names" not in raw_arrays or "core_parameters" not in raw_arrays:
        raise KeyError(f"Dataset is missing core parameter supervision fields: {dataset_path}")
    if feature_field not in raw_arrays:
        raise KeyError(f"Feature field '{feature_field}' not found in dataset: {dataset_path}")

    resolved_index_path = _infer_index_path(dataset_path, dataset_index_path)
    dataset_index = _load_dataset_index(resolved_index_path)
    sample_ids, sample_names, sample_notes = _build_sample_metadata(raw_arrays, dataset_index)
    n_samples = len(sample_ids)

    resolved_target_names, target_matrix = _select_target_matrix(
        raw_arrays, target_names, derived_target_context=derived_target_context
    )
    primary_features = _ensure_numeric_2d_feature(raw_arrays[feature_field], n_samples, feature_field)

    auxiliary_feature_blocks: dict[str, np.ndarray] = {}
    for field_name in tuple(auxiliary_fields or ()):
        if field_name not in raw_arrays:
            raise KeyError(f"Auxiliary feature field '{field_name}' not found in dataset: {dataset_path}")
        auxiliary_feature_blocks[field_name] = _ensure_numeric_2d_feature(raw_arrays[field_name], n_samples, field_name)

    feature_blocks = [primary_features] + [auxiliary_feature_blocks[name] for name in auxiliary_feature_blocks]
    feature_matrix = np.concatenate(feature_blocks, axis=1) if len(feature_blocks) > 1 else primary_features.copy()

    return BenchmarkDataset(
        dataset_path=dataset_path,
        dataset_index_path=resolved_index_path,
        feature_field=feature_field,
        auxiliary_fields=tuple(auxiliary_feature_blocks.keys()),
        target_names=resolved_target_names,
        sample_ids=sample_ids,
        sample_names=sample_names,
        sample_notes=sample_notes,
        target_matrix=target_matrix,
        primary_features=primary_features,
        auxiliary_feature_blocks=auxiliary_feature_blocks,
        feature_matrix=feature_matrix,
        raw_arrays=raw_arrays,
        dataset_index=dataset_index,
    )


def make_reproducible_split_indices(
    n_samples: int,
    *,
    train_fraction: float,
    val_fraction: float = 0.0,
    seed: int = 0,
    shuffle: bool = True,
) -> dict[str, np.ndarray]:
    if n_samples <= 0:
        raise ValueError("Cannot create benchmark splits for an empty dataset.")
    if not 0.0 < train_fraction < 1.0:
        raise ValueError(f"train_fraction must be in (0, 1), got {train_fraction}.")
    if not 0.0 <= val_fraction < 1.0:
        raise ValueError(f"val_fraction must be in [0, 1), got {val_fraction}.")
    if train_fraction + val_fraction >= 1.0:
        raise ValueError(
            f"train_fraction + val_fraction must be < 1 so a test split remains, got {train_fraction + val_fraction}."
        )

    rng = np.random.default_rng(seed)
    order = np.arange(n_samples, dtype=int)
    if shuffle:
        order = rng.permutation(order)

    n_train = int(np.floor(train_fraction * n_samples))
    n_val = int(np.floor(val_fraction * n_samples))

    if n_train == 0:
        n_train = 1
    if val_fraction > 0.0 and n_val == 0 and n_samples - n_train >= 2:
        n_val = 1

    max_prefix = max(1, n_samples - 1)
    while n_train + n_val > max_prefix:
        if n_val > 0:
            n_val -= 1
        elif n_train > 1:
            n_train -= 1
        else:
            break

    train_indices = np.sort(order[:n_train])
    val_indices = np.sort(order[n_train : n_train + n_val])
    test_indices = np.sort(order[n_train + n_val :])

    splits = {
        "train": train_indices,
        "test": test_indices,
    }
    if val_fraction > 0.0:
        splits["val"] = val_indices
    return splits


def build_benchmark_splits(
    dataset: BenchmarkDataset,
    *,
    train_fraction: float,
    val_fraction: float = 0.0,
    seed: int = 0,
    shuffle: bool = True,
) -> dict[str, BenchmarkSplit]:
    indices_by_split = make_reproducible_split_indices(
        dataset.n_samples,
        train_fraction=train_fraction,
        val_fraction=val_fraction,
        seed=seed,
        shuffle=shuffle,
    )
    return {name: dataset.subset(indices, name=name) for name, indices in indices_by_split.items()}


def available_benchmark_fields(dataset_path_or_dir: str | Path) -> tuple[str, ...]:
    dataset_path = _resolve_dataset_path(dataset_path_or_dir)
    raw_arrays = _load_npz_arrays(dataset_path)
    return tuple(sorted(raw_arrays.keys()))
