from __future__ import annotations

from dataclasses import dataclass
import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from .benchmark_dataset import (
    DEFAULT_PRIMARY_FEATURE_FIELD,
    DEFAULT_TARGET_NAMES,
    BenchmarkSplit,
    build_benchmark_splits,
    load_hgnn_v1_benchmark_dataset,
)
from .hgnn_data_adapter import adapt_residual_v1_formal_dataset
from .io import write_output


@dataclass(frozen=True)
class BenchmarkConfig:
    dataset_path: str
    output_dir: str
    seed: int = 0
    dataset_adapter_kind: str | None = None
    feature_field: str = DEFAULT_PRIMARY_FEATURE_FIELD
    auxiliary_fields: tuple[str, ...] = ()
    target_names: tuple[str, ...] = DEFAULT_TARGET_NAMES
    train_fraction: float = 0.7
    val_fraction: float = 0.0
    shuffle: bool = True
    output_filename: str = "benchmark_results.json"
    summary_filename: str = "benchmark_summary.md"


def _load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle) or {}
    if not isinstance(payload, dict):
        raise ValueError("Benchmark config YAML top level must be a mapping.")
    return payload


def _coerce_sequence(value: Any, label: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        return (value,)
    if not isinstance(value, list):
        raise ValueError(f"'{label}' must be a string or list of strings.")
    result: list[str] = []
    for index, item in enumerate(value):
        if not isinstance(item, str):
            raise ValueError(f"'{label}[{index}]' must be a string.")
        normalized = item.strip()
        if not normalized:
            raise ValueError(f"'{label}[{index}]' cannot be empty.")
        result.append(normalized)
    return tuple(result)


def load_benchmark_config(path: str | Path) -> BenchmarkConfig:
    raw = _load_yaml(path)
    adapter = raw.get("dataset_adapter") or {}
    split = raw.get("split") or {}
    output = raw.get("output") or {}
    features = raw.get("features") or {}
    targets = raw.get("targets") or {}

    if not isinstance(adapter, dict):
        raise ValueError("'dataset_adapter' section must be a mapping.")
    if not isinstance(split, dict):
        raise ValueError("'split' section must be a mapping.")
    if not isinstance(output, dict):
        raise ValueError("'output' section must be a mapping.")
    if not isinstance(features, dict):
        raise ValueError("'features' section must be a mapping.")
    if not isinstance(targets, dict):
        raise ValueError("'targets' section must be a mapping.")

    dataset_path = raw.get("dataset_path")
    output_dir = output.get("directory")
    if not isinstance(dataset_path, str) or not dataset_path.strip():
        raise ValueError("'dataset_path' must be a non-empty string.")
    if not isinstance(output_dir, str) or not output_dir.strip():
        raise ValueError("'output.directory' must be a non-empty string.")

    seed = int(raw.get("seed", 0))
    dataset_adapter_kind = adapter.get("kind")
    if dataset_adapter_kind is not None:
        if not isinstance(dataset_adapter_kind, str) or not dataset_adapter_kind.strip():
            raise ValueError("'dataset_adapter.kind' must be a non-empty string when provided.")
        dataset_adapter_kind = dataset_adapter_kind.strip()
    train_fraction = float(split.get("train_fraction", 0.7))
    val_fraction = float(split.get("val_fraction", 0.0))
    shuffle = bool(split.get("shuffle", True))

    feature_field = str(features.get("primary_field", DEFAULT_PRIMARY_FEATURE_FIELD)).strip()
    if not feature_field:
        raise ValueError("'features.primary_field' must be non-empty.")

    auxiliary_fields = _coerce_sequence(features.get("auxiliary_fields", []), "features.auxiliary_fields")
    selected_targets = _coerce_sequence(targets.get("names", list(DEFAULT_TARGET_NAMES)), "targets.names")
    if not selected_targets:
        raise ValueError("At least one benchmark target must be selected in 'targets.names'.")

    output_filename = str(output.get("filename", "benchmark_results.json")).strip() or "benchmark_results.json"
    summary_filename = str(output.get("summary_filename", "benchmark_summary.md")).strip() or "benchmark_summary.md"

    return BenchmarkConfig(
        dataset_path=dataset_path.strip(),
        output_dir=output_dir.strip(),
        seed=seed,
        dataset_adapter_kind=dataset_adapter_kind,
        feature_field=feature_field,
        auxiliary_fields=auxiliary_fields,
        target_names=selected_targets,
        train_fraction=train_fraction,
        val_fraction=val_fraction,
        shuffle=shuffle,
        output_filename=output_filename,
        summary_filename=summary_filename,
    )


@dataclass(frozen=True)
class Standardization:
    mean: np.ndarray
    scale: np.ndarray

    def transform(self, values: np.ndarray) -> np.ndarray:
        return (values - self.mean) / self.scale

    def inverse_transform(self, values: np.ndarray) -> np.ndarray:
        return values * self.scale + self.mean


@dataclass(frozen=True)
class LinearLeastSquaresModel:
    x_stats: Standardization
    y_stats: Standardization
    weights: np.ndarray

    def predict(self, features: np.ndarray) -> np.ndarray:
        x_standardized = self.x_stats.transform(np.asarray(features, dtype=float))
        design = np.concatenate(
            [x_standardized, np.ones((x_standardized.shape[0], 1), dtype=float)],
            axis=1,
        )
        y_standardized = design @ self.weights
        return self.y_stats.inverse_transform(y_standardized)


def _fit_standardization(values: np.ndarray) -> Standardization:
    array = np.asarray(values, dtype=float)
    mean = np.mean(array, axis=0)
    scale = np.std(array, axis=0)
    scale = np.where(scale > 0.0, scale, 1.0)
    return Standardization(mean=mean, scale=scale)


def fit_linear_least_squares(train_split: BenchmarkSplit) -> LinearLeastSquaresModel:
    x_stats = _fit_standardization(train_split.features)
    y_stats = _fit_standardization(train_split.targets)

    x_standardized = x_stats.transform(train_split.features)
    y_standardized = y_stats.transform(train_split.targets)
    design = np.concatenate(
        [x_standardized, np.ones((x_standardized.shape[0], 1), dtype=float)],
        axis=1,
    )
    weights, _, _, _ = np.linalg.lstsq(design, y_standardized, rcond=None)
    return LinearLeastSquaresModel(x_stats=x_stats, y_stats=y_stats, weights=weights)


def _pearson_correlation(x: np.ndarray, y: np.ndarray) -> float:
    x_array = np.asarray(x, dtype=float)
    y_array = np.asarray(y, dtype=float)
    if x_array.size < 2 or y_array.size < 2:
        return float("nan")
    x_centered = x_array - np.mean(x_array)
    y_centered = y_array - np.mean(y_array)
    denominator = float(np.linalg.norm(x_centered) * np.linalg.norm(y_centered))
    if denominator <= 0.0:
        return float("nan")
    return float(np.dot(x_centered, y_centered) / denominator)


def _binary_median_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    true_values = np.asarray(y_true, dtype=float)
    pred_values = np.asarray(y_pred, dtype=float)
    if true_values.size == 0:
        return float("nan")
    threshold = float(np.median(true_values))
    true_labels = true_values >= threshold
    pred_labels = pred_values >= threshold
    return float(np.mean(pred_labels == true_labels))


def evaluate_split(
    split: BenchmarkSplit,
    predictions: np.ndarray,
    *,
    target_names: tuple[str, ...],
) -> dict[str, Any]:
    residual = np.asarray(predictions, dtype=float) - split.targets
    mae_vector = np.mean(np.abs(residual), axis=0)
    rmse_vector = np.sqrt(np.mean(residual**2, axis=0))

    per_target: dict[str, Any] = {}
    for index, target_name in enumerate(target_names):
        truth = split.targets[:, index]
        pred = predictions[:, index]
        per_target[target_name] = {
            "mae": float(mae_vector[index]),
            "rmse": float(rmse_vector[index]),
            "pearson_r": _pearson_correlation(truth, pred),
            "median_split_accuracy": _binary_median_accuracy(truth, pred),
            "truth_mean": float(np.mean(truth)),
            "prediction_mean": float(np.mean(pred)),
        }

    aggregate = {
        "mean_mae": float(np.mean(mae_vector)),
        "mean_rmse": float(np.mean(rmse_vector)),
        "mean_abs_pearson_r": float(
            np.nanmean([abs(metrics["pearson_r"]) for metrics in per_target.values()])
        ),
        "mean_median_split_accuracy": float(
            np.nanmean([metrics["median_split_accuracy"] for metrics in per_target.values()])
        ),
    }

    return {
        "split_name": split.name,
        "n_samples": split.n_samples,
        "sample_ids": list(split.sample_ids),
        "sample_names": list(split.sample_names),
        "aggregate": aggregate,
        "per_target": per_target,
    }


def run_benchmark(config: BenchmarkConfig) -> dict[str, Any]:
    dataset_path = config.dataset_path
    dataset_index_path: Path | None = None
    prepared_dataset = Path(config.dataset_path)
    is_prepared_dataset = (
        prepared_dataset.is_file() and prepared_dataset.name == "adapted_benchmark_dataset.npz"
    )
    if config.dataset_adapter_kind == "residual_v1_formal" and not is_prepared_dataset:
        adapted_paths = adapt_residual_v1_formal_dataset(
            config.dataset_path,
            Path(config.output_dir) / "adapted_dataset",
        )
        dataset_path = str(adapted_paths["dataset_path"])
        dataset_index_path = adapted_paths["dataset_index_path"]
    elif is_prepared_dataset:
        candidate_index_path = prepared_dataset.with_name("adapted_benchmark_dataset_index.json")
        if candidate_index_path.exists():
            dataset_index_path = candidate_index_path

    dataset = load_hgnn_v1_benchmark_dataset(
        dataset_path,
        feature_field=config.feature_field,
        target_names=config.target_names,
        auxiliary_fields=config.auxiliary_fields,
        dataset_index_path=dataset_index_path,
    )
    splits = build_benchmark_splits(
        dataset,
        train_fraction=config.train_fraction,
        val_fraction=config.val_fraction,
        seed=config.seed,
        shuffle=config.shuffle,
    )

    model = fit_linear_least_squares(splits["train"])

    split_results: dict[str, Any] = {}
    for split_name, split in splits.items():
        predictions = model.predict(split.features)
        split_results[split_name] = evaluate_split(split, predictions, target_names=dataset.target_names)

    result = {
        "benchmark_name": "cross_power_linear_least_squares",
        "dataset": {
            "dataset_path": dataset.dataset_path,
            "dataset_index_path": dataset.dataset_index_path,
            "dataset_adapter_kind": config.dataset_adapter_kind,
            "n_samples": dataset.n_samples,
            "n_features": dataset.n_features,
            "feature_field": dataset.feature_field,
            "auxiliary_fields": list(dataset.auxiliary_fields),
            "target_names": list(dataset.target_names),
            "effective_target_definitions": {
                "m_eff": {
                    "formula": "0.250 * z(phi_star) + 0.968 * z(log10(M_BH_max / 1e10 M_sun))",
                    "description": "Dominant recoverable high-mass-end loading direction",
                }
            }
            if "m_eff" in dataset.target_names
            else {},
        },
        "split": {
            "seed": config.seed,
            "train_fraction": config.train_fraction,
            "val_fraction": config.val_fraction,
            "shuffle": config.shuffle,
            "n_train": splits["train"].n_samples,
            "n_test": splits["test"].n_samples,
            "n_val": splits["val"].n_samples if "val" in splits else 0,
        },
        "model": {
            "type": "linear_least_squares",
            "x_mean": model.x_stats.mean,
            "x_scale": model.x_stats.scale,
            "y_mean": model.y_stats.mean,
            "y_scale": model.y_stats.scale,
            "weights": model.weights,
        },
        "results": split_results,
    }
    return result


def _build_summary_markdown(result: dict[str, Any]) -> str:
    dataset = result["dataset"]
    split = result["split"]
    lines = [
        "# Cross-power benchmark summary",
        "",
        f"- dataset: `{Path(dataset['dataset_path']).as_posix()}`",
        f"- feature_field: `{dataset['feature_field']}`",
        f"- auxiliary_fields: {', '.join(dataset['auxiliary_fields']) if dataset['auxiliary_fields'] else '(none)'}",
        f"- targets: {', '.join(dataset['target_names'])}",
        f"- n_samples: {dataset['n_samples']}",
        f"- splits: train={split['n_train']}, val={split['n_val']}, test={split['n_test']}",
        "",
        "## Split metrics",
        "",
    ]

    ordered_split_names = ["train", "val", "test"]
    for split_name in ordered_split_names:
        split_result = result["results"].get(split_name)
        if split_result is None:
            continue
        aggregate = split_result["aggregate"]
        lines.extend(
            [
                f"### {split_name}",
                "",
                f"- mean_mae: {aggregate['mean_mae']:.6e}",
                f"- mean_rmse: {aggregate['mean_rmse']:.6e}",
                f"- mean_abs_pearson_r: {aggregate['mean_abs_pearson_r']:.4f}",
                f"- mean_median_split_accuracy: {aggregate['mean_median_split_accuracy']:.4f}",
                "",
                "| target | mae | rmse | pearson_r | median_split_accuracy |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for target_name, metrics in split_result["per_target"].items():
            pearson_r = metrics["pearson_r"]
            pearson_text = "nan" if np.isnan(pearson_r) else f"{pearson_r:.4f}"
            lines.append(
                "| "
                f"{target_name} | {metrics['mae']:.6e} | {metrics['rmse']:.6e} | {pearson_text} | "
                f"{metrics['median_split_accuracy']:.4f} |"
            )
        lines.append("")

    return "\n".join(lines) + "\n"


def save_benchmark_outputs(result: dict[str, Any], config: BenchmarkConfig) -> dict[str, Path]:
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    json_path = write_output(result, str(output_dir), config.output_filename)
    summary_path = output_dir / config.summary_filename
    summary_path.write_text(_build_summary_markdown(result), encoding="utf-8")
    return {
        "result_json_path": json_path,
        "summary_markdown_path": summary_path,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run a minimal cross-power benchmark on HGNN v1 NPZ data.")
    parser.add_argument(
        "--config",
        default="configs/benchmark_cross_power.yaml",
        help="Path to the benchmark YAML config.",
    )
    args = parser.parse_args(argv)

    config = load_benchmark_config(args.config)
    result = run_benchmark(config)
    output_paths = save_benchmark_outputs(result, config)
    print(json.dumps({key: str(value) for key, value in output_paths.items()}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
