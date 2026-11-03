from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .benchmark import LinearLeastSquaresModel, Standardization, load_benchmark_config
from .benchmark_dataset import build_benchmark_splits, load_hgnn_v1_benchmark_dataset
from .effective_target_directions import (
    load_effective_target_context,
    target_display_name,
    transform_reduced_targets,
)
from .sbi_4d import (
    SBI4DConfig,
    _assemble_embedding_matrix,
    _build_embedding_blocks,
    _invert_target_transform,
    load_sbi_4d_posterior_artifact,
)


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BENCHMARK_CONFIG_PATH = ROOT / "configs" / "benchmark_reduced_astrophysical.yaml"
DEFAULT_EXTERNAL_RESULTS_PATH = ROOT / "outputs" / "sbi_reduced_external_test_wsl_256_mainline" / "external_test_results.json"
DEFAULT_ARTIFACT_PATH = ROOT / "outputs" / "sbi_reduced_astrophysical_mainline" / "sbi_reduced_posterior_artifact.pt"
DEFAULT_EXTERNAL_DATASET_PATH = ROOT / "outputs" / "residual_v1_realism_wsl_test_256" / "residual_v1_pilot_dataset.npz"


@dataclass(frozen=True)
class EffectiveExternalPosterior:
    target_names: tuple[str, ...]
    truth: np.ndarray
    posterior_mean: np.ndarray
    posterior_std: np.ndarray
    coverage_90: np.ndarray
    z_score: np.ndarray
    cdf_at_truth: np.ndarray
    raw_truth: np.ndarray
    raw_posterior_mean: np.ndarray


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _build_benchmark_model(result: dict[str, Any]) -> LinearLeastSquaresModel:
    model = result["model"]
    return LinearLeastSquaresModel(
        x_stats=Standardization(mean=np.asarray(model["x_mean"], dtype=float), scale=np.asarray(model["x_scale"], dtype=float)),
        y_stats=Standardization(mean=np.asarray(model["y_mean"], dtype=float), scale=np.asarray(model["y_scale"], dtype=float)),
        weights=np.asarray(model["weights"], dtype=float),
    )


def load_effective_benchmark_test(
    config_path: Path = DEFAULT_BENCHMARK_CONFIG_PATH,
) -> dict[str, Any]:
    config = load_benchmark_config(config_path)
    benchmark_results_path = Path(config.output_dir) / config.output_filename
    benchmark_results = _load_json(benchmark_results_path)
    dataset_info = benchmark_results["dataset"]
    split_info = benchmark_results["split"]
    dataset = load_hgnn_v1_benchmark_dataset(
        dataset_info["dataset_path"],
        feature_field=config.feature_field,
        target_names=config.target_names,
        auxiliary_fields=config.auxiliary_fields,
        dataset_index_path=dataset_info.get("dataset_index_path"),
    )
    splits = build_benchmark_splits(
        dataset,
        train_fraction=float(split_info["train_fraction"]),
        val_fraction=float(split_info["val_fraction"]),
        seed=int(split_info["seed"]),
        shuffle=bool(split_info["shuffle"]),
    )
    model = _build_benchmark_model(benchmark_results)
    test_split = splits["test"]
    predictions_raw = model.predict(test_split.features)
    context = load_effective_target_context()
    truth = transform_reduced_targets(np.asarray(test_split.targets, dtype=float), context=context)
    prediction = transform_reduced_targets(np.asarray(predictions_raw, dtype=float), context=context)
    target_names = ("beta", "phi_eff", "m_eff")
    per_target_metrics: dict[str, dict[str, float]] = {}
    for index, name in enumerate(target_names):
        truth_col = truth[:, index]
        pred_col = prediction[:, index]
        per_target_metrics[name] = {
            "pearson_r": float(np.corrcoef(truth_col, pred_col)[0, 1]),
            "mae": float(np.mean(np.abs(pred_col - truth_col))),
            "rmse": float(np.sqrt(np.mean((pred_col - truth_col) ** 2))),
        }
    return {
        "target_names": target_names,
        "truth": truth,
        "prediction": prediction,
        "raw_truth": np.asarray(test_split.targets, dtype=float),
        "raw_prediction": np.asarray(predictions_raw, dtype=float),
        "per_target_metrics": per_target_metrics,
        "n_samples": int(test_split.n_samples),
        "source_result_path": str(benchmark_results_path),
    }


def _build_embeddings_from_artifact(
    artifact_path: Path,
    dataset_path: Path,
    *,
    device: str,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    artifact = load_sbi_4d_posterior_artifact(artifact_path, device=device)
    metadata = artifact["training_metadata"]["artifact_metadata"]
    config = SBI4DConfig(
        dataset_path=str(dataset_path),
        encoder_checkpoint=str(metadata["encoder_checkpoint"]),
        output_dir="",
        target_names=tuple(str(item) for item in metadata["target_names"]),
        dataset_adapter_kind=(str(metadata["dataset_adapter_kind"]) if metadata["dataset_adapter_kind"] is not None else None),
        global_feature_fields=tuple(str(item) for item in metadata["global_feature_fields"]),
        angular_conditioning_feature_fields=tuple(
            str(item)
            for item in metadata.get(
                "angular_conditioning_feature_fields",
                ["systematics_observable_features", "cadence_summary"],
            )
        ),
        systematics_feature_field=(str(metadata["systematics_feature_field"]) if metadata["systematics_feature_field"] is not None else None),
        auxiliary_bridge_feature_field=(
            str(metadata.get("auxiliary_bridge_feature_field"))
            if metadata.get("auxiliary_bridge_feature_field") is not None
            else None
        ),
        bridge_summary_strategy=str(metadata["bridge_summary_strategy"]),
        embedding_strategy=str(metadata["embedding_strategy"]),
        seed=int(artifact["training_metadata"].get("seed", 2026)),
        device=device,
    )
    (
        base_embeddings,
        targets,
        component_groups,
        conditional_summary,
        systematics_summary,
        bridge_summary,
        auxiliary_bridge_summary,
        _,
    ) = _build_embedding_blocks(config)
    preprocessing = artifact["preprocessing"]
    embeddings = _assemble_embedding_matrix(
        base_embeddings,
        component_groups=component_groups,
        embedding_standardizer=preprocessing["embedding_standardizer"],
        bridge_summary_strategy=config.bridge_summary_strategy,
        conditional_summary=conditional_summary,
        conditional_standardizer=preprocessing.get("conditional_standardizer"),
        systematics_summary=systematics_summary,
        systematics_standardizer=preprocessing.get("systematics_standardizer"),
        bridge_summary=bridge_summary,
        bridge_standardizer=preprocessing.get("bridge_standardizer"),
        auxiliary_bridge_summary=auxiliary_bridge_summary,
        auxiliary_bridge_standardizer=preprocessing.get("auxiliary_bridge_standardizer"),
    )
    return artifact, embeddings, np.asarray(targets, dtype=float)


def evaluate_effective_external_posterior(
    *,
    artifact_path: Path = DEFAULT_ARTIFACT_PATH,
    dataset_path: Path = DEFAULT_EXTERNAL_DATASET_PATH,
    device: str = "cpu",
    num_posterior_samples: int = 256,
) -> EffectiveExternalPosterior:
    artifact, embeddings, raw_targets = _build_embeddings_from_artifact(artifact_path, dataset_path, device=device)
    posterior = artifact["posterior"]
    target_transform = artifact["target_transform"]
    context = load_effective_target_context()

    effective_truth = transform_reduced_targets(raw_targets, context=context)
    effective_mean = np.zeros_like(effective_truth)
    effective_std = np.zeros_like(effective_truth)
    effective_cov90 = np.zeros(effective_truth.shape[1], dtype=float)
    effective_z = np.zeros_like(effective_truth)
    effective_cdf = np.zeros_like(effective_truth)
    raw_mean = np.zeros_like(raw_targets)
    lower = np.zeros_like(effective_truth)
    upper = np.zeros_like(effective_truth)
    torch_device = torch.device(device)

    for index in range(embeddings.shape[0]):
        x_o = torch.as_tensor(embeddings[index], dtype=torch.float32, device=torch_device)
        posterior_samples = posterior.sample((num_posterior_samples,), x=x_o)
        raw_samples = _invert_target_transform(posterior_samples.detach().cpu().numpy(), target_transform)
        effective_samples = transform_reduced_targets(raw_samples, context=context)
        raw_mean[index] = np.mean(raw_samples, axis=0)
        effective_mean[index] = np.mean(effective_samples, axis=0)
        effective_std[index] = np.std(effective_samples, axis=0)
        cdf = np.mean(effective_samples <= effective_truth[index][None, :], axis=0)
        effective_cdf[index] = cdf
        std_safe = np.where(effective_std[index] > 0.0, effective_std[index], np.nan)
        effective_z[index] = (effective_truth[index] - effective_mean[index]) / std_safe
        lower[index] = np.quantile(effective_samples, 0.05, axis=0)
        upper[index] = np.quantile(effective_samples, 0.95, axis=0)

    effective_cov90 = np.mean((effective_truth >= lower) & (effective_truth <= upper), axis=0)
    return EffectiveExternalPosterior(
        target_names=("beta", "phi_eff", "m_eff"),
        truth=effective_truth,
        posterior_mean=effective_mean,
        posterior_std=effective_std,
        coverage_90=effective_cov90,
        z_score=effective_z,
        cdf_at_truth=effective_cdf,
        raw_truth=raw_targets,
        raw_posterior_mean=raw_mean,
    )


def sample_effective_posterior_for_indices(
    indices: list[int],
    *,
    artifact_path: Path = DEFAULT_ARTIFACT_PATH,
    dataset_path: Path = DEFAULT_EXTERNAL_DATASET_PATH,
    device: str = "cpu",
    num_posterior_samples: int = 4096,
) -> list[dict[str, Any]]:
    artifact, embeddings, raw_targets = _build_embeddings_from_artifact(artifact_path, dataset_path, device=device)
    posterior = artifact["posterior"]
    target_transform = artifact["target_transform"]
    context = load_effective_target_context()
    outputs: list[dict[str, Any]] = []
    torch_device = torch.device(device)
    for index in indices:
        x_o = torch.as_tensor(embeddings[index], dtype=torch.float32, device=torch_device)
        posterior_samples = posterior.sample((num_posterior_samples,), x=x_o)
        raw_samples = _invert_target_transform(posterior_samples.detach().cpu().numpy(), target_transform)
        effective_samples = transform_reduced_targets(raw_samples, context=context)
        raw_truth = np.asarray(raw_targets[index], dtype=float)
        effective_truth = transform_reduced_targets(raw_truth[None, :], context=context)[0]
        posterior_mean = np.mean(effective_samples, axis=0)
        posterior_std = np.std(effective_samples, axis=0)
        std_safe = np.where(posterior_std > 0.0, posterior_std, np.nan)
        outputs.append(
            {
                "sample_index": int(index),
                "samples": effective_samples,
                "truth": effective_truth,
                "raw_truth": raw_truth,
                "posterior_mean": posterior_mean,
                "posterior_std": posterior_std,
                "z_score": (effective_truth - posterior_mean) / std_safe,
                "cdf_at_truth": np.mean(effective_samples <= effective_truth[None, :], axis=0),
            }
        )
    return outputs


def as_serializable(payload: Any) -> Any:
    if isinstance(payload, np.ndarray):
        return payload.tolist()
    if isinstance(payload, np.generic):
        return payload.item()
    if isinstance(payload, dict):
        return {str(key): as_serializable(value) for key, value in payload.items()}
    if isinstance(payload, (list, tuple)):
        return [as_serializable(item) for item in payload]
    return payload
