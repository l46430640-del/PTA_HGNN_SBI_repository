from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .hgnn_train import HGNNTrainConfig, _prepare_dataset
from .io import write_output
from .sbi_4d import (
    SBI4DConfig,
    _assemble_embedding_matrix,
    _bridge_summary_labels,
    _build_embedding_blocks,
)
from .sbi_4d_routed import _abs_z_from_evaluation, _binary_auc, classify_failure_typology


GROUP_ORDER: tuple[str, ...] = (
    "good_sample",
    "head_mass_failure",
    "b_BH_failure",
    "mixed_failure",
    "beta_only_failure",
    "other_or_intermediate",
)

FOCUS_GROUPS: tuple[str, ...] = (
    "head_mass_failure",
    "b_BH_failure",
    "mixed_failure",
    "beta_only_failure",
)

ANGULAR_PHYSICS_LABELS: tuple[str, ...] = (
    "log10_monopole_mean",
    "dipole_ratio_mean",
    "quadrupole_ratio_mean",
    "bin_contrast_mean",
    "residual_fraction_mean",
    "dipole_ratio_delta",
    "quadrupole_ratio_delta",
    "anisotropy_mean",
    "anisotropy_delta",
)

SYSTEMATICS_LABELS: tuple[str, ...] = (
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

TOA_COUNT_LABELS: tuple[str, ...] = (
    "mean_toa_count",
    "min_toa_count",
    "std_toa_count",
    "range_toa_count",
    "mean_valid_fraction",
)


@dataclass(frozen=True)
class ObservableChainAuditConfig:
    raw_dataset_path: str
    adapted_dataset_path: str
    posterior_artifact_path: str
    external_results_path: str
    oof_failure_asset_path: str | None
    output_dir: str
    output_filename: str = "observable_chain_audit_results.json"
    summary_filename: str = "observable_chain_audit_summary.md"
    sample_report_filename: str = "hard_sample_path_report.json"
    top_k_features: int = 5


def default_observable_chain_audit_config() -> ObservableChainAuditConfig:
    root = Path(__file__).resolve().parents[2]
    return ObservableChainAuditConfig(
        raw_dataset_path=str(root / "outputs" / "residual_v1_realism_wsl_test_256" / "residual_v1_pilot_dataset.npz"),
        adapted_dataset_path=str(
            root
            / "outputs"
            / "failure_typology_embedding_mainline"
            / "adapted_dataset"
            / "adapted_benchmark_dataset.npz"
        ),
        posterior_artifact_path=str(
            root / "outputs" / "sbi_4d_joint_realism_wsl_16384_bal_cdf0p25_z0p01" / "sbi_4d_posterior_artifact.pt"
        ),
        external_results_path=str(
            root / "outputs" / "sbi_4d_external_test_wsl_256_bal_cdf0p25_z0p01" / "external_test_results.json"
        ),
        oof_failure_asset_path=str(
            root / "outputs" / "sbi_4d_routed_specialist_wsl_16384_bal_v1" / "oof_failure_asset.npz"
        ),
        output_dir=str(root / "outputs" / "observable_chain_audit_mainline"),
    )


def _load_npz_arrays(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(Path(path), allow_pickle=True) as handle:
        return {key: np.asarray(handle[key]) for key in handle.files}


def _safe_scale(values: np.ndarray) -> np.ndarray:
    return np.where(np.asarray(values, dtype=float) > 1.0e-12, np.asarray(values, dtype=float), 1.0)


def _flatten_feature_block(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.ndim == 1:
        return array.reshape(-1, 1)
    return array.reshape(array.shape[0], -1)


def _cadence_labels(n_features: int) -> list[str]:
    half = max(1, n_features // 2)
    labels = [f"mean_cadence_days_{index}" for index in range(half)]
    labels.extend(f"span_days_{index}" for index in range(n_features - half))
    return labels


def _conditional_labels(n_features: int) -> list[str]:
    return [f"conditional_{index}" for index in range(n_features)]


def _embedding_labels(prefix: str, n_features: int) -> list[str]:
    return [f"{prefix}_{index}" for index in range(n_features)]


def _toa_count_summary(raw_arrays: dict[str, np.ndarray]) -> np.ndarray:
    if "toa_counts" in raw_arrays:
        counts = np.asarray(raw_arrays["toa_counts"], dtype=float)
    else:
        counts = np.sum(np.asarray(raw_arrays["toa_valid_mask"], dtype=bool), axis=-1, dtype=float)
    valid_mask = np.asarray(raw_arrays["toa_valid_mask"], dtype=bool)
    valid_fraction = np.mean(valid_mask, axis=-1)
    return np.stack(
        [
            np.mean(counts, axis=1),
            np.min(counts, axis=1),
            np.std(counts, axis=1),
            np.max(counts, axis=1) - np.min(counts, axis=1),
            np.mean(valid_fraction, axis=1),
        ],
        axis=1,
    )


def _centroid_auc(values: np.ndarray, good_mask: np.ndarray, group_mask: np.ndarray) -> float:
    x = _flatten_feature_block(values)
    good = np.asarray(good_mask, dtype=bool)
    group = np.asarray(group_mask, dtype=bool)
    subset = good | group
    if int(np.sum(good)) == 0 or int(np.sum(group)) == 0:
        return float("nan")
    x_subset = x[subset]
    y_subset = group[subset]
    mean_good = np.mean(x[good], axis=0)
    mean_group = np.mean(x[group], axis=0)
    direction = mean_group - mean_good
    norm = float(np.linalg.norm(direction))
    if norm <= 1.0e-12:
        return 0.5
    centered = x_subset - 0.5 * (mean_group + mean_good)
    scores = centered @ (direction / norm)
    auc = _binary_auc(y_subset, scores)
    if math.isnan(auc):
        return float("nan")
    return float(max(auc, 1.0 - auc))


def _block_group_diagnostics(values: np.ndarray, good_mask: np.ndarray, group_mask: np.ndarray) -> dict[str, float]:
    x = _flatten_feature_block(values)
    good = np.asarray(good_mask, dtype=bool)
    group = np.asarray(group_mask, dtype=bool)
    if int(np.sum(good)) == 0 or int(np.sum(group)) == 0:
        return {
            "count": 0,
            "centroid_auc": float("nan"),
            "shift_norm": float("nan"),
            "dispersion_ratio": float("nan"),
            "compressed_feature_fraction": float("nan"),
            "goodref_saturation_rate": float("nan"),
        }
    mean_good = np.mean(x[good], axis=0)
    scale_good = _safe_scale(np.std(x[good], axis=0))
    std_group = np.std(x[group], axis=0)
    normalized_shift = (np.mean(x[group], axis=0) - mean_good) / scale_good
    goodref_z = (x[group] - mean_good) / scale_good
    return {
        "count": int(np.sum(group)),
        "centroid_auc": _centroid_auc(x, good, group),
        "shift_norm": float(np.sqrt(np.mean(np.square(normalized_shift)))),
        "dispersion_ratio": float(np.mean(std_group / scale_good)),
        "compressed_feature_fraction": float(np.mean(std_group < 0.5 * scale_good)),
        "goodref_saturation_rate": float(np.mean(np.abs(goodref_z) >= 4.0)),
    }


def _top_feature_deviations(
    values: np.ndarray,
    feature_labels: list[str],
    good_mask: np.ndarray,
    sample_index: int,
    *,
    top_k: int,
) -> list[dict[str, float | str]]:
    x = _flatten_feature_block(values)
    mean_good = np.mean(x[np.asarray(good_mask, dtype=bool)], axis=0)
    scale_good = _safe_scale(np.std(x[np.asarray(good_mask, dtype=bool)], axis=0))
    z = (x[int(sample_index)] - mean_good) / scale_good
    ranking = np.argsort(np.abs(z))[::-1][:top_k]
    return [
        {
            "feature": feature_labels[int(index)] if int(index) < len(feature_labels) else f"feature_{int(index)}",
            "goodref_z": float(z[int(index)]),
            "value": float(x[int(sample_index), int(index)]),
            "good_mean": float(mean_good[int(index)]),
        }
        for index in ranking
    ]


def _sample_block_score(values: np.ndarray, good_mask: np.ndarray, sample_index: int) -> dict[str, float]:
    x = _flatten_feature_block(values)
    mean_good = np.mean(x[np.asarray(good_mask, dtype=bool)], axis=0)
    scale_good = _safe_scale(np.std(x[np.asarray(good_mask, dtype=bool)], axis=0))
    z = (x[int(sample_index)] - mean_good) / scale_good
    return {
        "goodref_rms_z": float(np.sqrt(np.mean(np.square(z)))),
        "goodref_max_abs_z": float(np.max(np.abs(z))),
        "goodref_saturation_fraction": float(np.mean(np.abs(z) >= 4.0)),
    }


def _load_external_evaluation(path: str | Path) -> tuple[dict[str, Any], np.ndarray, dict[str, np.ndarray]]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    posterior_examples = payload["posterior_examples"]
    evaluation = {
        "truth": np.asarray(posterior_examples["truth"], dtype=float),
        "posterior_mean": np.asarray(posterior_examples["posterior_mean"], dtype=float),
        "posterior_std": np.asarray(posterior_examples["posterior_std"], dtype=float),
        "posterior_cdf_at_truth": np.asarray(posterior_examples["posterior_cdf_at_truth"], dtype=float),
    }
    abs_z = _abs_z_from_evaluation(evaluation)
    labels = classify_failure_typology(abs_z)
    return payload, abs_z, labels


def _build_baseline_embedding_views(config: ObservableChainAuditConfig) -> dict[str, Any]:
    artifact = torch.load(Path(config.posterior_artifact_path), map_location="cpu")
    metadata = dict(artifact["training_metadata"]["artifact_metadata"])
    sbi_config = SBI4DConfig(
        dataset_path=config.adapted_dataset_path,
        encoder_checkpoint=str(metadata["encoder_checkpoint"]),
        output_dir=config.output_dir,
        target_names=tuple(str(item) for item in metadata["target_names"]),  # type: ignore[arg-type]
        dataset_adapter_kind=str(metadata.get("dataset_adapter_kind", "residual_v1_formal")),
        global_feature_fields=tuple(str(item) for item in metadata.get("global_feature_fields", ())),
        systematics_feature_field=(
            str(metadata.get("systematics_feature_field")).strip()
            if metadata.get("systematics_feature_field") is not None
            else None
        ),
        bridge_summary_strategy=str(metadata.get("bridge_summary_strategy", "cross_block_v1")),
        embedding_strategy=str(metadata.get("embedding_strategy", "physical_split_joint_4d")),
        device="cpu",
    )
    (
        base_embeddings,
        targets,
        component_groups,
        conditional_summary,
        systematics_summary,
        bridge_summary,
        _,
        block_slices,
    ) = _build_embedding_blocks(sbi_config)
    full_embedding = _assemble_embedding_matrix(
        base_embeddings,
        component_groups=dict(component_groups),
        embedding_standardizer=artifact["preprocessing"]["embedding_standardizer"],
        bridge_summary_strategy=sbi_config.bridge_summary_strategy,
        conditional_summary=conditional_summary,
        conditional_standardizer=artifact["preprocessing"]["conditional_standardizer"],
        systematics_summary=systematics_summary,
        systematics_standardizer=artifact["preprocessing"]["systematics_standardizer"],
        bridge_summary=bridge_summary,
        bridge_standardizer=artifact["preprocessing"]["bridge_standardizer"],
    )
    return {
        "sbi_config": sbi_config,
        "base_embeddings": np.asarray(base_embeddings, dtype=float),
        "targets": np.asarray(targets, dtype=float),
        "component_groups": component_groups,
        "conditional_summary": None if conditional_summary is None else np.asarray(conditional_summary, dtype=float),
        "systematics_summary": None if systematics_summary is None else np.asarray(systematics_summary, dtype=float),
        "bridge_summary": None if bridge_summary is None else np.asarray(bridge_summary, dtype=float),
        "full_embedding": np.asarray(full_embedding, dtype=float),
        "block_slices": block_slices,
    }


def _build_block_catalog(
    raw_arrays: dict[str, np.ndarray],
    adapted_arrays: dict[str, np.ndarray],
    embedding_views: dict[str, Any],
) -> list[dict[str, Any]]:
    base_embeddings = np.asarray(embedding_views["base_embeddings"], dtype=float)
    block_slices = dict(embedding_views["block_slices"])
    conditional_summary = embedding_views["conditional_summary"]
    systematics_summary = embedding_views["systematics_summary"]
    bridge_summary = embedding_views["bridge_summary"]
    full_embedding = np.asarray(embedding_views["full_embedding"], dtype=float)
    cadence = _flatten_feature_block(adapted_arrays["cadence_summary"])
    catalog: list[dict[str, Any]] = [
        {
            "name": "prep_toa_count_summary",
            "layer": "preparation",
            "values": _toa_count_summary(raw_arrays),
            "feature_labels": list(TOA_COUNT_LABELS),
        },
        {
            "name": "angular_mode_features",
            "layer": "raw_angular",
            "values": _flatten_feature_block(adapted_arrays["angular_mode_features"]),
            "feature_labels": _embedding_labels(
                "angular_mode",
                _flatten_feature_block(adapted_arrays["angular_mode_features"]).shape[1],
            ),
        },
        {
            "name": "directional_mode_features",
            "layer": "raw_angular",
            "values": _flatten_feature_block(adapted_arrays["directional_mode_features"]),
            "feature_labels": _embedding_labels(
                "directional_mode",
                _flatten_feature_block(adapted_arrays["directional_mode_features"]).shape[1],
            ),
        },
        {
            "name": "angular_physics_features",
            "layer": "raw_angular",
            "values": _flatten_feature_block(adapted_arrays["angular_physics_features"]),
            "feature_labels": list(ANGULAR_PHYSICS_LABELS),
        },
        {
            "name": "systematics_observable_features",
            "layer": "raw_context",
            "values": _flatten_feature_block(adapted_arrays["systematics_observable_features"]),
            "feature_labels": list(SYSTEMATICS_LABELS),
        },
        {
            "name": "cadence_summary",
            "layer": "raw_context",
            "values": cadence,
            "feature_labels": _cadence_labels(cadence.shape[1]),
        },
        {
            "name": "residual_node_features",
            "layer": "raw_context",
            "values": _flatten_feature_block(adapted_arrays["residual_node_features"]),
            "feature_labels": _embedding_labels(
                "residual_node",
                _flatten_feature_block(adapted_arrays["residual_node_features"]).shape[1],
            ),
        },
        {
            "name": "population_head",
            "layer": "encoder",
            "values": base_embeddings[:, slice(*block_slices["population_head"])],
            "feature_labels": _embedding_labels(
                "population_head",
                int(block_slices["population_head"][1] - block_slices["population_head"][0]),
            ),
        },
        {
            "name": "anisotropy_head",
            "layer": "encoder",
            "values": base_embeddings[:, slice(*block_slices["anisotropy_head"])],
            "feature_labels": _embedding_labels(
                "anisotropy_head",
                int(block_slices["anisotropy_head"][1] - block_slices["anisotropy_head"][0]),
            ),
        },
    ]
    if conditional_summary is not None and conditional_summary.shape[1] > 0:
        catalog.append(
            {
                "name": "conditional_summary",
                "layer": "posterior_input",
                "values": _flatten_feature_block(conditional_summary),
                "feature_labels": _conditional_labels(_flatten_feature_block(conditional_summary).shape[1]),
            }
        )
    if systematics_summary is not None and systematics_summary.shape[1] > 0:
        catalog.append(
            {
                "name": "systematics_summary",
                "layer": "posterior_input",
                "values": _flatten_feature_block(systematics_summary),
                "feature_labels": list(SYSTEMATICS_LABELS),
            }
        )
    if bridge_summary is not None and bridge_summary.shape[1] > 0:
        catalog.append(
            {
                "name": "bridge_summary",
                "layer": "posterior_input",
                "values": _flatten_feature_block(bridge_summary),
                "feature_labels": list(_bridge_summary_labels(embedding_views["sbi_config"].bridge_summary_strategy)),
            }
        )
    catalog.append(
        {
            "name": "posterior_input_full",
            "layer": "posterior_input",
            "values": _flatten_feature_block(full_embedding),
            "feature_labels": _embedding_labels("posterior_input", full_embedding.shape[1]),
        }
    )
    return catalog


def _summarize_layer_bests(block_results: list[dict[str, Any]]) -> dict[str, dict[str, dict[str, float | str]]]:
    summary: dict[str, dict[str, dict[str, float | str]]] = {group: {} for group in FOCUS_GROUPS}
    for group in FOCUS_GROUPS:
        by_layer: dict[str, tuple[float, dict[str, Any]]] = {}
        for block in block_results:
            metrics = block["group_diagnostics"][group]
            auc = float(metrics["centroid_auc"])
            if math.isnan(auc):
                continue
            current = by_layer.get(block["layer"])
            if current is None or auc > current[0]:
                by_layer[block["layer"]] = (auc, block)
        for layer, (_, block) in by_layer.items():
            metrics = block["group_diagnostics"][group]
            summary[group][layer] = {
                "block": block["name"],
                "centroid_auc": float(metrics["centroid_auc"]),
                "shift_norm": float(metrics["shift_norm"]),
                "dispersion_ratio": float(metrics["dispersion_ratio"]),
                "goodref_saturation_rate": float(metrics["goodref_saturation_rate"]),
            }
    return summary


def _derive_bottleneck_calls(layer_bests: dict[str, dict[str, dict[str, float | str]]]) -> dict[str, str]:
    calls: dict[str, str] = {}
    for group, info in layer_bests.items():
        prep_auc = float(info.get("preparation", {}).get("centroid_auc", float("nan")))
        raw_angular_auc = float(info.get("raw_angular", {}).get("centroid_auc", float("nan")))
        raw_context_auc = float(info.get("raw_context", {}).get("centroid_auc", float("nan")))
        encoder_auc = float(info.get("encoder", {}).get("centroid_auc", float("nan")))
        posterior_auc = float(info.get("posterior_input", {}).get("centroid_auc", float("nan")))
        raw_best = max(value for value in (prep_auc, raw_angular_auc, raw_context_auc) if not math.isnan(value))
        encoded_best = max(value for value in (encoder_auc, posterior_auc) if not math.isnan(value))
        if raw_best >= 0.65 and encoded_best <= raw_best - 0.08:
            calls[group] = "pre-encoder signal exists but weakens materially in encoder/posterior blocks"
        elif encoder_auc >= 0.65 and posterior_auc <= encoder_auc - 0.08:
            calls[group] = "encoder retains signal better than posterior-input blocks; coupling/geometry is the main bottleneck"
        elif raw_context_auc >= 0.65 and raw_angular_auc < 0.60 and encoded_best < 0.60:
            calls[group] = "context is visible before encoding, but the current representation does not route it into stable inference"
        elif raw_best < 0.60 and encoded_best < 0.60:
            calls[group] = "no strong separability anywhere in the audited chain"
        else:
            calls[group] = "signal is partially retained across the chain; failure likely comes from insufficient joint usage rather than outright collapse"
    return calls


def _build_sample_reports(
    sample_indices: list[int],
    sample_ids: np.ndarray,
    labels: dict[str, np.ndarray],
    abs_z: np.ndarray,
    block_catalog: list[dict[str, Any]],
    *,
    top_k_features: int,
) -> dict[str, Any]:
    good_mask = np.asarray(labels["good_sample"], dtype=bool)
    reports: dict[str, Any] = {}
    for sample_index in sample_indices:
        report: dict[str, Any] = {
            "sample_index": int(sample_index),
            "sample_id": str(sample_ids[int(sample_index)]),
            "failure_group": next(
                group
                for group in GROUP_ORDER
                if bool(np.asarray(labels[group], dtype=bool)[int(sample_index)])
            ),
            "abs_z": np.asarray(abs_z[int(sample_index)], dtype=float).tolist(),
            "block_scores": {},
            "top_feature_deviations": {},
        }
        for block in block_catalog:
            report["block_scores"][block["name"]] = _sample_block_score(block["values"], good_mask, sample_index)
        for block_name in (
            "prep_toa_count_summary",
            "angular_physics_features",
            "systematics_observable_features",
            "cadence_summary",
            "bridge_summary",
        ):
            match = next((block for block in block_catalog if block["name"] == block_name), None)
            if match is None:
                continue
            report["top_feature_deviations"][block_name] = _top_feature_deviations(
                match["values"],
                list(match["feature_labels"]),
                good_mask,
                sample_index,
                top_k=top_k_features,
            )
        reports[f"sample_{int(sample_index)}"] = report
    return reports


def _render_summary(
    config: ObservableChainAuditConfig,
    *,
    group_counts: dict[str, int],
    layer_bests: dict[str, dict[str, dict[str, float | str]]],
    bottleneck_calls: dict[str, str],
    train_external_alignment: dict[str, Any] | None,
    sample_reports: dict[str, Any],
    baseline_max_b_abs_z_sample: int,
) -> str:
    lines = [
        "# Observable Chain Audit Summary",
        "",
        f"- raw_dataset: `{config.raw_dataset_path}`",
        f"- adapted_dataset: `{config.adapted_dataset_path}`",
        f"- posterior_artifact: `{config.posterior_artifact_path}`",
        f"- external_results: `{config.external_results_path}`",
        f"- oof_failure_asset: `{config.oof_failure_asset_path}`",
        f"- baseline_max_b_abs_z_sample: `{baseline_max_b_abs_z_sample}`",
        "",
        "## Failure Counts",
        "",
    ]
    for group in GROUP_ORDER:
        lines.append(f"- {group}: {group_counts[group]}")
    lines.extend(["", "## Layer Bottlenecks", ""])
    for group in FOCUS_GROUPS:
        lines.append(f"### {group}")
        lines.append("")
        lines.append(f"- diagnosis: {bottleneck_calls[group]}")
        for layer in ("preparation", "raw_angular", "raw_context", "encoder", "posterior_input"):
            info = layer_bests[group].get(layer)
            if info is None:
                continue
            lines.append(
                f"- {layer}: block={info['block']}, auc={float(info['centroid_auc']):.3f}, "
                f"shift_norm={float(info['shift_norm']):.3f}, dispersion_ratio={float(info['dispersion_ratio']):.3f}, "
                f"saturation={float(info['goodref_saturation_rate']):.3f}"
            )
        lines.append("")
    if train_external_alignment:
        lines.extend(["## Train OOF Vs External", ""])
        for block_name, per_group in train_external_alignment["shared_block_auc"].items():
            lines.append(f"### {block_name}")
            lines.append("")
            for group in FOCUS_GROUPS:
                values = per_group[group]
                lines.append(
                    f"- {group}: train_oof_auc={values['train_oof_auc']:.3f}, "
                    f"external_auc={values['external_auc']:.3f}, delta={values['external_minus_train']:+.3f}"
                )
            lines.append("")
    lines.extend(["## Fixed Samples", ""])
    for key, report in sample_reports.items():
        lines.append(f"### {key}")
        lines.append("")
        lines.append(
            f"- sample_id: `{report['sample_id']}`; group={report['failure_group']}; "
            f"abs_z={np.asarray(report['abs_z'], dtype=float).round(3).tolist()}"
        )
        block_ranking = sorted(
            report["block_scores"].items(),
            key=lambda item: float(item[1]["goodref_rms_z"]),
            reverse=True,
        )[:4]
        for block_name, block_metrics in block_ranking:
            lines.append(
                f"- block {block_name}: rms_z={float(block_metrics['goodref_rms_z']):.3f}, "
                f"max_abs_z={float(block_metrics['goodref_max_abs_z']):.3f}, "
                f"saturation={float(block_metrics['goodref_saturation_fraction']):.3f}"
            )
        for block_name, features in report["top_feature_deviations"].items():
            if not features:
                continue
            top = features[0]
            lines.append(
                f"- top {block_name}: {top['feature']} (goodref_z={float(top['goodref_z']):.3f}, value={float(top['value']):.3g})"
            )
        lines.append("")
    return "\n".join(lines).strip() + "\n"


def _summarize_train_external_alignment(
    config: ObservableChainAuditConfig,
    *,
    external_block_catalog: list[dict[str, Any]],
    external_labels: dict[str, np.ndarray],
) -> dict[str, Any] | None:
    if not config.oof_failure_asset_path:
        return None
    asset_path = Path(config.oof_failure_asset_path)
    if not asset_path.is_file():
        return None
    with np.load(asset_path, allow_pickle=True) as asset:
        good_train = np.asarray(asset["good_sample"], dtype=int).astype(bool)
        shared_blocks = {
            "angular_physics_features": np.asarray(asset["angular_physics"], dtype=float),
            "systematics_observable_features": np.asarray(asset["systematics_observables"], dtype=float),
            "cadence_summary": np.asarray(asset["cadence_summary"], dtype=float),
            "bridge_summary": np.asarray(asset["bridge_summary"], dtype=float),
        }
        external_lookup = {item["name"]: item for item in external_block_catalog}
        shared_block_auc: dict[str, dict[str, dict[str, float]]] = {}
        for block_name, train_values in shared_blocks.items():
            external_block = external_lookup.get(block_name)
            if external_block is None:
                continue
            shared_block_auc[block_name] = {}
            for group in FOCUS_GROUPS:
                train_mask = np.asarray(asset[group], dtype=int).astype(bool)
                external_mask = np.asarray(external_labels[group], dtype=bool)
                train_auc = _centroid_auc(train_values, good_train, train_mask)
                external_auc = _centroid_auc(
                    external_block["values"],
                    np.asarray(external_labels["good_sample"], dtype=bool),
                    external_mask,
                )
                shared_block_auc[block_name][group] = {
                    "train_oof_auc": float(train_auc),
                    "external_auc": float(external_auc),
                    "external_minus_train": float(external_auc - train_auc),
                }
        return {
            "asset_path": str(asset_path),
            "shared_block_auc": shared_block_auc,
        }


def run_observable_chain_audit(config: ObservableChainAuditConfig) -> dict[str, Any]:
    raw_arrays = _load_npz_arrays(config.raw_dataset_path)
    adapted_arrays = _load_npz_arrays(config.adapted_dataset_path)
    external_payload, abs_z, failure_labels = _load_external_evaluation(config.external_results_path)
    sample_ids = np.asarray(raw_arrays["sample_ids"])
    adapted_sample_ids = np.asarray(adapted_arrays["sample_ids"])
    if sample_ids.shape != adapted_sample_ids.shape or np.any(sample_ids != adapted_sample_ids):
        raise ValueError("Raw and adapted sample_ids are not aligned; aborting audit.")

    embedding_views = _build_baseline_embedding_views(config)
    block_catalog = _build_block_catalog(raw_arrays, adapted_arrays, embedding_views)
    group_counts = {
        group: int(np.sum(np.asarray(mask, dtype=bool)))
        for group, mask in failure_labels.items()
        if group != "unsafe"
    }
    block_results: list[dict[str, Any]] = []
    good_mask = np.asarray(failure_labels["good_sample"], dtype=bool)
    for block in block_catalog:
        diagnostics = {
            group: _block_group_diagnostics(block["values"], good_mask, np.asarray(failure_labels[group], dtype=bool))
            for group in GROUP_ORDER
            if group != "good_sample"
        }
        diagnostics["good_sample"] = _block_group_diagnostics(block["values"], good_mask, good_mask)
        block_results.append(
            {
                "name": block["name"],
                "layer": block["layer"],
                "dim": int(_flatten_feature_block(block["values"]).shape[1]),
                "group_diagnostics": diagnostics,
            }
        )

    layer_bests = _summarize_layer_bests(block_results)
    bottleneck_calls = _derive_bottleneck_calls(layer_bests)
    train_external_alignment = _summarize_train_external_alignment(
        config,
        external_block_catalog=block_catalog,
        external_labels=failure_labels,
    )
    baseline_max_b_abs_z_sample = int(np.argmax(np.asarray(abs_z[:, 3], dtype=float)))
    sample_indices = [71, 245, 99, 105, baseline_max_b_abs_z_sample]
    sample_reports = _build_sample_reports(
        sample_indices,
        sample_ids,
        failure_labels,
        abs_z,
        block_catalog,
        top_k_features=int(config.top_k_features),
    )
    result = {
        "inputs": {
            "raw_dataset_path": config.raw_dataset_path,
            "adapted_dataset_path": config.adapted_dataset_path,
            "posterior_artifact_path": config.posterior_artifact_path,
            "external_results_path": config.external_results_path,
        },
        "group_counts": group_counts,
        "baseline_max_b_abs_z_sample": baseline_max_b_abs_z_sample,
        "layer_bests": layer_bests,
        "bottleneck_calls": bottleneck_calls,
        "train_external_alignment": train_external_alignment,
        "block_results": block_results,
        "sample_reports": sample_reports,
        "component_groups": embedding_views["component_groups"],
        "target_names": list(external_payload["target_names"]),
    }
    write_output(result, config.output_dir, config.output_filename)
    write_output(sample_reports, config.output_dir, config.sample_report_filename)
    summary = _render_summary(
        config,
        group_counts=group_counts,
        layer_bests=layer_bests,
        bottleneck_calls=bottleneck_calls,
        train_external_alignment=train_external_alignment,
        sample_reports=sample_reports,
        baseline_max_b_abs_z_sample=baseline_max_b_abs_z_sample,
    )
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / config.summary_filename).write_text(summary, encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit the mainline observable/adapter/embedding chain on ext256.")
    parser.add_argument("--raw-dataset-path", default=None, help="Override raw external dataset path.")
    parser.add_argument("--adapted-dataset-path", default=None, help="Override adapted dataset path.")
    parser.add_argument("--posterior-artifact-path", default=None, help="Override baseline posterior artifact path.")
    parser.add_argument("--external-results-path", default=None, help="Override baseline external results JSON path.")
    parser.add_argument("--oof-failure-asset-path", default=None, help="Override OOF failure asset path.")
    parser.add_argument("--output-dir", default=None, help="Output directory.")
    parser.add_argument("--top-k-features", type=int, default=None, help="Top features per sample report.")
    args = parser.parse_args()

    config = default_observable_chain_audit_config()
    if args.raw_dataset_path:
        config = ObservableChainAuditConfig(**{**config.__dict__, "raw_dataset_path": str(args.raw_dataset_path)})
    if args.adapted_dataset_path:
        config = ObservableChainAuditConfig(**{**config.__dict__, "adapted_dataset_path": str(args.adapted_dataset_path)})
    if args.posterior_artifact_path:
        config = ObservableChainAuditConfig(
            **{**config.__dict__, "posterior_artifact_path": str(args.posterior_artifact_path)}
        )
    if args.external_results_path:
        config = ObservableChainAuditConfig(
            **{**config.__dict__, "external_results_path": str(args.external_results_path)}
        )
    if args.oof_failure_asset_path:
        config = ObservableChainAuditConfig(
            **{**config.__dict__, "oof_failure_asset_path": str(args.oof_failure_asset_path)}
        )
    if args.output_dir:
        config = ObservableChainAuditConfig(**{**config.__dict__, "output_dir": str(args.output_dir)})
    if args.top_k_features is not None:
        config = ObservableChainAuditConfig(**{**config.__dict__, "top_k_features": int(args.top_k_features)})
    run_observable_chain_audit(config)


if __name__ == "__main__":
    main()
