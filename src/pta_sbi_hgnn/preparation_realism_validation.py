from __future__ import annotations

import argparse
import json
import math
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from .hgnn_data_adapter import adapt_residual_v1_formal_dataset
from .observable_support_generate import (
    _allocate_target_counts,
    _build_candidate_specs,
    _cell_key as _support_cell_key,
    _config_from_snapshot,
    _generate_residual_dataset,
    _hard_feature_indices,
    _load_json,
    _load_npz,
    _merge_raw_datasets,
    _truth_shift_summary,
)

SYSTEMATICS_LABEL_TO_INDEX = {
    "coherence_corr_mean": 0,
    "common_fraction_mean": 5,
    "cadence_std": 11,
    "cadence_range": 12,
}

RAW_SUMMARY_LABELS: tuple[str, ...] = (
    "mean_cadence_days_mean",
    "mean_cadence_days_std",
    "span_days_mean",
    "span_days_std",
    "toa_counts_mean",
    "toa_counts_std",
    "toa_valid_fraction",
)


@dataclass(frozen=True)
class PreparationRealismValidationConfig:
    baseline_dataset_path: str
    baseline_config_snapshot_path: str
    support_gap_results_path: str
    preparation_gap_results_path: str
    external_raw_dataset_path: str
    external_adapted_dataset_path: str
    external_results_path: str
    supportfix_gap_attribution_results_path: str
    real_history_library_path: str
    output_dir: str
    target_sample_count: int = 256
    max_cell_fraction: float = 0.20
    candidate_batch_size: int = 64
    max_candidate_attempts: int = 2048
    base_seed: int = 990000
    epoch_keep_probability: float = 1.0
    band_keep_probability: float = 1.0
    pulsar_quality_state_strength: float = 0.35
    epoch_block_outage_rate: float = 0.42
    epoch_block_length_scale: float = 3.5
    band_coupling_strength: float = 0.45
    history_persistence_strength: float = 0.65
    dataset_filename: str = "residual_v1_pilot_dataset.npz"
    result_filename: str = "preparation_realism_validation_results.json"
    summary_filename: str = "preparation_realism_validation_summary.md"
    design_filename: str = "preparation_realism_design.md"


def default_preparation_realism_validation_config() -> PreparationRealismValidationConfig:
    root = Path(__file__).resolve().parents[2]
    return PreparationRealismValidationConfig(
        baseline_dataset_path=str(root / "outputs" / "residual_v1_realism_wsl_16384" / "residual_v1_pilot_dataset_merged.npz"),
        baseline_config_snapshot_path=str(root / "outputs" / "residual_v1_realism_wsl_16384" / "shard_00" / "config_snapshots.json"),
        support_gap_results_path=str(
            root / "outputs" / "observable_support_gap_audit_mainline" / "observable_support_gap_audit_results.json"
        ),
        preparation_gap_results_path=str(
            root / "outputs" / "observable_preparation_gap_audit_mainline" / "observable_preparation_gap_audit_results.json"
        ),
        external_raw_dataset_path=str(root / "outputs" / "residual_v1_realism_wsl_test_256" / "residual_v1_pilot_dataset.npz"),
        external_adapted_dataset_path=str(
            root / "outputs" / "failure_typology_embedding_mainline" / "adapted_dataset" / "adapted_benchmark_dataset.npz"
        ),
        external_results_path=str(root / "outputs" / "sbi_4d_external_test_wsl_256_bal_cdf0p25_z0p01" / "external_test_results.json"),
        supportfix_gap_attribution_results_path=str(
            root / "outputs" / "observable_gap_attribution_mainline" / "gap_attribution_results.json"
        ),
        real_history_library_path=str(
            root / "outputs" / "real_observation_history_nanograv15yr" / "real_observation_history_library.json"
        ),
        output_dir=str(root / "outputs" / "preparation_realism_realmeta_validation_wsl_v1"),
    )


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    defaults = default_preparation_realism_validation_config()
    parser = argparse.ArgumentParser(description="Validate a small-batch TOA-mask realism capability before any new 4D training.")
    parser.add_argument("--baseline-dataset", default=defaults.baseline_dataset_path)
    parser.add_argument("--baseline-config-snapshot", default=defaults.baseline_config_snapshot_path)
    parser.add_argument("--support-gap-results", default=defaults.support_gap_results_path)
    parser.add_argument("--preparation-gap-results", default=defaults.preparation_gap_results_path)
    parser.add_argument("--external-raw-dataset", default=defaults.external_raw_dataset_path)
    parser.add_argument("--external-adapted-dataset", default=defaults.external_adapted_dataset_path)
    parser.add_argument("--external-results", default=defaults.external_results_path)
    parser.add_argument("--supportfix-gap-attribution-results", default=defaults.supportfix_gap_attribution_results_path)
    parser.add_argument("--real-history-library", default=defaults.real_history_library_path)
    parser.add_argument("--output-dir", default=defaults.output_dir)
    parser.add_argument("--target-sample-count", type=int, default=defaults.target_sample_count)
    parser.add_argument("--max-cell-fraction", type=float, default=defaults.max_cell_fraction)
    parser.add_argument("--candidate-batch-size", type=int, default=defaults.candidate_batch_size)
    parser.add_argument("--max-candidate-attempts", type=int, default=defaults.max_candidate_attempts)
    parser.add_argument("--base-seed", type=int, default=defaults.base_seed)
    parser.add_argument("--epoch-keep-probability", type=float, default=defaults.epoch_keep_probability)
    parser.add_argument("--band-keep-probability", type=float, default=defaults.band_keep_probability)
    parser.add_argument("--pulsar-quality-state-strength", type=float, default=defaults.pulsar_quality_state_strength)
    parser.add_argument("--epoch-block-outage-rate", type=float, default=defaults.epoch_block_outage_rate)
    parser.add_argument("--epoch-block-length-scale", type=float, default=defaults.epoch_block_length_scale)
    parser.add_argument("--band-coupling-strength", type=float, default=defaults.band_coupling_strength)
    parser.add_argument("--history-persistence-strength", type=float, default=defaults.history_persistence_strength)
    return parser.parse_args(argv)


def load_preparation_realism_validation_config(argv: list[str] | None = None) -> PreparationRealismValidationConfig:
    args = _parse_args(argv)
    return PreparationRealismValidationConfig(
        baseline_dataset_path=str(args.baseline_dataset).strip(),
        baseline_config_snapshot_path=str(args.baseline_config_snapshot).strip(),
        support_gap_results_path=str(args.support_gap_results).strip(),
        preparation_gap_results_path=str(args.preparation_gap_results).strip(),
        external_raw_dataset_path=str(args.external_raw_dataset).strip(),
        external_adapted_dataset_path=str(args.external_adapted_dataset).strip(),
        external_results_path=str(args.external_results).strip(),
        supportfix_gap_attribution_results_path=str(args.supportfix_gap_attribution_results).strip(),
        real_history_library_path=str(args.real_history_library).strip(),
        output_dir=str(args.output_dir).strip(),
        target_sample_count=int(args.target_sample_count),
        max_cell_fraction=float(args.max_cell_fraction),
        candidate_batch_size=int(args.candidate_batch_size),
        max_candidate_attempts=int(args.max_candidate_attempts),
        base_seed=int(args.base_seed),
        epoch_keep_probability=float(args.epoch_keep_probability),
        band_keep_probability=float(args.band_keep_probability),
        pulsar_quality_state_strength=float(args.pulsar_quality_state_strength),
        epoch_block_outage_rate=float(args.epoch_block_outage_rate),
        epoch_block_length_scale=float(args.epoch_block_length_scale),
        band_coupling_strength=float(args.band_coupling_strength),
        history_persistence_strength=float(args.history_persistence_strength),
    )


def evaluate_preparation_realism_gate(
    *,
    candidate_toa_valid_wasserstein: float,
    candidate_toa_counts_wasserstein: float,
    reference_toa_valid_wasserstein: float,
    reference_toa_counts_wasserstein: float,
    target_coverage_fraction: float,
    truth_drift_overall_small: bool,
) -> dict[str, Any]:
    checks = {
        "acceptance_target_met": True,
        "target_coverage": bool(float(target_coverage_fraction) >= 0.95),
        "toa_valid_fraction_improved": bool(float(candidate_toa_valid_wasserstein) < float(reference_toa_valid_wasserstein)),
        "toa_counts_mean_improved": bool(float(candidate_toa_counts_wasserstein) < float(reference_toa_counts_wasserstein)),
        "truth_drift_small": bool(truth_drift_overall_small),
    }
    overall_pass = all(bool(value) for value in checks.values())
    return {"overall_pass": overall_pass, "checks": checks}


def _safe_quantile(values: np.ndarray, q: float) -> float:
    return float(np.quantile(np.asarray(values, dtype=float), q))


def _raw_summary_features(raw_arrays: dict[str, np.ndarray]) -> np.ndarray:
    mean_cadence_days = np.asarray(raw_arrays["mean_cadence_days"], dtype=float)
    span_days = np.asarray(raw_arrays["span_days"], dtype=float)
    valid_mask = np.asarray(raw_arrays["toa_valid_mask"], dtype=bool)
    toa_counts = np.sum(valid_mask, axis=-1, dtype=float)
    valid_fraction = np.mean(valid_mask, axis=-1, dtype=float)
    return np.stack(
        [
            np.mean(mean_cadence_days, axis=1),
            np.std(mean_cadence_days, axis=1),
            np.mean(span_days, axis=1),
            np.std(span_days, axis=1),
            np.mean(toa_counts, axis=1),
            np.std(toa_counts, axis=1),
            np.mean(valid_fraction, axis=1),
        ],
        axis=1,
    )


def _feature_shift(train_values: np.ndarray, compare_values: np.ndarray) -> dict[str, float]:
    train = np.asarray(train_values, dtype=float)
    compare = np.asarray(compare_values, dtype=float)
    iqr = _safe_quantile(train, 0.75) - _safe_quantile(train, 0.25)
    if abs(iqr) <= 1.0e-12:
        iqr = max(float(np.std(train)), 1.0)
    q = np.linspace(0.0, 1.0, max(train.size, compare.size, 2), dtype=float)
    train_interp = np.interp(q, np.linspace(0.0, 1.0, max(train.size, 2), dtype=float), np.sort(train))
    compare_interp = np.interp(q, np.linspace(0.0, 1.0, max(compare.size, 2), dtype=float), np.sort(compare))
    points = np.unique(np.concatenate([train, compare]))
    train_cdf = np.searchsorted(np.sort(train), points, side="right") / max(1, train.size)
    compare_cdf = np.searchsorted(np.sort(compare), points, side="right") / max(1, compare.size)
    return {
        "normalized_wasserstein": float(np.mean(np.abs(train_interp - compare_interp)) / iqr),
        "ks": float(np.max(np.abs(train_cdf - compare_cdf))),
    }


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
    return np.asarray([np.asarray(summary_by_id[str(sample_id)], dtype=float) for sample_id in selected_ids], dtype=float)


def _raw_shift_map(reference: np.ndarray, compare: np.ndarray) -> dict[str, dict[str, float]]:
    if reference.shape[0] == 0 or compare.shape[0] == 0:
        return {label: {"normalized_wasserstein": 0.0, "ks": 0.0} for label in RAW_SUMMARY_LABELS}
    return {
        RAW_SUMMARY_LABELS[index]: _feature_shift(reference[:, index], compare[:, index])
        for index in range(reference.shape[1])
    }


def _weighted_feature_summary(cell_audits: list[dict[str, Any]], *, shift_key: str) -> dict[str, Any]:
    weighted: dict[str, float] = {}
    total_weight = 0.0
    for cell in cell_audits:
        weight = float(cell["counts"]["external_failure"])
        if weight <= 0.0:
            continue
        total_weight += weight
        for label in RAW_SUMMARY_LABELS:
            shift = float(cell[shift_key][label]["normalized_wasserstein"])
            weighted[label] = weighted.get(label, 0.0) + weight * shift
    means = {label: float(weighted.get(label, 0.0) / total_weight) if total_weight > 0.0 else 0.0 for label in RAW_SUMMARY_LABELS}
    dominant = max(means, key=means.get)
    return {
        "weighted_mean_normalized_wasserstein": means,
        "dominant_feature": dominant,
        "dominant_value": float(means[dominant]),
    }


def _per_cell_coverage(cell_audits: list[dict[str, Any]]) -> dict[str, Any]:
    total_external_failure = float(sum(float(cell["counts"]["external_failure"]) for cell in cell_audits))
    covered_external_failure = float(
        sum(float(cell["counts"]["external_failure"]) for cell in cell_audits if int(cell["counts"]["candidate"]) > 0)
    )
    return {
        "covered_target_cells": int(sum(1 for cell in cell_audits if int(cell["counts"]["candidate"]) > 0)),
        "total_target_cells": int(len(cell_audits)),
        "external_failure_mass_in_target_cells": total_external_failure,
        "covered_external_failure_mass": covered_external_failure,
        "covered_external_failure_fraction": float(covered_external_failure / max(total_external_failure, 1.0)),
    }


def _load_external_failure_mask(external_results_path: str, n_samples: int) -> np.ndarray:
    payload = json.loads(Path(external_results_path).read_text(encoding="utf-8"))
    if "candidate_typology_counts" in payload:
        raise ValueError("external_results_path must point to external_test_results.json, not comparison_to_baseline.json")
    truth = np.asarray(payload["posterior_examples"]["truth"], dtype=float)
    posterior_mean = np.asarray(payload["posterior_examples"]["posterior_mean"], dtype=float)
    posterior_std = np.asarray(payload["posterior_examples"]["posterior_std"], dtype=float)
    abs_z = np.abs((posterior_mean - truth) / np.maximum(posterior_std, 1.0e-12))
    phi = abs_z[:, 0] > 1.0
    mbh = abs_z[:, 1] > 1.0
    beta = abs_z[:, 2] > 1.0
    bbh = abs_z[:, 3] > 1.0
    head_mass = phi | mbh
    mixed = bbh & head_mass
    failure = mixed | (bbh & ~head_mass) | (head_mass & ~bbh)
    if int(failure.shape[0]) != int(n_samples):
        raise ValueError("External failure mask length does not match adapted/raw dataset length.")
    return np.asarray(failure, dtype=bool)


def _render_design(config: PreparationRealismValidationConfig) -> str:
    lines = [
        "# Preparation Realism Design v2",
        "",
        "## Capability",
        "",
        "- Keep the canonical baseline default-off while replacing synthetic mask heuristics with real PTA observation-history templates.",
        "- Reuse actual TOA timing histories to set schedule sparsity, epoch irregularity, and band occupancy before residual synthesis.",
        "- Preserve the original 4D truth prior and the existing cadence/systematics target-cell acceptance logic.",
        "",
        "## Validation Profile",
        "",
        f"- real_history_library_path: {config.real_history_library_path}",
        f"- epoch_keep_probability: {config.epoch_keep_probability:.3f}",
        f"- band_keep_probability: {config.band_keep_probability:.3f}",
        f"- pulsar_quality_state_strength: {config.pulsar_quality_state_strength:.3f}",
        f"- epoch_block_outage_rate: {config.epoch_block_outage_rate:.3f}",
        f"- epoch_block_length_scale: {config.epoch_block_length_scale:.3f}",
        f"- band_coupling_strength: {config.band_coupling_strength:.3f}",
        f"- history_persistence_strength: {config.history_persistence_strength:.3f}",
        f"- target_sample_count: {config.target_sample_count}",
        f"- candidate_batch_size: {config.candidate_batch_size}",
        "",
        "## Acceptance Goal",
        "",
        "- Stay inside the already identified hard cells.",
        "- Reduce target-cell `toa_valid_fraction` mismatch below the current supportfix reference.",
        "- Reduce target-cell `toa_counts_mean` mismatch at the same time.",
        "- Keep merged truth drift in the small-drift regime.",
        "",
    ]
    return "\n".join(lines)


def _render_summary(results: dict[str, Any]) -> str:
    gate = dict(results["gate"])
    coverage = dict(results["target_coverage"])
    candidate = dict(results["candidate_weighted_raw_shift"])
    reference = dict(results["reference_supportfix_weighted_raw_shift"])
    lines = [
        "# Preparation realism validation summary",
        "",
        "## Decision",
        "",
        f"- overall_pass: {int(bool(gate['overall_pass']))}",
        f"- acceptance_target_met: {int(bool(gate['checks']['acceptance_target_met']))}",
        f"- target_coverage: {int(bool(gate['checks']['target_coverage']))}",
        f"- toa_valid_fraction_improved: {int(bool(gate['checks']['toa_valid_fraction_improved']))}",
        f"- toa_counts_mean_improved: {int(bool(gate['checks']['toa_counts_mean_improved']))}",
        f"- truth_drift_small: {int(bool(gate['checks']['truth_drift_small']))}",
        "",
        "## Validation Metrics",
        "",
        f"- covered_target_cells: {coverage['covered_target_cells']} / {coverage['total_target_cells']}",
        f"- covered_external_failure_fraction: {coverage['covered_external_failure_fraction']:.3f}",
        f"- candidate_toa_valid_fraction_w/IQR: {candidate['toa_valid_fraction']:.3f}",
        f"- reference_toa_valid_fraction_w/IQR: {reference['toa_valid_fraction']:.3f}",
        f"- candidate_toa_counts_mean_w/IQR: {candidate['toa_counts_mean']:.3f}",
        f"- reference_toa_counts_mean_w/IQR: {reference['toa_counts_mean']:.3f}",
        f"- merged_truth_drift_small: {int(bool(results['truth_shift']['overall_small']))}",
        "",
        "## Interpretation",
        "",
    ]
    if bool(gate["overall_pass"]):
        lines.extend(
            [
                "- The mask-realism profile reduced both target-cell observation sparsity mismatches while keeping truth drift small.",
                "- This is sufficient to justify a single baseline-style HGNN + 4D SBI validation run on a merged training set.",
            ]
        )
    else:
        lines.extend(
            [
                "- The mask-realism profile did not clear the small-batch gate.",
                "- Do not start a new HGNN/SBI training run; refine the preparation realism design or stop at a capability-gap conclusion.",
            ]
        )
    return "\n".join(lines)


def run_preparation_realism_validation(config: PreparationRealismValidationConfig) -> dict[str, Any]:
    support_gap = _load_json(config.support_gap_results_path)
    preparation_gap = _load_json(config.preparation_gap_results_path)
    supportfix_gap = _load_json(config.supportfix_gap_attribution_results_path)
    if str(support_gap.get("recommended_route")) != "support_exists_but_misaligned":
        raise ValueError("Preparation realism validation assumes support_exists_but_misaligned.")
    if str(preparation_gap.get("recommendation")) != "simulator_can_generate_but_train_support_definition_misaligned":
        raise ValueError("Preparation realism validation assumes simulator_can_generate_but_train_support_definition_misaligned.")

    config_snapshots = _load_json(config.baseline_config_snapshot_path)
    if not isinstance(config_snapshots, list) or not config_snapshots or not isinstance(config_snapshots[0], dict):
        raise ValueError("baseline_config_snapshot_path must point to a non-empty config snapshot list.")
    base_config = _config_from_snapshot(dict(config_snapshots[0]))
    base_config = replace(
        base_config,
        observation=replace(
            base_config.observation,
            real_history_library_path=str(config.real_history_library_path),
            epoch_keep_probability=float(config.epoch_keep_probability),
            band_keep_probability=float(config.band_keep_probability),
            pulsar_quality_state_strength=float(config.pulsar_quality_state_strength),
            epoch_block_outage_rate=float(config.epoch_block_outage_rate),
            epoch_block_length_scale=float(config.epoch_block_length_scale),
            band_coupling_strength=float(config.band_coupling_strength),
            history_persistence_strength=float(config.history_persistence_strength),
        ),
    )

    target_cells = list(support_gap["target_cells"])
    target_counts = _allocate_target_counts(
        target_cells,
        total=int(config.target_sample_count),
        max_cell_fraction=float(config.max_cell_fraction),
    )
    hard_labels = [str(label) for label in support_gap["hard_cell_feature_labels"]]
    hard_edges = [list(item) for item in support_gap["hard_cell_bin_edges"]]
    hard_indices = _hard_feature_indices(support_gap)

    accepted_specs = []
    accepted_metadata: dict[str, dict[str, Any]] = {}
    accepted_counts = {str(key): 0 for key in target_counts}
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
                dataset_version="residual_v1_mask_realism_candidate_batch_v1",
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
            cell_keys = [_support_cell_key(row, hard_labels) for row in cell_bins]
            for batch_index, cell_key in enumerate(cell_keys):
                if cell_key not in target_counts:
                    continue
                if accepted_counts[cell_key] >= int(target_counts[cell_key]):
                    continue
                spec = batch_specs[batch_index]
                accepted_specs.append(spec)
                accepted_counts[cell_key] += 1
                metadata = dict(batch_metadata[spec.sample_id])
                metadata["preparation_realism_target_cell"] = cell_key
                metadata["preparation_realism_profile"] = "real_history_template_v1"
                accepted_metadata[spec.sample_id] = metadata
                if len(accepted_specs) >= int(config.target_sample_count):
                    break
        attempts += len(batch_specs)

    if len(accepted_specs) == 0:
        raise ValueError(
            f"Accepted zero realism-validation samples after {attempts} attempts; no gate can be evaluated."
        )

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    generation = _generate_residual_dataset(
        base_config,
        output_dir,
        dataset_version="residual_v1_real_history_validation_v1",
        dataset_filename=config.dataset_filename,
        sample_specs=accepted_specs,
        validate=False,
        validate_fn=None,
        sample_metadata_by_id=accepted_metadata,
        extra_index_payload={
            "support_gap_results_path": str(Path(config.support_gap_results_path)),
            "preparation_gap_results_path": str(Path(config.preparation_gap_results_path)),
            "target_counts": target_counts,
            "accepted_counts": accepted_counts,
            "preparation_realism_profile": {
                "real_history_library_path": str(config.real_history_library_path),
                "epoch_keep_probability": float(config.epoch_keep_probability),
                "band_keep_probability": float(config.band_keep_probability),
                "pulsar_quality_state_strength": float(config.pulsar_quality_state_strength),
                "epoch_block_outage_rate": float(config.epoch_block_outage_rate),
                "epoch_block_length_scale": float(config.epoch_block_length_scale),
                "band_coupling_strength": float(config.band_coupling_strength),
                "history_persistence_strength": float(config.history_persistence_strength),
            },
        },
        persist_run_outputs=False,
    )
    adapt_residual_v1_formal_dataset(output_dir, output_dir / "adapted_dataset")

    baseline_arrays = _load_npz(config.baseline_dataset_path)
    candidate_arrays = _load_npz(generation["dataset_path"])
    merged_arrays = _merge_raw_datasets(baseline_arrays, candidate_arrays)
    truth_shift = _truth_shift_summary(baseline_arrays, merged_arrays)

    external_adapted = _load_npz(config.external_adapted_dataset_path)
    external_raw = _load_npz(config.external_raw_dataset_path)
    candidate_adapted = _load_npz(output_dir / "adapted_dataset" / "adapted_benchmark_dataset.npz")

    external_failure_mask = _load_external_failure_mask(
        config.external_results_path,
        int(np.asarray(external_adapted["sample_ids"]).shape[0]),
    )
    external_raw_map = _summary_by_sample_id(external_raw)
    candidate_raw_map = _summary_by_sample_id(candidate_arrays)
    external_sample_ids = np.asarray(external_adapted["sample_ids"]).astype(str)
    candidate_sample_ids = np.asarray(candidate_adapted["sample_ids"]).astype(str)

    external_hard = _hard_feature_matrix(np.asarray(external_adapted["systematics_observable_features"], dtype=float), hard_labels)
    candidate_hard = _hard_feature_matrix(np.asarray(candidate_adapted["systematics_observable_features"], dtype=float), hard_labels)
    external_bin_keys = np.asarray([_cell_key(row, hard_labels) for row in _assign_bins(external_hard, hard_edges)], dtype=object)
    candidate_bin_keys = np.asarray([_cell_key(row, hard_labels) for row in _assign_bins(candidate_hard, hard_edges)], dtype=object)

    cell_audits: list[dict[str, Any]] = []
    for cell in target_cells:
        cell_key = str(cell["cell_key"])
        external_failure_cell_mask = np.asarray((external_bin_keys == cell_key) & external_failure_mask, dtype=bool)
        candidate_cell_mask = np.asarray(candidate_bin_keys == cell_key, dtype=bool)
        external_failure_raw = _align_group_features(external_raw_map, external_sample_ids, external_failure_cell_mask)
        candidate_raw_group = _align_group_features(candidate_raw_map, candidate_sample_ids, candidate_cell_mask)
        cell_audits.append(
            {
                "cell_key": cell_key,
                "counts": {
                    "external_failure": int(np.sum(external_failure_cell_mask)),
                    "candidate": int(np.sum(candidate_cell_mask)),
                },
                "candidate_vs_external_failure": _raw_shift_map(candidate_raw_group, external_failure_raw),
            }
        )

    target_coverage = _per_cell_coverage(cell_audits)
    weighted_candidate = _weighted_feature_summary(
        [
            {
                "counts": {"external_failure": cell["counts"]["external_failure"]},
                "candidate_vs_external_failure": cell["candidate_vs_external_failure"],
            }
            for cell in cell_audits
        ],
        shift_key="candidate_vs_external_failure",
    )
    reference_weighted = dict(supportfix_gap["weighted_supportfix_vs_external_failure"]["weighted_mean_normalized_wasserstein"])
    candidate_weighted = dict(weighted_candidate["weighted_mean_normalized_wasserstein"])
    gate = evaluate_preparation_realism_gate(
        candidate_toa_valid_wasserstein=float(candidate_weighted["toa_valid_fraction"]),
        candidate_toa_counts_wasserstein=float(candidate_weighted["toa_counts_mean"]),
        reference_toa_valid_wasserstein=float(reference_weighted["toa_valid_fraction"]),
        reference_toa_counts_wasserstein=float(reference_weighted["toa_counts_mean"]),
        target_coverage_fraction=float(target_coverage["covered_external_failure_fraction"]),
        truth_drift_overall_small=bool(truth_shift["overall_small"]),
    )
    gate["checks"]["acceptance_target_met"] = bool(len(accepted_specs) >= int(config.target_sample_count))
    gate["overall_pass"] = bool(gate["overall_pass"] and gate["checks"]["acceptance_target_met"])

    results = {
        "profile": {
            "real_history_library_path": str(config.real_history_library_path),
            "epoch_keep_probability": float(config.epoch_keep_probability),
            "band_keep_probability": float(config.band_keep_probability),
            "pulsar_quality_state_strength": float(config.pulsar_quality_state_strength),
            "epoch_block_outage_rate": float(config.epoch_block_outage_rate),
            "epoch_block_length_scale": float(config.epoch_block_length_scale),
            "band_coupling_strength": float(config.band_coupling_strength),
            "history_persistence_strength": float(config.history_persistence_strength),
        },
        "generation": {
            "attempts": int(attempts),
            "n_generated": int(len(accepted_specs)),
            "target_sample_count": int(config.target_sample_count),
            "acceptance_target_met": bool(len(accepted_specs) >= int(config.target_sample_count)),
            "accepted_counts": accepted_counts,
            "target_counts": target_counts,
            "dataset_path": str(Path(generation["dataset_path"])),
            "dataset_index_path": str(Path(generation["dataset_index_path"])),
        },
        "target_coverage": target_coverage,
        "candidate_weighted_raw_shift": candidate_weighted,
        "reference_supportfix_weighted_raw_shift": reference_weighted,
        "truth_shift": truth_shift,
        "gate": gate,
        "target_cell_audit": cell_audits,
    }
    (output_dir / config.result_filename).write_text(json.dumps(results, indent=2), encoding="utf-8")
    (output_dir / config.design_filename).write_text(_render_design(config), encoding="utf-8")
    (output_dir / config.summary_filename).write_text(_render_summary(results), encoding="utf-8")
    return results


def main(argv: list[str] | None = None) -> int:
    config = load_preparation_realism_validation_config(argv)
    run_preparation_realism_validation(config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
