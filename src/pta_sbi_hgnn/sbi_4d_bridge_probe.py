from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np

from .benchmark_dataset import make_reproducible_split_indices
from .io import write_output
from .sbi_4d import (
    SBI4DConfig,
    _bridge_summary_labels,
    _build_embedding_blocks,
    evaluate_saved_sbi_4d_posterior,
    load_sbi_4d_posterior_artifact,
)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a lightweight b_BH bridge probe on a saved 4D SBI asset or encoder checkpoint."
    )
    parser.add_argument("--dataset", required=True, help="Dataset path used for the bridge probe.")
    parser.add_argument("--artifact", default="", help="Optional saved SBI posterior artifact used to derive failure labels.")
    parser.add_argument("--encoder-checkpoint", default="", help="Optional encoder checkpoint when no artifact is provided.")
    parser.add_argument("--output-dir", required=True, help="Directory where probe outputs are written.")
    parser.add_argument(
        "--bridge-summary-strategy",
        default="angular_systematics_v1",
        choices=("cross_block_v1", "angular_systematics_v1"),
        help="Bridge summary strategy to probe.",
    )
    parser.add_argument("--target-name", default="b_BH", help="Target parameter used for the truth probe.")
    parser.add_argument("--dataset-adapter-kind", default="residual_v1_formal", help="Dataset adapter kind when no artifact is provided.")
    parser.add_argument("--systematics-feature-field", default="systematics_observable_features", help="Systematics feature field.")
    parser.add_argument("--train-fraction", type=float, default=0.7, help="Train split fraction.")
    parser.add_argument("--test-fraction", type=float, default=0.2, help="Test split fraction.")
    parser.add_argument("--seed", type=int, default=2026, help="Split seed.")
    parser.add_argument("--limit-samples", type=int, default=None, help="Optional sample cap applied before the probe.")
    parser.add_argument("--num-posterior-samples", type=int, default=128, help="Posterior draws per sample when deriving failure labels.")
    parser.add_argument("--zscore-threshold", type=float, default=1.5, help="Absolute z-score threshold for b_BH failure labels.")
    parser.add_argument("--cdf-tail-threshold", type=float, default=0.45, help="Posterior CDF tail threshold for b_BH failure labels.")
    parser.add_argument("--min-truth-r2", type=float, default=0.10, help="Quick-gate threshold for b_BH truth R^2.")
    parser.add_argument("--min-failure-auc", type=float, default=0.58, help="Quick-gate threshold for b_BH failure AUC.")
    parser.add_argument("--device", default="cpu", help="Torch device passed through to artifact evaluation.")
    return parser.parse_args(argv)


def _resolve_config(args: argparse.Namespace) -> tuple[SBI4DConfig, dict[str, Any] | None]:
    artifact_metadata: dict[str, Any] | None = None
    encoder_checkpoint = args.encoder_checkpoint.strip()
    target_names: tuple[str, str, str, str] = ("phi_star", "M_BH_max", "beta", "b_BH")
    dataset_adapter_kind = args.dataset_adapter_kind.strip() or "residual_v1_formal"
    global_feature_fields = (
        "split_foreground_power_total",
        "split_background_power_total",
        "split_foreground_fourth_total",
        "total_residual_rms_per_pulsar",
        "cadence_summary",
    )
    auxiliary_bridge_feature_field: str | None = None

    artifact_path = args.artifact.strip()
    if artifact_path:
        artifact = load_sbi_4d_posterior_artifact(artifact_path, device=args.device)
        artifact_metadata = dict(artifact["training_metadata"]["artifact_metadata"])
        encoder_checkpoint = str(artifact_metadata["encoder_checkpoint"])
        target_names = tuple(str(item) for item in artifact_metadata["target_names"])  # type: ignore[assignment]
        dataset_adapter_kind = (
            str(artifact_metadata["dataset_adapter_kind"])
            if artifact_metadata["dataset_adapter_kind"] is not None
            else dataset_adapter_kind
        )
        global_feature_fields = tuple(str(item) for item in artifact_metadata["global_feature_fields"])
        if artifact_metadata.get("auxiliary_bridge_feature_field") is not None:
            auxiliary_bridge_feature_field = str(artifact_metadata["auxiliary_bridge_feature_field"])

    if not encoder_checkpoint:
        raise ValueError("Either --artifact or --encoder-checkpoint must be provided.")

    config = SBI4DConfig(
        dataset_path=str(args.dataset),
        encoder_checkpoint=encoder_checkpoint,
        output_dir=str(args.output_dir),
        target_names=target_names,
        dataset_adapter_kind=dataset_adapter_kind,
        global_feature_fields=global_feature_fields,
        systematics_feature_field=str(args.systematics_feature_field).strip() or None,
        auxiliary_bridge_feature_field=auxiliary_bridge_feature_field,
        bridge_summary_strategy=str(args.bridge_summary_strategy),
        embedding_strategy="physical_split_joint_4d",
        seed=int(args.seed),
        train_fraction=float(args.train_fraction),
        test_fraction=float(args.test_fraction),
        limit_samples=int(args.limit_samples) if args.limit_samples is not None else None,
        device=str(args.device),
    )
    return config, artifact_metadata


def _fit_probe(x_train: np.ndarray, y_train: np.ndarray) -> dict[str, np.ndarray]:
    mean = np.mean(x_train, axis=0)
    scale = np.std(x_train, axis=0)
    scale = np.where(scale > 0.0, scale, 1.0)
    x_train_std = (x_train - mean) / scale
    design = np.concatenate([np.ones((x_train_std.shape[0], 1), dtype=float), x_train_std], axis=1)
    coef = np.linalg.lstsq(design, y_train, rcond=None)[0]
    return {
        "mean": np.asarray(mean, dtype=float),
        "scale": np.asarray(scale, dtype=float),
        "coef": np.asarray(coef, dtype=float),
    }


def _predict_probe(model: dict[str, np.ndarray], x: np.ndarray) -> np.ndarray:
    x_std = (x - model["mean"]) / model["scale"]
    design = np.concatenate([np.ones((x_std.shape[0], 1), dtype=float), x_std], axis=1)
    return design @ model["coef"]


def _r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    centered = y_true - np.mean(y_true)
    denom = float(np.sum(centered**2))
    if denom <= 0.0:
        return 0.0
    return float(1.0 - np.sum((y_true - y_pred) ** 2) / denom)


def _binary_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(labels, dtype=bool)
    s = np.asarray(scores, dtype=float)
    pos = s[y]
    neg = s[~y]
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    comparisons = (pos[:, None] > neg[None, :]).astype(float)
    ties = (pos[:, None] == neg[None, :]).astype(float)
    return float(np.mean(comparisons) + 0.5 * np.mean(ties))


def _top_feature_weights(labels: tuple[str, ...], weights: np.ndarray, top_k: int = 8) -> list[dict[str, float | str]]:
    abs_weights = np.abs(np.asarray(weights, dtype=float))
    if abs_weights.size == 0:
        return []
    order = np.argsort(-abs_weights)[: min(top_k, abs_weights.size)]
    return [
        {
            "feature": str(labels[index]),
            "weight": float(weights[index]),
            "abs_weight": float(abs_weights[index]),
        }
        for index in order.tolist()
    ]


def _compute_failure_payload(
    artifact_path: str,
    config: SBI4DConfig,
    *,
    zscore_threshold: float,
    cdf_tail_threshold: float,
    num_posterior_samples: int,
    device: str,
) -> dict[str, Any]:
    evaluation = evaluate_saved_sbi_4d_posterior(
        artifact_path,
        dataset_path=config.dataset_path,
        device=device,
        num_posterior_samples=num_posterior_samples,
        max_evaluations=config.limit_samples,
        seed=config.seed,
    )
    target_names = tuple(str(item) for item in evaluation["target_names"])
    if "b_BH" not in target_names:
        raise ValueError("Failure probe expects b_BH to be one of the evaluated target names.")
    b_index = target_names.index("b_BH")

    truth = np.asarray(evaluation["posterior_examples"]["truth"], dtype=float)
    posterior_mean = np.asarray(evaluation["posterior_examples"]["posterior_mean"], dtype=float)
    posterior_std = np.asarray(evaluation["posterior_examples"]["posterior_std"], dtype=float)
    posterior_cdf = np.asarray(evaluation["posterior_examples"]["posterior_cdf_at_truth"], dtype=float)

    abs_z = np.abs((posterior_mean[:, b_index] - truth[:, b_index]) / np.clip(posterior_std[:, b_index], 1.0e-12, None))
    cdf_tail = np.abs(posterior_cdf[:, b_index] - 0.5)
    labels = (abs_z >= zscore_threshold) | (cdf_tail >= cdf_tail_threshold)
    return {
        "labels": labels.astype(bool),
        "abs_z": abs_z,
        "cdf_tail": cdf_tail,
        "n_failure": int(np.sum(labels)),
        "failure_rate": float(np.mean(labels)),
        "posterior_evaluation": evaluation,
    }


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    config, _ = _resolve_config(args)

    bridge_labels = _bridge_summary_labels(config.bridge_summary_strategy)
    _, targets, _, _, _, bridge_summary, _, _ = _build_embedding_blocks(config)
    if bridge_summary is None or bridge_summary.shape[1] == 0:
        raise ValueError("Selected bridge summary strategy produced no bridge features.")
    if config.target_names.count(args.target_name) != 1:
        raise ValueError(f"target_name={args.target_name!r} must appear exactly once in config.target_names.")
    target_index = config.target_names.index(args.target_name)
    target_values = np.asarray(targets[:, target_index], dtype=float)

    split_indices = make_reproducible_split_indices(
        bridge_summary.shape[0],
        train_fraction=config.train_fraction,
        val_fraction=max(0.0, 1.0 - config.train_fraction - config.test_fraction),
        seed=config.seed,
        shuffle=True,
    )
    train_idx = split_indices["train"]
    test_idx = split_indices["test"]

    truth_probe = _fit_probe(bridge_summary[train_idx], target_values[train_idx])
    truth_pred_test = _predict_probe(truth_probe, bridge_summary[test_idx])
    truth_weights = np.asarray(truth_probe["coef"][1:], dtype=float)

    result: dict[str, Any] = {
        "dataset_path": config.dataset_path,
        "artifact_path": args.artifact.strip() or None,
        "encoder_checkpoint": config.encoder_checkpoint,
        "bridge_summary_strategy": config.bridge_summary_strategy,
        "bridge_feature_labels": list(bridge_labels),
        "n_samples": int(bridge_summary.shape[0]),
        "split": {
            "seed": int(config.seed),
            "n_train": int(train_idx.size),
            "n_test": int(test_idx.size),
        },
        "truth_probe": {
            "target_name": str(args.target_name),
            "b_truth_test_r2": _r2_score(target_values[test_idx], truth_pred_test),
            "b_truth_test_mae": float(np.mean(np.abs(truth_pred_test - target_values[test_idx]))),
            "top_weights": _top_feature_weights(bridge_labels, truth_weights),
        },
        "gate": {
            "min_truth_r2": float(args.min_truth_r2),
            "min_failure_auc": float(args.min_failure_auc),
        },
    }

    artifact_path = args.artifact.strip()
    if artifact_path:
        failure_payload = _compute_failure_payload(
            artifact_path,
            config,
            zscore_threshold=float(args.zscore_threshold),
            cdf_tail_threshold=float(args.cdf_tail_threshold),
            num_posterior_samples=int(args.num_posterior_samples),
            device=str(args.device),
        )
        failure_labels = np.asarray(failure_payload["labels"], dtype=bool)
        failure_probe = _fit_probe(bridge_summary[train_idx], failure_labels[train_idx].astype(float))
        failure_scores_test = _predict_probe(failure_probe, bridge_summary[test_idx])
        failure_auc = _binary_auc(failure_labels[test_idx], failure_scores_test)
        failure_weights = np.asarray(failure_probe["coef"][1:], dtype=float)
        result["failure_probe"] = {
            "bh_failure_test_auc": failure_auc,
            "n_failure_total": int(failure_payload["n_failure"]),
            "failure_rate_total": float(failure_payload["failure_rate"]),
            "n_failure_test": int(np.sum(failure_labels[test_idx])),
            "failure_rate_test": float(np.mean(failure_labels[test_idx])) if test_idx.size > 0 else 0.0,
            "zscore_threshold": float(args.zscore_threshold),
            "cdf_tail_threshold": float(args.cdf_tail_threshold),
            "top_weights": _top_feature_weights(bridge_labels, failure_weights),
        }
        result["gate"]["truth_gate_pass"] = bool(result["truth_probe"]["b_truth_test_r2"] >= float(args.min_truth_r2))
        result["gate"]["failure_gate_pass"] = bool(np.isfinite(failure_auc) and failure_auc >= float(args.min_failure_auc))
        result["gate"]["quick_gate_pass"] = bool(result["gate"]["truth_gate_pass"] and result["gate"]["failure_gate_pass"])
    else:
        result["gate"]["truth_gate_pass"] = bool(result["truth_probe"]["b_truth_test_r2"] >= float(args.min_truth_r2))
        result["gate"]["failure_gate_pass"] = None
        result["gate"]["quick_gate_pass"] = bool(result["gate"]["truth_gate_pass"])

    output_dir = Path(args.output_dir)
    result_path = write_output(result, str(output_dir), "bridge_probe_results.json")

    lines = [
        "# 4D SBI Bridge Probe Summary",
        "",
        f"- dataset: `{config.dataset_path}`",
        f"- strategy: `{config.bridge_summary_strategy}`",
        f"- features: {bridge_summary.shape[1]}",
        f"- target_probe: `{args.target_name}`",
        f"- train/test: {train_idx.size}/{test_idx.size}",
        "",
        "## Truth Probe",
        "",
        f"- b_truth_test_r2: {result['truth_probe']['b_truth_test_r2']:.4f}",
        f"- b_truth_test_mae: {result['truth_probe']['b_truth_test_mae']:.4f}",
        f"- truth_gate_pass: {int(result['gate']['truth_gate_pass'])}",
        "",
    ]
    if "failure_probe" in result:
        lines.extend(
            [
                "## Failure Probe",
                "",
                f"- bh_failure_test_auc: {result['failure_probe']['bh_failure_test_auc']:.4f}",
                f"- n_failure_total: {result['failure_probe']['n_failure_total']}",
                f"- failure_rate_total: {result['failure_probe']['failure_rate_total']:.4f}",
                f"- n_failure_test: {result['failure_probe']['n_failure_test']}",
                f"- failure_rate_test: {result['failure_probe']['failure_rate_test']:.4f}",
                f"- failure_gate_pass: {int(result['gate']['failure_gate_pass'])}",
                f"- quick_gate_pass: {int(result['gate']['quick_gate_pass'])}",
                "",
            ]
        )
    summary_path = output_dir / "bridge_probe_summary.md"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text("\n".join(lines), encoding="utf-8")

    print(str(result_path))
    print(str(summary_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
