from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import corner
import matplotlib
import numpy as np
import torch

from pta_sbi_hgnn.sbi_4d import (
    SBI4DConfig,
    _assemble_embedding_matrix,
    _build_embedding_blocks,
    _invert_target_transform,
    load_sbi_4d_posterior_artifact,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


DEFAULT_ARTIFACT = (
    r"outputs\sbi_4d_joint_realism_wsl_16384_bal_cdf0p25_z0p01"
    r"\sbi_4d_posterior_artifact.pt"
)
DEFAULT_DATASET = (
    r"outputs\sbi_4d_joint_realism_wsl_16384_bal_cdf0p25_z0p01"
    r"\adapted_dataset\adapted_benchmark_dataset.npz"
)
DEFAULT_OUTPUT_DIR = r"outputs\posterior_corner_mainline"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot 4D posterior corner figures from a saved SBI artifact."
    )
    parser.add_argument("--artifact", default=DEFAULT_ARTIFACT, help="Path to saved SBI posterior artifact.")
    parser.add_argument("--dataset", default=DEFAULT_DATASET, help="Path to dataset used for evaluation.")
    parser.add_argument(
        "--output-dir",
        default=DEFAULT_OUTPUT_DIR,
        help="Directory where PNG/JSON outputs are written.",
    )
    parser.add_argument(
        "--sample-indices",
        default="0",
        help="Comma-separated dataset sample indices to visualize, e.g. 0,10,42.",
    )
    parser.add_argument(
        "--num-posterior-samples",
        type=int,
        default=4096,
        help="Number of posterior draws used for each corner plot.",
    )
    parser.add_argument("--device", default="cpu", help="Torch device.")
    parser.add_argument(
        "--truth-color",
        default="#d62728",
        help="Color used for truth markers and truth lines.",
    )
    parser.add_argument(
        "--posterior-color",
        default="#1f77b4",
        help="Color used for posterior contours and histograms.",
    )
    return parser.parse_args()


def _to_native(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _to_native(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_native(item) for item in value]
    return value


def _parse_sample_indices(raw_value: str) -> list[int]:
    indices: list[int] = []
    for item in raw_value.split(","):
        token = item.strip()
        if not token:
            continue
        indices.append(int(token))
    if not indices:
        raise ValueError("Expected at least one sample index.")
    return indices


def _build_embeddings_from_artifact(
    artifact_path: str | Path,
    dataset_path: str | Path,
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
        dataset_adapter_kind=(
            str(metadata["dataset_adapter_kind"]) if metadata["dataset_adapter_kind"] is not None else None
        ),
        global_feature_fields=tuple(str(item) for item in metadata["global_feature_fields"]),
        angular_conditioning_feature_fields=tuple(
            str(item) for item in metadata.get("angular_conditioning_feature_fields", ["systematics_observable_features", "cadence_summary"])
        ),
        systematics_feature_field=(
            str(metadata["systematics_feature_field"]) if metadata["systematics_feature_field"] is not None else None
        ),
        auxiliary_bridge_feature_field=(
            str(metadata["auxiliary_bridge_feature_field"]) if metadata.get("auxiliary_bridge_feature_field") is not None else None
        ),
        bridge_summary_strategy=str(metadata["bridge_summary_strategy"]),
        embedding_strategy=str(metadata["embedding_strategy"]),
        seed=int(artifact["training_metadata"].get("seed", 2026)),
        device=device,
    )
    base_embeddings, targets, component_groups, conditional_summary, systematics_summary, bridge_summary, auxiliary_bridge_summary, _ = (
        _build_embedding_blocks(config)
    )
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
    return artifact, embeddings, targets


def _draw_posterior_samples(
    artifact: dict[str, Any],
    embeddings: np.ndarray,
    targets: np.ndarray,
    *,
    sample_index: int,
    num_posterior_samples: int,
    device: str,
) -> dict[str, Any]:
    posterior = artifact["posterior"]
    target_transform = artifact["target_transform"]
    x_o = torch.as_tensor(embeddings[sample_index], dtype=torch.float32, device=torch.device(device))
    posterior_samples = posterior.sample((num_posterior_samples,), x=x_o)
    sample_array = _invert_target_transform(
        posterior_samples.detach().cpu().numpy(),
        target_transform,
    )
    truth = np.asarray(targets[sample_index], dtype=float)
    posterior_mean = np.mean(sample_array, axis=0)
    posterior_std = np.std(sample_array, axis=0)
    posterior_std_safe = np.where(posterior_std > 0.0, posterior_std, np.nan)
    z_score = (truth - posterior_mean) / posterior_std_safe
    cdf_at_truth = np.mean(sample_array <= truth[None, :], axis=0)
    return {
        "samples": sample_array,
        "truth": truth,
        "posterior_mean": posterior_mean,
        "posterior_std": posterior_std,
        "z_score": z_score,
        "cdf_at_truth": cdf_at_truth,
    }


def _save_corner_plot(
    *,
    sample_index: int,
    target_names: tuple[str, ...],
    diagnostics: dict[str, Any],
    output_path: Path,
    truth_color: str,
    posterior_color: str,
    num_posterior_samples: int,
) -> None:
    sample_array = np.asarray(diagnostics["samples"], dtype=float)
    truth = np.asarray(diagnostics["truth"], dtype=float)
    posterior_mean = np.asarray(diagnostics["posterior_mean"], dtype=float)

    figure = corner.corner(
        sample_array,
        labels=list(target_names),
        truths=truth,
        truth_color=truth_color,
        color=posterior_color,
        levels=(0.68, 0.9, 0.95),
        quantiles=(0.16, 0.5, 0.84),
        show_titles=True,
        title_fmt=".3e",
        smooth=1.0,
        smooth1d=1.0,
        plot_datapoints=False,
        fill_contours=True,
    )
    figure.suptitle(
        f"Posterior corner: sample {sample_index} | draws={num_posterior_samples}",
        fontsize=13,
        y=0.995,
    )
    figure.subplots_adjust(top=0.93)

    ndim = len(target_names)
    axes = np.asarray(figure.axes).reshape((ndim, ndim))
    for diagonal_index in range(ndim):
        axis = axes[diagonal_index, diagonal_index]
        axis.axvline(posterior_mean[diagonal_index], color="black", linestyle="--", linewidth=1.0)
    for row in range(1, ndim):
        for col in range(row):
            axis = axes[row, col]
            axis.plot(
                posterior_mean[col],
                posterior_mean[row],
                marker="s",
                markersize=4.0,
                color="black",
            )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    args = _parse_args()
    artifact_path = Path(args.artifact)
    dataset_path = Path(args.dataset)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    sample_indices = _parse_sample_indices(args.sample_indices)
    artifact, embeddings, targets = _build_embeddings_from_artifact(
        artifact_path,
        dataset_path,
        device=args.device,
    )
    target_names = tuple(str(item) for item in artifact["training_metadata"]["artifact_metadata"]["target_names"])

    run_summary: list[dict[str, Any]] = []
    for sample_index in sample_indices:
        if sample_index < 0 or sample_index >= embeddings.shape[0]:
            raise IndexError(
                f"sample_index={sample_index} is out of range for dataset with {embeddings.shape[0]} samples."
            )
        diagnostics = _draw_posterior_samples(
            artifact,
            embeddings,
            targets,
            sample_index=sample_index,
            num_posterior_samples=args.num_posterior_samples,
            device=args.device,
        )
        stem = f"posterior_corner_sample_{sample_index:03d}"
        png_path = output_dir / f"{stem}.png"
        json_path = output_dir / f"{stem}.json"
        _save_corner_plot(
            sample_index=sample_index,
            target_names=target_names,
            diagnostics=diagnostics,
            output_path=png_path,
            truth_color=args.truth_color,
            posterior_color=args.posterior_color,
            num_posterior_samples=args.num_posterior_samples,
        )

        summary_payload = {
            "artifact_path": str(artifact_path),
            "dataset_path": str(dataset_path),
            "output_path": str(png_path),
            "sample_index": int(sample_index),
            "num_posterior_samples": int(args.num_posterior_samples),
            "target_names": list(target_names),
            "truth": diagnostics["truth"],
            "posterior_mean": diagnostics["posterior_mean"],
            "posterior_std": diagnostics["posterior_std"],
            "z_score": diagnostics["z_score"],
            "cdf_at_truth": diagnostics["cdf_at_truth"],
        }
        json_path.write_text(json.dumps(_to_native(summary_payload), indent=2), encoding="utf-8")
        run_summary.append(summary_payload)
        print(str(png_path))
        print(str(json_path))

    aggregate_payload = {
        "artifact_path": str(artifact_path),
        "dataset_path": str(dataset_path),
        "sample_indices": sample_indices,
        "num_posterior_samples": int(args.num_posterior_samples),
        "target_names": list(target_names),
        "samples": [_to_native(item) for item in run_summary],
    }
    aggregate_json_path = output_dir / "posterior_corner_batch_summary.json"
    aggregate_json_path.write_text(json.dumps(aggregate_payload, indent=2), encoding="utf-8")

    lines = [
        "# Posterior Corner Batch Summary",
        "",
        f"Artifact: `{artifact_path}`",
        f"Dataset: `{dataset_path}`",
        f"Draws per sample: {args.num_posterior_samples}",
        "",
    ]
    for item in run_summary:
        lines.append(f"## sample {item['sample_index']}")
        lines.append("")
        for target_name, truth, mean, std, z_score, cdf in zip(
            item["target_names"],
            item["truth"],
            item["posterior_mean"],
            item["posterior_std"],
            item["z_score"],
            item["cdf_at_truth"],
            strict=True,
        ):
            lines.append(
                f"- {target_name}: truth={truth:.6e}, mean={mean:.6e}, std={std:.6e}, z={z_score:.3f}, cdf={cdf:.3f}"
            )
        lines.append("")
    aggregate_md_path = output_dir / "posterior_corner_batch_summary.md"
    aggregate_md_path.write_text("\n".join(lines), encoding="utf-8")
    print(str(aggregate_json_path))
    print(str(aggregate_md_path))


if __name__ == "__main__":
    main()
