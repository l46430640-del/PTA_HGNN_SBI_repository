from __future__ import annotations

import argparse
import io
import json
from dataclasses import dataclass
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

from pta_sbi_hgnn.plot_style import apply_paper_style, color_for, save_figure


DEFAULT_ARTIFACT = r"outputs\sbi_reduced_astrophysical_mainline\sbi_reduced_posterior_artifact.pt"
DEFAULT_DATASET = r"outputs\residual_v1_realism_wsl_test_256\residual_v1_pilot_dataset.npz"
DEFAULT_EXT_RESULTS = r"outputs\sbi_reduced_external_test_wsl_256_mainline\external_test_results.json"
DEFAULT_OUTPUT_DIR = r"outputs\representative_joint_posterior_20260423"
apply_paper_style()


@dataclass(frozen=True)
class RegimeSpec:
    label: str
    headline: str
    description: str
    beta_quantile: float
    phi_quantile: float
    m_eff_quantile: float


REGIME_SPECS: tuple[RegimeSpec, ...] = (
    RegimeSpec(
        label="low_beta_low_mass",
        headline="Low-beta / low-mass-loading regime",
        description=(
            "Flatter spectral-tilt direction with reduced mass-side loading; "
            "used to visualize the low-loading edge of the current recoverable manifold."
        ),
        beta_quantile=0.25,
        phi_quantile=0.50,
        m_eff_quantile=0.25,
    ),
    RegimeSpec(
        label="high_phi_anchor",
        headline="High-normalization anchor regime",
        description=(
            "Elevated normalization at otherwise central beta and mass-side loading; "
            "used to show the conditional but interpretable phi_star direction."
        ),
        beta_quantile=0.50,
        phi_quantile=0.75,
        m_eff_quantile=0.50,
    ),
    RegimeSpec(
        label="high_beta_high_mass",
        headline="High-beta / high-mass-loading regime",
        description=(
            "Steeper spectral-tilt direction with enhanced high-mass-end loading; "
            "used to visualize the upper edge of the current recoverable manifold."
        ),
        beta_quantile=0.75,
        phi_quantile=0.50,
        m_eff_quantile=0.75,
    ),
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a representative joint-posterior figure for the reduced benchmark headline targets."
    )
    parser.add_argument("--artifact", default=DEFAULT_ARTIFACT, help="Reduced SBI posterior artifact.")
    parser.add_argument("--dataset", default=DEFAULT_DATASET, help="External-test dataset path.")
    parser.add_argument("--ext-results", default=DEFAULT_EXT_RESULTS, help="Reduced external-test results JSON.")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR, help="Output directory.")
    parser.add_argument("--device", default="cpu", help="Torch device.")
    parser.add_argument(
        "--num-posterior-samples",
        type=int,
        default=4096,
        help="Number of posterior draws per representative sample.",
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


def _load_ext_results(path: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    examples = payload["posterior_examples"]
    truth = np.asarray(examples["truth"], dtype=float)
    posterior_mean = np.asarray(examples["posterior_mean"], dtype=float)
    posterior_std = np.asarray(examples["posterior_std"], dtype=float)
    return truth, posterior_mean, posterior_std


def _choose_unique_index(
    normalized_distances: np.ndarray,
    used_indices: set[int],
) -> int:
    for candidate in np.argsort(normalized_distances):
        if int(candidate) not in used_indices:
            return int(candidate)
    raise RuntimeError("Unable to select a unique representative sample.")


def select_representative_regimes(
    truth_targets: np.ndarray,
    *,
    sample_ids: np.ndarray | None = None,
    sample_notes: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    if truth_targets.ndim != 2 or truth_targets.shape[1] != 3:
        raise ValueError("Expected truth_targets with shape (n_samples, 3).")
    scale = np.std(truth_targets, axis=0)
    scale = np.where(scale > 0.0, scale, 1.0)
    used_indices: set[int] = set()
    selections: list[dict[str, Any]] = []
    for spec in REGIME_SPECS:
        target = np.array(
            [
                np.quantile(truth_targets[:, 0], spec.beta_quantile),
                np.quantile(truth_targets[:, 1], spec.phi_quantile),
                np.quantile(truth_targets[:, 2], spec.m_eff_quantile),
            ],
            dtype=float,
        )
        distance = np.sum(((truth_targets - target[None, :]) / scale[None, :]) ** 2, axis=1)
        sample_index = _choose_unique_index(distance, used_indices)
        used_indices.add(sample_index)
        selection = {
            "label": spec.label,
            "headline": spec.headline,
            "description": spec.description,
            "sample_index": sample_index,
            "target_quantile_point": target,
            "distance_to_quantile_point": float(distance[sample_index] ** 0.5),
            "truth": np.asarray(truth_targets[sample_index], dtype=float),
        }
        if sample_ids is not None:
            selection["sample_id"] = str(sample_ids[sample_index])
        if sample_notes is not None:
            selection["sample_note"] = str(sample_notes[sample_index])
        selections.append(selection)
    return selections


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
            str(item)
            for item in metadata.get(
                "angular_conditioning_feature_fields",
                ["systematics_observable_features", "cadence_summary"],
            )
        ),
        systematics_feature_field=(
            str(metadata["systematics_feature_field"]) if metadata["systematics_feature_field"] is not None else None
        ),
        auxiliary_bridge_feature_field=(
            str(metadata["auxiliary_bridge_feature_field"])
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
    sample_array = _invert_target_transform(posterior_samples.detach().cpu().numpy(), target_transform)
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


def _corner_image_bytes(
    *,
    regime_label: str,
    target_names: tuple[str, ...],
    diagnostics: dict[str, Any],
) -> io.BytesIO:
    sample_array = np.asarray(diagnostics["samples"], dtype=float)
    truth = np.asarray(diagnostics["truth"], dtype=float)
    posterior_mean = np.asarray(diagnostics["posterior_mean"], dtype=float)
    figure = corner.corner(
        sample_array,
        labels=list(target_names),
        truths=truth,
        truth_color=color_for("external"),
        color=color_for("effective"),
        levels=(0.68, 0.9, 0.95),
        quantiles=(0.16, 0.5, 0.84),
        show_titles=True,
        title_fmt=".3e",
        smooth=1.0,
        smooth1d=1.0,
        plot_datapoints=False,
        fill_contours=True,
        label_kwargs={"fontsize": 8.0},
        title_kwargs={"fontsize": 7.4},
        hist_kwargs={"linewidth": 1.0},
        contour_kwargs={"linewidths": 0.85},
    )
    ndim = len(target_names)
    axes = np.asarray(figure.axes).reshape((ndim, ndim))
    for diagonal_index in range(ndim):
        axis = axes[diagonal_index, diagonal_index]
        axis.axvline(posterior_mean[diagonal_index], color="black", linestyle=(0, (3.0, 2.0)), linewidth=0.85)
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
    figure.suptitle(regime_label, fontsize=9.6, y=0.995)
    figure.subplots_adjust(top=0.92)
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=260, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    buffer.seek(0)
    return buffer


def _build_composite_figure(
    selections: list[dict[str, Any]],
    *,
    target_names: tuple[str, ...],
    output_path: Path,
) -> None:
    buffers = [
        _corner_image_bytes(
            regime_label=str(selection["headline"]),
            target_names=target_names,
            diagnostics=selection["diagnostics"],
        )
        for selection in selections
    ]
    images = [plt.imread(buffer) for buffer in buffers]
    figure, axes = plt.subplots(1, len(images), figsize=(5.2 * len(images), 5.2))
    if len(images) == 1:
        axes = [axes]
    for axis, image, selection in zip(axes, images, selections, strict=True):
        axis.imshow(image)
        axis.axis("off")
        truth = np.asarray(selection["truth"], dtype=float)
        axis.set_title(
            (
                f"{selection['headline']}\n"
                f"$\\beta={truth[0]:.3f}$, "
                f"$\\phi_\\star={truth[1]:.1f}$, "
                f"$m_\\mathrm{{eff}}={truth[2]:.3f}$"
            ),
            pad=10.0,
        )
    figure.suptitle(
        "Representative joint posteriors across the reduced astrophysical benchmark manifold",
        y=0.98,
    )
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    save_figure(figure, output_path)


def _write_summary(
    *,
    output_path: Path,
    selections: list[dict[str, Any]],
) -> None:
    lines = [
        "# Representative Joint Posterior Summary",
        "",
        "这组代表性 posterior 不是按“最好/最坏样本”筛选，而是按 reduced headline manifold 中的 3 个物理 regime 自动选取：",
        "",
        "1. `low_beta_low_mass`: 低谱形倾斜、低质量端 loading。",
        "2. `high_phi_anchor`: 更高总体归一化、其余方向接近中心。",
        "3. `high_beta_high_mass`: 更强谱形倾斜、同时具有更高质量端 loading。",
        "",
        "它们共同服务于正文中的物理叙事：`beta` 控制演化/谱形方向，`phi_star` 保持总体归一化方向，而 `m_eff` 在联合后验中承担质量端 headline quantity 的角色。",
        "",
        "## Selected Regimes",
        "",
    ]
    for selection in selections:
        truth = np.asarray(selection["truth"], dtype=float)
        posterior_mean = np.asarray(selection["diagnostics"]["posterior_mean"], dtype=float)
        posterior_std = np.asarray(selection["diagnostics"]["posterior_std"], dtype=float)
        cdf = np.asarray(selection["diagnostics"]["cdf_at_truth"], dtype=float)
        lines.extend(
            [
                f"### {selection['headline']}",
                "",
                f"- sample_index: `{selection['sample_index']}`",
                f"- sample_id: `{selection.get('sample_id', 'n/a')}`",
                f"- regime_note: {selection['description']}",
                f"- truth: `beta={truth[0]:.4f}`, `phi_star={truth[1]:.3f}`, `m_eff={truth[2]:.4f}`",
                f"- posterior_mean: `beta={posterior_mean[0]:.4f}`, `phi_star={posterior_mean[1]:.3f}`, `m_eff={posterior_mean[2]:.4f}`",
                f"- posterior_std: `beta={posterior_std[0]:.4f}`, `phi_star={posterior_std[1]:.3f}`, `m_eff={posterior_std[2]:.4f}`",
                f"- cdf_at_truth: `beta={cdf[0]:.3f}`, `phi_star={cdf[1]:.3f}`, `m_eff={cdf[2]:.3f}`",
                "",
            ]
        )
    lines.extend(
        [
            "## Physical Reading",
            "",
            "- 低 `beta` / 低 `m_eff` 样本展示了当前 manifold 的低-loading 端：`beta` 与 `m_eff` 后验都可解释，但质量端不再表现为 raw `M_BH_max` 单轴。",
            "- 高 `phi_star` anchor 样本展示了总体归一化方向仍可被单独读出，但它在联合后验中与 mass-side 方向保持有限耦合，这正是 `phi_star` 的条件性 recoverability。",
            "- 高 `beta` / 高 `m_eff` 样本则展示了谱形更陡、质量端贡献更强的端点，表明 `m_eff` 确实承载了质量端 headline quantity 的角色。",
        ]
    )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = _parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    ext_truth, _, _ = _load_ext_results(args.ext_results)
    dataset_payload = np.load(args.dataset, allow_pickle=True)
    sample_ids = dataset_payload["sample_ids"]
    sample_notes = dataset_payload["sample_notes"]
    selections = select_representative_regimes(
        ext_truth,
        sample_ids=sample_ids,
        sample_notes=sample_notes,
    )

    artifact, embeddings, targets = _build_embeddings_from_artifact(
        args.artifact,
        args.dataset,
        device=args.device,
    )
    target_names = tuple(str(item) for item in artifact["training_metadata"]["artifact_metadata"]["target_names"])
    for selection in selections:
        diagnostics = _draw_posterior_samples(
            artifact,
            embeddings,
            targets,
            sample_index=int(selection["sample_index"]),
            num_posterior_samples=args.num_posterior_samples,
            device=args.device,
        )
        selection["diagnostics"] = diagnostics

    figure_path = output_dir / "figure_representative_joint_posterior.png"
    summary_path = output_dir / "representative_joint_posterior_summary.md"
    results_path = output_dir / "representative_joint_posterior_results.json"
    _build_composite_figure(selections, target_names=target_names, output_path=figure_path)
    _write_summary(output_path=summary_path, selections=selections)
    results_payload = {
        "artifact_path": str(args.artifact),
        "dataset_path": str(args.dataset),
        "ext_results_path": str(args.ext_results),
        "target_names": list(target_names),
        "selection_strategy": "quantile_anchor_regimes_v1",
        "selections": _to_native(selections),
    }
    results_path.write_text(json.dumps(results_payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
