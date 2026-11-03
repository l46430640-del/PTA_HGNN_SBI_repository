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

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .effective_posterior_analysis import (
    DEFAULT_ARTIFACT_PATH,
    DEFAULT_EXTERNAL_DATASET_PATH,
    as_serializable,
    sample_effective_posterior_for_indices,
)
from .effective_target_directions import target_display_name
from .plot_style import apply_paper_style, color_for, save_figure


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = ROOT / "outputs" / "representative_joint_posterior_phi_eff_20260423"
DEFAULT_EFFECTIVE_RESULTS = ROOT / "outputs" / "reduced_recovered_vs_truth_phi_eff_20260423" / "reduced_recovered_vs_truth_results.json"
apply_paper_style()


@dataclass(frozen=True)
class RegimeSpec:
    label: str
    headline: str
    description: str
    beta_quantile: float
    phi_eff_quantile: float
    m_eff_quantile: float


REGIME_SPECS: tuple[RegimeSpec, ...] = (
    RegimeSpec(
        label="low_beta_low_phi_eff",
        headline="Low-beta / low-phi_eff regime",
        description="Lower spectral tilt with weak compensated normalization and weak mass-side loading.",
        beta_quantile=0.25,
        phi_eff_quantile=0.25,
        m_eff_quantile=0.25,
    ),
    RegimeSpec(
        label="central_normalization_anchor",
        headline="Central-normalization anchor regime",
        description="Near-central compensated normalization with central beta and mass-side loading.",
        beta_quantile=0.50,
        phi_eff_quantile=0.50,
        m_eff_quantile=0.50,
    ),
    RegimeSpec(
        label="high_beta_high_mass",
        headline="High-beta / high-mass-loading regime",
        description="Steeper spectral tilt with enhanced mass-side loading and central compensated normalization.",
        beta_quantile=0.75,
        phi_eff_quantile=0.50,
        m_eff_quantile=0.75,
    ),
)


def _load_truth_and_ids(results_path: Path, dataset_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    payload = json.loads(results_path.read_text(encoding="utf-8"))
    truth = np.asarray(payload["external"]["truth"], dtype=float)
    z_score = np.asarray(payload["external"]["z_score"], dtype=float)
    dataset = np.load(dataset_path, allow_pickle=True)
    return truth, z_score, np.asarray(dataset["sample_ids"]), np.asarray(dataset["sample_notes"])


def _choose_unique_index(distances: np.ndarray, used_indices: set[int]) -> int:
    for index in np.argsort(distances):
        if int(index) not in used_indices:
            return int(index)
    raise RuntimeError("Unable to select a unique representative regime.")


def select_representative_regimes(
    truth_targets: np.ndarray,
    *,
    z_score: np.ndarray,
    sample_ids: np.ndarray,
    sample_notes: np.ndarray,
) -> list[dict[str, Any]]:
    scale = np.std(truth_targets, axis=0)
    scale = np.where(scale > 0.0, scale, 1.0)
    used_indices: set[int] = set()
    selections: list[dict[str, Any]] = []
    for spec in REGIME_SPECS:
        target = np.array(
            [
                np.quantile(truth_targets[:, 0], spec.beta_quantile),
                np.quantile(truth_targets[:, 1], spec.phi_eff_quantile),
                np.quantile(truth_targets[:, 2], spec.m_eff_quantile),
            ],
            dtype=float,
        )
        distance = np.sum(((truth_targets - target[None, :]) / scale[None, :]) ** 2, axis=1)
        ranking = np.argsort(distance)
        sample_index = None
        for candidate_count in (24, 48, len(ranking)):
            shortlist = [int(idx) for idx in ranking[:candidate_count] if int(idx) not in used_indices]
            if not shortlist:
                continue
            best = min(shortlist, key=lambda idx: float(np.sum(np.abs(z_score[idx]))))
            sample_index = int(best)
            break
        if sample_index is None:
            sample_index = _choose_unique_index(distance, used_indices)
        used_indices.add(sample_index)
        selections.append(
            {
                "label": spec.label,
                "headline": spec.headline,
                "description": spec.description,
                "sample_index": sample_index,
                "sample_id": str(sample_ids[sample_index]),
                "sample_note": str(sample_notes[sample_index]),
                "truth": truth_targets[sample_index],
                "distance_to_quantile_point": float(distance[sample_index] ** 0.5),
            }
        )
    return selections


def _corner_image_bytes(*, diagnostics: dict[str, Any]) -> io.BytesIO:
    target_names = ("beta", "phi_eff", "m_eff")
    sample_array = np.asarray(diagnostics["samples"], dtype=float)
    truth = np.asarray(diagnostics["truth"], dtype=float)
    posterior_mean = np.asarray(diagnostics["posterior_mean"], dtype=float)
    figure = corner.corner(
        sample_array,
        labels=[target_display_name(name) for name in target_names],
        truths=truth,
        truth_color=color_for("external"),
        color=color_for("effective"),
        levels=(0.68, 0.9, 0.95),
        quantiles=(0.16, 0.5, 0.84),
        show_titles=True,
        title_fmt=".3f",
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
            axis.plot(posterior_mean[col], posterior_mean[row], marker="s", markersize=4.0, color="black")
    figure.subplots_adjust(top=0.97, left=0.10, bottom=0.10)
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=260, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    buffer.seek(0)
    return buffer


def _build_composite_figure(selections: list[dict[str, Any]], *, output_path: Path) -> None:
    buffers = [_corner_image_bytes(diagnostics=sel["diagnostics"]) for sel in selections]
    images = [plt.imread(buffer) for buffer in buffers]
    fig = plt.figure(figsize=(12.6, 4.95), constrained_layout=True)
    grid = fig.add_gridspec(2, len(images), height_ratios=(0.18, 1.0), hspace=0.02)
    for index, (image, selection) in enumerate(zip(images, selections, strict=True), start=1):
        text_axis = fig.add_subplot(grid[0, index - 1])
        text_axis.axis("off")
        truth = np.asarray(selection["truth"], dtype=float)
        text_axis.text(
            0.5,
            0.72,
            f"R{index}: {selection['headline']}",
            ha="center",
            va="center",
            fontsize=7.4,
        )
        text_axis.text(
            0.5,
            0.25,
            (
                f"$\\beta={truth[0]:.3f}$, "
                f"$\\phi_\\mathrm{{eff}}={truth[1]:.3f}$, "
                f"$m_\\mathrm{{eff}}={truth[2]:.3f}$"
            ),
            ha="center",
            va="center",
            fontsize=6.8,
            color="0.25",
        )
        axis = fig.add_subplot(grid[1, index - 1])
        axis.imshow(image)
        axis.axis("off")
    fig.suptitle("Representative joint posteriors across the effective reduced astrophysical manifold", y=1.02)
    save_figure(fig, output_path)


def _write_summary(output_path: Path, selections: list[dict[str, Any]]) -> None:
    lines = [
        "# Representative Joint Posterior Summary",
        "",
        "This figure now uses the effective reduced target set `beta + phi_eff + m_eff`.",
        "",
        "## Main Reading",
        "",
        "1. `beta` remains the cleanest evolution-side direction.",
        "2. `phi_eff` captures the normalization-side role after subtracting the component co-varying with `beta`.",
        "3. `m_eff` carries the mass-side loading role.",
        "",
        "## Selected Regimes",
        "",
    ]
    for selection in selections:
        truth = np.asarray(selection["truth"], dtype=float)
        z_score = np.asarray(selection["diagnostics"]["z_score"], dtype=float)
        lines.extend(
            [
                f"### {selection['headline']}",
                "",
                f"- sample_index: `{selection['sample_index']}`",
                f"- sample_id: `{selection['sample_id']}`",
                f"- truth: `beta={truth[0]:.4f}`, `phi_eff={truth[1]:.4f}`, `m_eff={truth[2]:.4f}`",
                f"- z_score: `beta={z_score[0]:.3f}`, `phi_eff={z_score[1]:.3f}`, `m_eff={z_score[2]:.3f}`",
                "",
            ]
        )
    output_path.write_text("\n".join(lines), encoding="utf-8")


def generate_effective_joint_posterior_package(
    *,
    artifact_path: Path = DEFAULT_ARTIFACT_PATH,
    dataset_path: Path = DEFAULT_EXTERNAL_DATASET_PATH,
    results_path: Path = DEFAULT_EFFECTIVE_RESULTS,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    device: str = "cpu",
    num_posterior_samples: int = 4096,
) -> list[dict[str, Any]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    truth, z_score, sample_ids, sample_notes = _load_truth_and_ids(results_path, dataset_path)
    selections = select_representative_regimes(truth, z_score=z_score, sample_ids=sample_ids, sample_notes=sample_notes)
    diagnostics = sample_effective_posterior_for_indices(
        [int(selection["sample_index"]) for selection in selections],
        artifact_path=artifact_path,
        dataset_path=dataset_path,
        device=device,
        num_posterior_samples=num_posterior_samples,
    )
    diagnostics_lookup = {entry["sample_index"]: entry for entry in diagnostics}
    for selection in selections:
        selection["diagnostics"] = diagnostics_lookup[int(selection["sample_index"])]
    figure_path = output_dir / "figure_representative_joint_posterior.png"
    results_path_out = output_dir / "representative_joint_posterior_results.json"
    summary_path = output_dir / "representative_joint_posterior_summary.md"
    _build_composite_figure(selections, output_path=figure_path)
    _write_summary(summary_path, selections)
    results_path_out.write_text(
        json.dumps({"selections": as_serializable(selections)}, indent=2),
        encoding="utf-8",
    )
    return selections


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the representative joint posterior figure for the effective reduced targets.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--num-posterior-samples", type=int, default=4096)
    args = parser.parse_args()
    generate_effective_joint_posterior_package(
        output_dir=args.output_dir,
        device=args.device,
        num_posterior_samples=args.num_posterior_samples,
    )


if __name__ == "__main__":
    main()
