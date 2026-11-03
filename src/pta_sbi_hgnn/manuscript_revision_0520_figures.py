from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from .plot_style import (
    GREEN,
    LIGHT_GRAY,
    ORANGE,
    SKY,
    VERMILLION,
    add_panel_labels,
    apply_paper_style,
    color_for,
    save_figure,
    style_axis,
)


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TIME_SCALING_PATH = ROOT / "outputs" / "future_pta_time_scaling_20260424" / "future_pta_time_scaling_results.json"
DEFAULT_OUTPUT_DIR = ROOT / "outputs" / "manuscript_revision_0520"
apply_paper_style()


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _box(
    axis: plt.Axes,
    xy: tuple[float, float],
    width: float,
    height: float,
    title: str,
    lines: list[str],
    *,
    facecolor: str,
) -> None:
    patch = FancyBboxPatch(
        xy,
        width,
        height,
        boxstyle="round,pad=0.018,rounding_size=0.018",
        linewidth=0.75,
        edgecolor="#4B5563",
        facecolor=facecolor,
    )
    axis.add_patch(patch)
    x, y = xy
    axis.text(x + 0.025, y + height - 0.055, title, ha="left", va="top", fontsize=9.0, weight="bold")
    axis.text(x + 0.025, y + height - 0.145, "\n".join(lines), ha="left", va="top", fontsize=7.45, linespacing=1.22)


def _arrow(axis: plt.Axes, start: tuple[float, float], end: tuple[float, float]) -> None:
    arrow = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>",
        mutation_scale=11.0,
        linewidth=1.0,
        color="#4B5563",
        shrinkA=6,
        shrinkB=6,
    )
    axis.add_patch(arrow)


def _plot_forward_map(output_path: Path) -> None:
    fig, axis = plt.subplots(figsize=(7.2, 3.6), constrained_layout=True)
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 0.86)
    axis.axis("off")

    _box(
        axis,
        (0.035, 0.36),
        0.25,
        0.38,
        "Population physics",
        [
            r"$\beta$: residence / spectral tilt",
            r"$\phi_\star$: source-count scale",
            r"$M_{\rm BH,max}$: high-mass tail",
            r"$b_{\rm BH}$: angular modulation",
        ],
        facecolor="#EAF4FB",
    )
    _box(
        axis,
        (0.375, 0.36),
        0.25,
        0.38,
        "PTA-like summaries",
        [
            "binned strain moments",
            "finite-source dominance",
            "pair response and residuals",
            "posterior geometry",
        ],
        facecolor="#F3F4F6",
    )
    _box(
        axis,
        (0.715, 0.36),
        0.25,
        0.38,
        "Information ordering",
        [
            r"clearest: $\beta$, $m_{\rm eff}$",
            r"retained: $\phi_{\rm eff}$",
            r"conditional raw axes",
            "future angular frontier",
        ],
        facecolor="#EAF7F1",
    )
    _arrow(axis, (0.285, 0.55), (0.375, 0.55))
    _arrow(axis, (0.625, 0.55), (0.715, 0.55))

    axis.text(
        0.50,
        0.16,
        "Simulated PTA-like observations from the adopted forward-model family are used to identify the first astrophysical directions that become constrained.",
        ha="center",
        va="center",
        fontsize=8.0,
        color="#374151",
        wrap=True,
    )
    axis.text(
        0.50,
        0.045,
        r"$\Theta_{\rm eff}=(\beta,\ \phi_{\rm eff},\ m_{\rm eff})$",
        ha="center",
        va="center",
        fontsize=10.0,
        weight="bold",
    )
    save_figure(fig, output_path)


def _plot_coordinate_geometry(output_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), constrained_layout=True)
    ax_phi, ax_mass = axes

    for axis in axes:
        axis.axhline(0, color="#9CA3AF", linewidth=0.8)
        axis.axvline(0, color="#9CA3AF", linewidth=0.8)
        axis.set_xlim(-1.15, 1.15)
        axis.set_ylim(-1.15, 1.15)
        axis.set_aspect("equal", adjustable="box")
        style_axis(axis, grid=True)

    ax_phi.set_title(r"Normalization-side coordinate")
    ax_phi.set_xlabel(r"$z(\phi_\star)$")
    ax_phi.set_ylabel(r"$z(\beta)$")
    ax_phi.arrow(0, 0, 0.707, -0.707, width=0.018, head_width=0.08, head_length=0.09, color=color_for("phi_eff"), length_includes_head=True)
    ax_phi.text(0.34, -0.50, r"$\phi_{\rm eff}$", color=color_for("phi_eff"), fontsize=9.5, weight="bold")
    ax_phi.plot([0, 1.0], [0, -1.0], linestyle=(0, (3, 2)), color=color_for("phi_eff"), linewidth=0.9)
    ax_phi.text(
        -1.05,
        0.95,
        "retained beta-compensated\nnormalization coordinate",
        ha="left",
        va="top",
        fontsize=7.3,
        color="#374151",
    )

    ax_mass.set_title(r"Mass-side coordinate")
    ax_mass.set_xlabel(r"$z(\phi_\star)$")
    ax_mass.set_ylabel(r"$z(\log_{10}M_{\rm BH,max})$")
    ax_mass.arrow(0, 0, 0.181, 0.983, width=0.018, head_width=0.08, head_length=0.09, color=color_for("m_eff"), length_includes_head=True)
    ax_mass.text(0.23, 0.70, r"$m_{\rm eff}$", color=color_for("m_eff"), fontsize=9.5, weight="bold")
    ax_mass.plot([0, 0.181], [0, 0.983], linestyle=(0, (3, 2)), color=color_for("m_eff"), linewidth=0.9)
    ax_mass.text(
        -1.05,
        0.95,
        "strong mass-side\nprecision-axis alignment",
        ha="left",
        va="top",
        fontsize=7.3,
        color="#374151",
    )

    add_panel_labels(axes)
    save_figure(fig, output_path)


def _plot_width_rescaling(payload: dict[str, Any], output_path: Path) -> None:
    times = [15.0, 20.0, 25.0]
    time_keys = ["15yr", "20yr", "25yr"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), constrained_layout=True)

    for item in payload["effective_width_trajectory"]:
        values = [float(item["width_by_time"][key]) for key in time_keys]
        axes[0].plot(times, values, marker="o", label=item["display"], color=color_for(item["name"]))
    axes[0].set_title("Posterior-width rescaling")
    axes[0].set_xlabel("assumed observing span [yr]")
    axes[0].set_ylabel("median posterior width")
    style_axis(axes[0])
    axes[0].legend(frameon=False)

    pair_items = payload["pairwise_distinguishability_trajectory"]
    color_map = {
        ("beta", "m_eff"): GREEN,
        ("phi_eff", "m_eff"): ORANGE,
        ("beta", "phi_eff"): SKY,
    }
    for item in pair_items:
        pair = tuple(item["pair"])
        values = [float(item["fractions_by_time"][key]["distinguishable"]) for key in time_keys]
        axes[1].plot(times, values, marker="s", label=item["display"], color=color_map.get(pair, VERMILLION))
    axes[1].set_title("Local separation diagnostic")
    axes[1].set_xlabel("assumed observing span [yr]")
    axes[1].set_ylabel("fraction above local threshold")
    axes[1].set_ylim(0.0, 0.62)
    style_axis(axes[1])
    axes[1].legend(frameon=False, fontsize=7.1)

    fig.text(
        0.5,
        -0.015,
        "Fixed-summary exercise: widths are rescaled as sqrt(15 yr / T) without retraining or changing the PTA data model.",
        ha="center",
        va="top",
        fontsize=7.4,
        color="#374151",
    )
    add_panel_labels(axes)
    save_figure(fig, output_path)


def generate_revision_figures(
    *,
    time_scaling_path: Path = DEFAULT_TIME_SCALING_PATH,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = _load_json(time_scaling_path)
    paths = {
        "figure1": str(output_dir / "figure1_physical_forward_map.png"),
        "figure3": str(output_dir / "figure3_effective_coordinate_geometry.png"),
        "width_rescaling": str(output_dir / "figure_fixed_summary_width_rescaling.png"),
    }
    _plot_forward_map(Path(paths["figure1"]))
    _plot_coordinate_geometry(Path(paths["figure3"]))
    _plot_width_rescaling(payload, Path(paths["width_rescaling"]))
    return paths


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate paper-facing figures for the 2026-05-20 manuscript revision.")
    parser.add_argument("--time-scaling-path", type=Path, default=DEFAULT_TIME_SCALING_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    paths = generate_revision_figures(time_scaling_path=args.time_scaling_path, output_dir=args.output_dir)
    print(json.dumps(paths, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
