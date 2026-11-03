from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .effective_target_directions import target_display_name
from .plot_style import CLASS_COLORS, add_panel_labels, apply_paper_style, color_for, save_figure, style_axis


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_HIERARCHY_PATH = (
    ROOT / "outputs" / "effective_manifold_hierarchy_20260424" / "effective_manifold_hierarchy_results.json"
)
DEFAULT_OUTPUT_DIR = ROOT / "outputs" / "future_pta_unlock_sequence_20260424"
apply_paper_style()


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _score_headline_targets(hierarchy: dict[str, Any]) -> list[dict[str, Any]]:
    strongest_members = set(hierarchy["strongest_pair"]["pair"])
    scored = []
    for item in hierarchy["headline_manifold"]:
        response = item["response"]
        response_span = abs(float(response["max_ratio"]) - float(response["min_ratio"]))
        score = (
            0.34 * float(item["benchmark_r"])
            + 0.34 * float(item["external_coverage_90"])
            + 0.14 * min(response_span, 1.0)
            + (0.18 if item["name"] in strongest_members else 0.0)
        )
        scored.append(
            {
                "name": item["name"],
                "display": item["display"],
                "role": item["role"],
                "unlock_score": float(score),
                "benchmark_r": item["benchmark_r"],
                "external_coverage_90": item["external_coverage_90"],
                "response_span": response_span,
            }
        )
    return sorted(scored, key=lambda entry: entry["unlock_score"], reverse=True)


def build_future_unlock_payload(hierarchy_path: Path = DEFAULT_HIERARCHY_PATH) -> dict[str, Any]:
    hierarchy = _load_json(hierarchy_path)
    headline_scores = _score_headline_targets(hierarchy)
    pair_scores = sorted(
        hierarchy["pairwise_distinguishability"],
        key=lambda entry: entry["distinguishable_fraction"],
        reverse=True,
    )
    unlock_sequence = [
        {
            "stage": 1,
            "label": "Sharpen current manifold",
            "quantities": ["beta", "m_eff"],
            "quantity_display": r"$\beta$, $m_{\rm eff}$",
            "reading": "evolution-side and mass-loading information are already the clearest opening directions",
            "evidence": {
                "strongest_pair": hierarchy["strongest_pair"],
                "headline_scores": headline_scores[:2],
            },
        },
        {
            "stage": 2,
            "label": "Open conditional normalization planes",
            "quantities": ["phi_eff - m_eff", "beta - phi_eff"],
            "quantity_display": r"$\phi_{\rm eff}$-$m_{\rm eff}$, $\beta$-$\phi_{\rm eff}$",
            "reading": "normalization-side information should improve around the existing effective coordinates",
            "evidence": {"pair_order": pair_scores},
        },
        {
            "stage": 3,
            "label": "Interpret raw coordinates conditionally",
            "quantities": ["raw phi_star", "raw M_BH_max"],
            "quantity_display": r"raw $\phi_\star$, raw $M_{\rm BH,max}$",
            "reading": "raw coordinates become useful through phi_eff and m_eff, not as headline replacements",
            "evidence": {"supplementary_quantities": hierarchy["supplementary_quantities"]},
        },
        {
            "stage": 4,
            "label": "Reach future-sensitive frontier",
            "quantities": ["b_BH", "clustering / anisotropy-like information"],
            "quantity_display": r"$b_{\rm BH}$, clustering / anisotropy-like information",
            "reading": "higher-order population and angular information remains a later frontier",
            "evidence": {"future_frontier": hierarchy["future_frontier"]},
        },
    ]
    return {
        "source_hierarchy_path": str(hierarchy_path),
        "headline_unlock_scores": headline_scores,
        "pairwise_unlock_order": pair_scores,
        "unlock_sequence": unlock_sequence,
        "core_forecast": (
            "Future PTA data should first sharpen the existing beta + phi_eff + m_eff effective manifold, "
            "then improve conditional raw-coordinate interpretation, and only later reach b_BH or clustering / anisotropy-like information."
        ),
    }


def _plot_current_planes(axis: plt.Axes, payload: dict[str, Any]) -> None:
    pairs = list(reversed(payload["pairwise_unlock_order"]))
    labels = [entry["display"] for entry in pairs]
    y = np.arange(len(labels), dtype=float)
    clear = np.asarray([entry["distinguishable_fraction"] for entry in pairs], dtype=float)
    boundary = np.asarray([entry["boundary_fraction"] for entry in pairs], dtype=float)
    axis.barh(y, clear, color=CLASS_COLORS["distinguishable"], label="distinguishable")
    axis.barh(y, boundary, left=clear, color=CLASS_COLORS["boundary"], label="boundary")
    axis.set_yticks(y, labels)
    axis.set_xlim(0, 0.75)
    axis.set_xlabel("fraction of ext256 benchmark samples")
    axis.set_title("Current opening of effective planes")
    style_axis(axis, grid=False, xgrid=True)
    axis.legend(frameon=False, fontsize=8, loc="lower right")


def _plot_unlock_ladder(axis: plt.Axes, payload: dict[str, Any]) -> None:
    stages = payload["unlock_sequence"]
    axis.set_xlim(0, 1)
    axis.set_ylim(0.4, len(stages) + 0.7)
    axis.axis("off")
    colors = [color_for("m_eff"), color_for("beta"), color_for("phi_eff"), "#A7ADB5"]
    for index, stage in enumerate(stages):
        y = len(stages) - index
        axis.scatter([0.13], [y], s=330, color=colors[index], zorder=3)
        axis.text(0.13, y, str(stage["stage"]), ha="center", va="center", color="white", weight="bold", fontsize=8.6)
        axis.text(0.24, y + 0.14, stage["label"], ha="left", va="center", fontsize=8.5, weight="bold")
        axis.text(0.24, y - 0.08, stage["quantity_display"], ha="left", va="center", fontsize=7.8)
        axis.text(0.24, y - 0.29, stage["reading"], ha="left", va="center", fontsize=6.9, color="0.32")
        if index < len(stages) - 1:
            axis.annotate("", xy=(0.13, y - 0.58), xytext=(0.13, y - 0.23), arrowprops={"arrowstyle": "-|>", "lw": 1.1, "color": "0.4"})
    axis.set_title("Forecast unlock sequence")


def _plot_boundary(axis: plt.Axes, payload: dict[str, Any]) -> None:
    labels = [entry["display"] for entry in payload["headline_unlock_scores"]]
    scores = np.asarray([entry["unlock_score"] for entry in payload["headline_unlock_scores"]], dtype=float)
    y = np.arange(len(labels), dtype=float)
    axis.barh(y, scores, color=[color_for(entry["name"]) for entry in payload["headline_unlock_scores"]])
    axis.set_yticks(y, labels)
    axis.invert_yaxis()
    axis.set_xlim(0, 1.05)
    axis.set_xlabel("relative near-term forecast support")
    axis.set_title("First sharpen existing manifold")
    style_axis(axis, grid=False, xgrid=True)
    axis.text(
        0.02,
        0.06,
        "Boundary: raw coordinates and angular/clustering information\nremain conditional or future-sensitive, not headline replacements.",
        transform=axis.transAxes,
        ha="left",
        va="bottom",
        fontsize=7.0,
        color="0.28",
    )


def _plot(payload: dict[str, Any], output_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.3), constrained_layout=True)
    _plot_current_planes(axes[0], payload)
    _plot_unlock_ladder(axes[1], payload)
    _plot_boundary(axes[2], payload)
    add_panel_labels(axes)
    fig.suptitle("Future PTA unlock sequence around the effective SMBHB manifold", y=1.08)
    save_figure(fig, output_path)


def _write_summary(payload: dict[str, Any], output_path: Path) -> None:
    lines = [
        "# Future PTA Unlock Sequence Summary",
        "",
        "## Main Forecast",
        "",
        payload["core_forecast"],
        "",
        "## Unlock Sequence",
        "",
    ]
    for stage in payload["unlock_sequence"]:
        lines.append(
            f"{stage['stage']}. **{stage['label']}**: {', '.join(stage['quantities'])}. {stage['reading']}."
        )
    strongest = payload["pairwise_unlock_order"][0]
    lines.extend(
        [
            "",
            "## Evidence Anchor",
            "",
            f"The current strongest opening plane is `{strongest['display']}`, with distinguishable fraction `{strongest['distinguishable_fraction']:.3f}`.",
            "The forecast therefore expands outward from the already validated effective manifold instead of promoting the full raw 4D space.",
            "",
        ]
    )
    output_path.write_text("\n".join(lines), encoding="utf-8")


def generate_future_pta_unlock_sequence_package(
    *,
    hierarchy_path: Path = DEFAULT_HIERARCHY_PATH,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = build_future_unlock_payload(hierarchy_path)
    figure_path = output_dir / "figure_future_pta_unlock_sequence.png"
    summary_path = output_dir / "future_pta_unlock_sequence_summary.md"
    results_path = output_dir / "future_pta_unlock_sequence_results.json"
    _plot(payload, figure_path)
    _write_summary(payload, summary_path)
    results_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Figure 8 future PTA unlock sequence package.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    generate_future_pta_unlock_sequence_package(output_dir=args.output_dir)


if __name__ == "__main__":
    main()
