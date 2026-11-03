from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .effective_target_directions import target_display_name
from .plot_style import CLASS_COLORS, add_metric_box, add_panel_labels, apply_paper_style, save_figure, set_shared_legend, style_axis


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RESULTS_PATH = (
    ROOT / "outputs" / "reduced_recovered_vs_truth_phi_eff_20260423" / "reduced_recovered_vs_truth_results.json"
)
DEFAULT_REGIMES_PATH = (
    ROOT
    / "outputs"
    / "representative_joint_posterior_phi_eff_20260423"
    / "representative_joint_posterior_results.json"
)
DEFAULT_OUTPUT_DIR = ROOT / "outputs" / "recoverability_distinguishability_20260423"
apply_paper_style()

PAIR_SPECS: tuple[tuple[str, str], ...] = (
    ("beta", "phi_eff"),
    ("beta", "m_eff"),
    ("phi_eff", "m_eff"),
)


@dataclass(frozen=True)
class PairMapResult:
    pair: tuple[str, str]
    truth: np.ndarray
    posterior_mean: np.ndarray
    posterior_std: np.ndarray
    normalized_neighbor_distance: np.ndarray
    normalized_posterior_radius: np.ndarray
    normalized_bias_radius: np.ndarray
    distinguishability_score: np.ndarray
    class_labels: np.ndarray
    class_fractions: dict[str, float]
    median_distinguishability: float
    median_bias_radius: float
    median_posterior_radius: float


def _load_results(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _pair_indices(target_names: list[str], pair: tuple[str, str]) -> tuple[int, int]:
    return target_names.index(pair[0]), target_names.index(pair[1])


def _neighbor_distance(normalized_truth: np.ndarray, k: int = 6) -> np.ndarray:
    diff = normalized_truth[:, None, :] - normalized_truth[None, :, :]
    distance = np.sqrt(np.sum(diff**2, axis=2))
    np.fill_diagonal(distance, np.inf)
    nearest = np.partition(distance, kth=min(k, distance.shape[1] - 1), axis=1)[:, :k]
    return np.median(nearest, axis=1)


def _classify(distinguishability_score: np.ndarray, bias_radius: np.ndarray) -> np.ndarray:
    labels = np.empty(distinguishability_score.shape[0], dtype=object)
    robust = (distinguishability_score >= 1.5) & (bias_radius <= 1.0)
    boundary = (~robust) & (distinguishability_score >= 1.0) & (bias_radius <= 1.5)
    labels[robust] = "distinguishable"
    labels[boundary] = "boundary"
    labels[~(robust | boundary)] = "mixed"
    return labels


def _build_pair_result(payload: dict[str, Any], pair: tuple[str, str]) -> PairMapResult:
    external = payload["external"]
    target_names = list(external["target_names"])
    index_x, index_y = _pair_indices(target_names, pair)

    truth = np.asarray(external["truth"], dtype=float)[:, [index_x, index_y]]
    posterior_mean = np.asarray(external["posterior_mean"], dtype=float)[:, [index_x, index_y]]
    posterior_std = np.asarray(external["posterior_std"], dtype=float)[:, [index_x, index_y]]

    scale = np.std(truth, axis=0)
    scale = np.where(scale > 0.0, scale, 1.0)
    normalized_truth = truth / scale[None, :]
    normalized_mean = posterior_mean / scale[None, :]
    normalized_std = posterior_std / scale[None, :]

    neighbor_distance = _neighbor_distance(normalized_truth)
    posterior_radius = np.sqrt(np.sum(normalized_std**2, axis=1))
    bias_radius = np.sqrt(np.sum((normalized_mean - normalized_truth) ** 2, axis=1))
    score = neighbor_distance / np.maximum(posterior_radius, 1.0e-8)
    labels = _classify(score, bias_radius)

    class_fractions = {
        "distinguishable": float(np.mean(labels == "distinguishable")),
        "boundary": float(np.mean(labels == "boundary")),
        "mixed": float(np.mean(labels == "mixed")),
    }
    return PairMapResult(
        pair=pair,
        truth=truth,
        posterior_mean=posterior_mean,
        posterior_std=posterior_std,
        normalized_neighbor_distance=neighbor_distance,
        normalized_posterior_radius=posterior_radius,
        normalized_bias_radius=bias_radius,
        distinguishability_score=score,
        class_labels=labels,
        class_fractions=class_fractions,
        median_distinguishability=float(np.median(score)),
        median_bias_radius=float(np.median(bias_radius)),
        median_posterior_radius=float(np.median(posterior_radius)),
    )


def _load_representative_indices(path: Path) -> dict[int, str]:
    payload = _load_results(path)
    mapping: dict[int, str] = {}
    for item in payload["selections"]:
        mapping[int(item["sample_index"])] = str(item["headline"])
    return mapping


def _plot_pair_map(pair_result: PairMapResult, *, axis: plt.Axes, representative_labels: dict[int, str], sample_count: int) -> None:
    colors = CLASS_COLORS
    pair = pair_result.pair
    for label in ("distinguishable", "boundary", "mixed"):
        mask = pair_result.class_labels == label
        if not np.any(mask):
            continue
        axis.scatter(
            pair_result.truth[mask, 0],
            pair_result.truth[mask, 1],
            s=20,
            alpha=0.74,
            color=colors[label],
            edgecolors="white",
            linewidths=0.25,
            label=label,
            rasterized=True,
        )
    for marker_index, (sample_index, _headline) in enumerate(representative_labels.items(), start=1):
        if sample_index >= sample_count:
            continue
        x_value = pair_result.truth[sample_index, 0]
        y_value = pair_result.truth[sample_index, 1]
        axis.scatter(
            [x_value],
            [y_value],
            marker="*",
            s=95,
            color="black",
            edgecolors="white",
            linewidths=0.8,
            zorder=5,
        )
        axis.annotate(
            f"R{marker_index}",
            xy=(x_value, y_value),
            xytext=(4, 4),
            textcoords="offset points",
            fontsize=6.7,
            va="bottom",
            ha="left",
            color="black",
            bbox={"boxstyle": "round,pad=0.08", "facecolor": "white", "alpha": 0.82, "edgecolor": "none"},
        )
    axis.set_xlabel(target_display_name(pair[0]))
    axis.set_ylabel(target_display_name(pair[1]))
    axis.set_title(
        f"{target_display_name(pair[0])} vs {target_display_name(pair[1])}\n"
        f"median D = {pair_result.median_distinguishability:.2f}, "
        f"median |bias| = {pair_result.median_bias_radius:.2f}"
    )
    style_axis(axis)
    text = "\n".join(
        [
            f"dist. {pair_result.class_fractions['distinguishable']:.2f}",
            f"bound. {pair_result.class_fractions['boundary']:.2f}",
            f"mixed {pair_result.class_fractions['mixed']:.2f}",
        ]
    )
    add_metric_box(axis, text)


def _plot(results: list[PairMapResult], representative_labels: dict[int, str], output_path: Path) -> None:
    fig, axes = plt.subplots(1, len(results), figsize=(12.4, 3.75), constrained_layout=True)
    if len(results) == 1:
        axes = [axes]
    sample_count = results[0].truth.shape[0]
    for axis, pair_result in zip(axes, results, strict=True):
        _plot_pair_map(pair_result, axis=axis, representative_labels=representative_labels, sample_count=sample_count)
    add_panel_labels(axes)
    set_shared_legend(fig, axes, ncol=3, y=1.04)
    fig.suptitle(
        "Local distinguishability of the effective astrophysical planes",
        y=1.09,
    )
    save_figure(fig, output_path)


def _write_summary(output_path: Path, results: list[PairMapResult]) -> None:
    lines = [
        "# Recoverability / Distinguishability Summary",
        "",
        "## Main Reading",
        "",
        "This figure asks whether posterior-constrained effective coordinates also separate neighboring astrophysical regimes.",
        "For each effective two-parameter plane, we compare the local truth-space spacing between neighboring test samples against the local posterior radius in the posterior test set.",
        "",
        "Definitions:",
        "- `D = median local neighbor spacing / posterior 1-sigma radius` in the chosen 2D plane.",
        "- `|bias|` is the posterior-mean offset radius in the same normalized plane.",
        "- `distinguishable`: `D >= 1.5` and `|bias| <= 1.0`.",
        "- `boundary`: `D >= 1.0` and `|bias| <= 1.5` but not already distinguishable.",
        "- `mixed`: everything else.",
        "",
    ]
    for result in results:
        x_name, y_name = result.pair
        lines.extend(
            [
                f"### {target_display_name(x_name)} vs {target_display_name(y_name)}",
                "",
                f"- median distinguishability score: `{result.median_distinguishability:.3f}`",
                f"- median posterior radius: `{result.median_posterior_radius:.3f}`",
                f"- median bias radius: `{result.median_bias_radius:.3f}`",
                f"- distinguishable fraction: `{result.class_fractions['distinguishable']:.3f}`",
                f"- boundary fraction: `{result.class_fractions['boundary']:.3f}`",
                f"- mixed fraction: `{result.class_fractions['mixed']:.3f}`",
                "",
            ]
        )
    best = max(results, key=lambda item: item.class_fractions["distinguishable"])
    weakest = max(results, key=lambda item: item.class_fractions["mixed"])
    lines.extend(
        [
            "## Scientific Reading",
            "",
            f"1. The clearest currently distinguishable plane is `{target_display_name(best.pair[0])} - {target_display_name(best.pair[1])}`, where the distinguishable fraction is `{best.class_fractions['distinguishable']:.3f}`.",
            f"2. The most boundary-dominated plane is `{target_display_name(weakest.pair[0])} - {target_display_name(weakest.pair[1])}`, where the mixed fraction is `{weakest.class_fractions['mixed']:.3f}`.",
            "3. Representative regimes from Figure 5 are over-plotted to anchor the map to concrete posterior examples.",
            "",
        ]
    )
    output_path.write_text("\n".join(lines), encoding="utf-8")


def generate_recoverability_distinguishability_package(
    *,
    results_path: Path = DEFAULT_RESULTS_PATH,
    regimes_path: Path = DEFAULT_REGIMES_PATH,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> list[PairMapResult]:
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = _load_results(results_path)
    representative_labels = _load_representative_indices(regimes_path)
    results = [_build_pair_result(payload, pair) for pair in PAIR_SPECS]

    figure_path = output_dir / "figure_recoverability_distinguishability_map.png"
    summary_path = output_dir / "recoverability_distinguishability_summary.md"
    results_path_out = output_dir / "recoverability_distinguishability_results.json"

    _plot(results, representative_labels, figure_path)
    _write_summary(summary_path, results)
    results_path_out.write_text(
        json.dumps(
            {
                "pairs": [
                    {
                        "pair": list(item.pair),
                        "class_fractions": item.class_fractions,
                        "median_distinguishability": item.median_distinguishability,
                        "median_bias_radius": item.median_bias_radius,
                        "median_posterior_radius": item.median_posterior_radius,
                        "distinguishability_score": item.distinguishability_score.tolist(),
                        "normalized_bias_radius": item.normalized_bias_radius.tolist(),
                        "normalized_posterior_radius": item.normalized_posterior_radius.tolist(),
                        "class_labels": item.class_labels.tolist(),
                    }
                    for item in results
                ]
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Figure 6 recoverability / distinguishability map.")
    parser.add_argument("--results-path", type=Path, default=DEFAULT_RESULTS_PATH)
    parser.add_argument("--regimes-path", type=Path, default=DEFAULT_REGIMES_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    generate_recoverability_distinguishability_package(
        results_path=args.results_path,
        regimes_path=args.regimes_path,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
