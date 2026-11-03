from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .effective_posterior_analysis import as_serializable
from .effective_target_directions import load_effective_target_context, target_display_name
from .plot_style import add_panel_labels, apply_paper_style, color_for, save_figure, style_axis


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REDUCED_RESULTS_PATH = (
    ROOT / "outputs" / "reduced_recovered_vs_truth_phi_eff_20260423" / "reduced_recovered_vs_truth_results.json"
)
DEFAULT_DISTINGUISHABILITY_PATH = (
    ROOT
    / "outputs"
    / "recoverability_distinguishability_20260423"
    / "recoverability_distinguishability_results.json"
)
DEFAULT_RAW_EXTERNAL_RESULTS_PATH = (
    ROOT
    / "outputs"
    / "sbi_4d_external_test_wsl_256_18432_supportfix_v1_bal_cdf0p25_z0p01"
    / "external_test_results.json"
)
DEFAULT_OUTPUT_DIR = ROOT / "outputs" / "future_pta_time_scaling_20260424"
TIMES_YR = np.asarray([15.0, 20.0, 25.0], dtype=float)
REFERENCE_TIME_YR = 15.0
apply_paper_style()


def information_gain(times_yr: np.ndarray, reference_time_yr: float = REFERENCE_TIME_YR) -> np.ndarray:
    times = np.asarray(times_yr, dtype=float)
    if np.any(times <= 0.0):
        raise ValueError("Observation times must be positive.")
    return np.sqrt(times / float(reference_time_yr))


def classify_scaled_distinguishability(
    score: np.ndarray,
    bias_radius: np.ndarray,
    gain: float,
) -> np.ndarray:
    scaled_score = np.asarray(score, dtype=float) * float(gain)
    scaled_bias = np.asarray(bias_radius, dtype=float) / float(gain)
    labels = np.empty(scaled_score.shape[0], dtype=object)
    robust = (scaled_score >= 1.5) & (scaled_bias <= 1.0)
    boundary = (~robust) & (scaled_score >= 1.0) & (scaled_bias <= 1.5)
    labels[robust] = "distinguishable"
    labels[boundary] = "boundary"
    labels[~(robust | boundary)] = "mixed"
    return labels


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _effective_width_trajectory(reduced_results: dict[str, Any], gains: np.ndarray) -> list[dict[str, Any]]:
    external = reduced_results["external"]
    target_names = list(external["target_names"])
    posterior_std = np.asarray(external["posterior_std"], dtype=float)
    rows: list[dict[str, Any]] = []
    for index, name in enumerate(target_names):
        baseline = float(np.nanmedian(posterior_std[:, index]))
        rows.append(
            {
                "name": name,
                "display": target_display_name(name),
                "baseline_median_width": baseline,
                "width_by_time": {
                    f"{int(time)}yr": float(baseline / gain)
                    for time, gain in zip(TIMES_YR, gains, strict=True)
                },
            }
        )
    return rows


def _raw_reference_widths(raw_results: dict[str, Any], gains: np.ndarray) -> list[dict[str, Any]]:
    target_names = list(raw_results["target_names"])
    truth = np.asarray(raw_results["posterior_examples"]["truth"], dtype=float)
    posterior_std = np.asarray(raw_results["posterior_examples"]["posterior_std"], dtype=float)
    context = load_effective_target_context()
    lookup = {name: index for index, name in enumerate(target_names)}
    references: list[tuple[str, str, float]] = [
        ("raw_phi_star", r"raw $\phi_\star$", float(context.phi_std)),
        ("raw_beta", r"raw $\beta$", float(context.beta_std)),
        ("raw_b_BH", r"raw $b_{\rm BH}$", max(float(np.std(truth[:, lookup["b_BH"]])), 1.0e-12)),
    ]
    m_index = lookup["M_BH_max"]
    sigma_log_m = posterior_std[:, m_index] / np.maximum(truth[:, m_index] * np.log(10.0), 1.0e-30)
    references.append(("raw_logM", r"raw $\log_{10}M_{\rm BH,max}$", 1.0))
    rows: list[dict[str, Any]] = []
    for name, display, scale in references:
        if name == "raw_logM":
            baseline = float(np.nanmedian(sigma_log_m))
        else:
            raw_name = name.removeprefix("raw_")
            baseline = float(np.nanmedian(posterior_std[:, lookup[raw_name]]) / scale)
        rows.append(
            {
                "name": name,
                "display": display,
                "baseline_median_normalized_width": baseline,
                "width_by_time": {
                    f"{int(time)}yr": float(baseline / gain)
                    for time, gain in zip(TIMES_YR, gains, strict=True)
                },
            }
        )
    return rows


def _pair_fraction_trajectory(distinguishability: dict[str, Any], gains: np.ndarray) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for pair in distinguishability["pairs"]:
        score = np.asarray(pair["distinguishability_score"], dtype=float)
        bias = np.asarray(pair["normalized_bias_radius"], dtype=float)
        by_time: dict[str, dict[str, float]] = {}
        for time, gain in zip(TIMES_YR, gains, strict=True):
            labels = classify_scaled_distinguishability(score, bias, float(gain))
            by_time[f"{int(time)}yr"] = {
                "distinguishable": float(np.mean(labels == "distinguishable")),
                "boundary": float(np.mean(labels == "boundary")),
                "mixed": float(np.mean(labels == "mixed")),
                "median_distinguishability": float(np.nanmedian(score * gain)),
                "median_bias_radius": float(np.nanmedian(bias / gain)),
            }
        rows.append(
            {
                "pair": pair["pair"],
                "display": f"{target_display_name(pair['pair'][0])} - {target_display_name(pair['pair'][1])}",
                "fractions_by_time": by_time,
            }
        )
    return rows


def build_time_scaling_payload(
    *,
    reduced_results_path: Path = DEFAULT_REDUCED_RESULTS_PATH,
    distinguishability_path: Path = DEFAULT_DISTINGUISHABILITY_PATH,
    raw_external_results_path: Path = DEFAULT_RAW_EXTERNAL_RESULTS_PATH,
) -> dict[str, Any]:
    gains = information_gain(TIMES_YR)
    reduced = _load_json(reduced_results_path)
    distinguishability = _load_json(distinguishability_path)
    raw = _load_json(raw_external_results_path)
    effective_widths = _effective_width_trajectory(reduced, gains)
    raw_widths = _raw_reference_widths(raw, gains)
    pair_trajectories = _pair_fraction_trajectory(distinguishability, gains)
    beta_m_eff = next(item for item in pair_trajectories if item["pair"] == ["beta", "m_eff"])
    return {
        "reference_time_yr": REFERENCE_TIME_YR,
        "times_yr": TIMES_YR.tolist(),
        "information_gain_model": "posterior widths scale as sqrt(T_obs / 15 yr); this is a forecast diagnostic, not a retrained posterior",
        "source_files": {
            "reduced_results": str(reduced_results_path),
            "distinguishability": str(distinguishability_path),
            "raw_external_results": str(raw_external_results_path),
        },
        "effective_width_trajectory": effective_widths,
        "raw_reference_width_trajectory": raw_widths,
        "pairwise_distinguishability_trajectory": pair_trajectories,
        "main_reading": (
            "Under a transparent information-scaling forecast, the beta-m_eff plane remains the first and clearest "
            "effective plane to sharpen; normalization-side planes improve later and raw coordinates remain conditional."
        ),
        "anchor_numbers": {
            "beta_m_eff_distinguishable_fraction_15yr": beta_m_eff["fractions_by_time"]["15yr"]["distinguishable"],
            "beta_m_eff_distinguishable_fraction_20yr": beta_m_eff["fractions_by_time"]["20yr"]["distinguishable"],
            "beta_m_eff_distinguishable_fraction_25yr": beta_m_eff["fractions_by_time"]["25yr"]["distinguishable"],
        },
    }


def _plot_width_trajectory(axis: plt.Axes, payload: dict[str, Any]) -> None:
    times = np.asarray(payload["times_yr"], dtype=float)
    colors = {
        "beta": color_for("beta"),
        "m_eff": color_for("m_eff"),
        "phi_eff": color_for("phi_eff"),
    }
    for item in payload["effective_width_trajectory"]:
        values = [item["width_by_time"][f"{int(time)}yr"] for time in times]
        axis.plot(
            times,
            values,
            marker="o",
            lw=1.65,
            color=colors.get(item["name"], None),
            label=item["display"],
        )
    axis.set_xlabel(r"$T_{\rm obs}$ [yr]")
    axis.set_ylabel("median posterior width")
    axis.set_title("Effective-coordinate posterior-width forecast")
    style_axis(axis)
    axis.legend(frameon=False)


def _plot_distinguishability(axis: plt.Axes, payload: dict[str, Any]) -> None:
    times = np.asarray(payload["times_yr"], dtype=float)
    pair_colors = {
        ("beta", "phi_eff"): color_for("beta"),
        ("beta", "m_eff"): color_for("m_eff"),
        ("phi_eff", "m_eff"): color_for("phi_eff"),
    }
    for item in payload["pairwise_distinguishability_trajectory"]:
        values = [item["fractions_by_time"][f"{int(time)}yr"]["distinguishable"] for time in times]
        color = pair_colors.get(tuple(item["pair"]), color_for("effective"))
        axis.plot(times, values, marker="o", lw=1.65, label=item["display"], color=color)
    axis.set_xlabel(r"$T_{\rm obs}$ [yr]")
    axis.set_ylabel("distinguishable fraction")
    axis.set_ylim(0.0, 0.75)
    axis.set_title("Effective-plane unlock trajectory")
    style_axis(axis)
    axis.legend(frameon=False, fontsize=8.5)


def _plot_hierarchy(axis: plt.Axes, payload: dict[str, Any]) -> None:
    labels = []
    values_15 = []
    values_25 = []
    for item in payload["effective_width_trajectory"]:
        labels.append(item["display"])
        values_15.append(item["width_by_time"]["15yr"])
        values_25.append(item["width_by_time"]["25yr"])
    x = np.arange(len(labels), dtype=float)
    width = 0.34
    axis.bar(x - width / 2, values_15, width, label="15 yr", color="#A7ADB5")
    axis.bar(x + width / 2, values_25, width, label="25 yr", color=color_for("effective"))
    axis.set_xticks(x, labels)
    axis.set_ylabel("median posterior width")
    axis.set_title("What sharpens first")
    style_axis(axis, grid=False, ygrid=True)
    axis.legend(frameon=False)
    axis.text(
        0.02,
        0.96,
        "Scaling forecast only:\nno new training, no posterior recalibration.",
        transform=axis.transAxes,
        va="top",
        ha="left",
        fontsize=8.5,
        color="0.30",
    )


def _plot(payload: dict[str, Any], output_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 3.7), constrained_layout=True)
    _plot_width_trajectory(axes[0], payload)
    _plot_distinguishability(axes[1], payload)
    _plot_hierarchy(axes[2], payload)
    add_panel_labels(axes)
    fig.suptitle("Observation-time scaling forecast for the effective SMBHB manifold", y=1.08)
    save_figure(fig, output_path)


def _write_summary(payload: dict[str, Any], output_path: Path) -> None:
    anchors = payload["anchor_numbers"]
    lines = [
        "# Future PTA Time-scaling Forecast",
        "",
        "## Scope",
        "",
        "This is a transparent information-scaling forecast. It does not retrain the posterior and does not introduce a calibration that would be unavailable for real PTA data.",
        "The baseline is the current ext256 reduced posterior at 15 yr; posterior widths are scaled as `sqrt(T_obs / 15 yr)`.",
        "",
        "## Main Reading",
        "",
        payload["main_reading"],
        "",
        "## Quantitative Anchors",
        "",
        f"- beta-m_eff distinguishable fraction at 15 yr: `{anchors['beta_m_eff_distinguishable_fraction_15yr']:.3f}`",
        f"- beta-m_eff distinguishable fraction at 20 yr: `{anchors['beta_m_eff_distinguishable_fraction_20yr']:.3f}`",
        f"- beta-m_eff distinguishable fraction at 25 yr: `{anchors['beta_m_eff_distinguishable_fraction_25yr']:.3f}`",
        "",
        "## Effective Widths",
        "",
    ]
    for item in payload["effective_width_trajectory"]:
        values = ", ".join(f"{key}: {value:.3f}" for key, value in item["width_by_time"].items())
        lines.append(f"- {item['name']}: {values}")
    lines.extend(
        [
            "",
            "## Boundary",
            "",
            "This forecast supports the ordering of future sensitivity, not a claim that raw 4D population coordinates are already headline-measurable.",
            "",
        ]
    )
    output_path.write_text("\n".join(lines), encoding="utf-8")


def generate_future_pta_time_scaling_package(
    *,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    reduced_results_path: Path = DEFAULT_REDUCED_RESULTS_PATH,
    distinguishability_path: Path = DEFAULT_DISTINGUISHABILITY_PATH,
    raw_external_results_path: Path = DEFAULT_RAW_EXTERNAL_RESULTS_PATH,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = build_time_scaling_payload(
        reduced_results_path=reduced_results_path,
        distinguishability_path=distinguishability_path,
        raw_external_results_path=raw_external_results_path,
    )
    _plot(payload, output_dir / "figure_parameter_unlock_trajectory.png")
    _write_summary(payload, output_dir / "future_pta_time_scaling_summary.md")
    (output_dir / "future_pta_time_scaling_results.json").write_text(
        json.dumps(as_serializable(payload), indent=2),
        encoding="utf-8",
    )
    return payload


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate an observation-time scaling forecast for the effective manifold.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--reduced-results-path", type=Path, default=DEFAULT_REDUCED_RESULTS_PATH)
    parser.add_argument("--distinguishability-path", type=Path, default=DEFAULT_DISTINGUISHABILITY_PATH)
    parser.add_argument("--raw-external-results-path", type=Path, default=DEFAULT_RAW_EXTERNAL_RESULTS_PATH)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    generate_future_pta_time_scaling_package(
        output_dir=args.output_dir,
        reduced_results_path=args.reduced_results_path,
        distinguishability_path=args.distinguishability_path,
        raw_external_results_path=args.raw_external_results_path,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
