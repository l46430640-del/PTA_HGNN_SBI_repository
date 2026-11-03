from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .effective_posterior_analysis import (
    DEFAULT_ARTIFACT_PATH,
    DEFAULT_EXTERNAL_DATASET_PATH,
    as_serializable,
    evaluate_effective_external_posterior,
    load_effective_benchmark_test,
)
from .effective_target_directions import target_display_name
from .plot_style import add_metric_box, add_panel_labels, apply_paper_style, color_for, identity_line, save_figure, style_axis


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = ROOT / "outputs" / "reduced_recovered_vs_truth_phi_eff_20260423"
apply_paper_style()


def _metric_text_for_benchmark(metrics: dict[str, float]) -> str:
    return "\n".join(
        [
            f"r = {metrics['pearson_r']:.3f}",
            f"MAE = {metrics['mae']:.3g}",
            f"RMSE = {metrics['rmse']:.3g}",
        ]
    )


def _metric_text_for_external(name: str, payload) -> str:
    index = payload.target_names.index(name)
    mae = float(np.mean(np.abs(payload.posterior_mean[:, index] - payload.truth[:, index])))
    bias = float(np.mean(payload.posterior_mean[:, index] - payload.truth[:, index]))
    return "\n".join(
        [
            f"MAE = {mae:.3g}",
            f"bias = {bias:.3g}",
            f"cov90 = {payload.coverage_90[index]:.3f}",
        ]
    )


def _plot(package: dict[str, Any], output_path: Path) -> None:
    target_names = package["benchmark"]["target_names"]
    fig, axes = plt.subplots(2, len(target_names), figsize=(11.6, 6.3), constrained_layout=True)
    external = package["external"]
    for col, name in enumerate(target_names):
        display = target_display_name(name)

        axis = axes[0, col]
        truth = package["benchmark"]["truth"][:, col]
        pred = package["benchmark"]["prediction"][:, col]
        lo = float(min(np.min(truth), np.min(pred)))
        hi = float(max(np.max(truth), np.max(pred)))
        pad = 0.05 * max(hi - lo, 1.0e-9)
        axis.scatter(truth, pred, s=11, alpha=0.34, color=color_for("benchmark"), edgecolors="none", rasterized=True)
        identity_line(axis, lo - pad, hi + pad)
        axis.set_xlim(lo - pad, hi + pad)
        axis.set_ylim(lo - pad, hi + pad)
        axis.set_title(f"{display} | reduced benchmark test")
        axis.set_xlabel("truth")
        axis.set_ylabel("prediction")
        style_axis(axis)
        add_metric_box(axis, _metric_text_for_benchmark(package["benchmark"]["per_target_metrics"][name]))

        axis = axes[1, col]
        truth = external.truth[:, col]
        pred = external.posterior_mean[:, col]
        lo = float(min(np.min(truth), np.min(pred)))
        hi = float(max(np.max(truth), np.max(pred)))
        pad = 0.05 * max(hi - lo, 1.0e-9)
        axis.scatter(truth, pred, s=13, alpha=0.42, color=color_for("external"), edgecolors="none", rasterized=True)
        identity_line(axis, lo - pad, hi + pad)
        axis.set_xlim(lo - pad, hi + pad)
        axis.set_ylim(lo - pad, hi + pad)
        axis.set_title(f"{display} | reduced SBI ext256")
        axis.set_xlabel("truth")
        axis.set_ylabel("posterior mean")
        style_axis(axis)
        add_metric_box(axis, _metric_text_for_external(name, external))
    add_panel_labels(axes)
    fig.suptitle("Recovered-vs-truth validation for the effective reduced astrophysical targets", y=1.03)
    save_figure(fig, output_path)


def _write_summary(package: dict[str, Any], output_path: Path) -> None:
    external = package["external"]
    benchmark = package["benchmark"]
    phi_index = benchmark["target_names"].index("phi_eff")
    lines = [
        "# Effective Reduced Recovered-vs-Truth Summary",
        "",
        "## Main Reading",
        "",
        f"1. `beta` remains the cleanest headline quantity: benchmark test `r = {benchmark['per_target_metrics']['beta']['pearson_r']:.3f}` and external SBI `coverage_90 = {external.coverage_90[0]:.3f}`.",
        f"2. `phi_eff` replaces the conditionally unstable raw `phi_star` axis: benchmark test `r = {benchmark['per_target_metrics']['phi_eff']['pearson_r']:.3f}` and external SBI `coverage_90 = {external.coverage_90[phi_index]:.3f}`.",
        f"3. `m_eff` remains the mass-side headline claim: benchmark test `r = {benchmark['per_target_metrics']['m_eff']['pearson_r']:.3f}` and external SBI `coverage_90 = {external.coverage_90[2]:.3f}`.",
        "",
        "## Scientific Reading",
        "",
        "Figure 4 now validates a fully effective headline target set: one evolution direction (`beta`), one compensated normalization direction (`phi_eff`), and one mass-side loading direction (`m_eff`). This closes the validation loop after Figures 2 and 3.",
        "",
    ]
    output_path.write_text("\n".join(lines), encoding="utf-8")


def generate_effective_recovered_vs_truth_package(
    *,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    artifact_path: Path = DEFAULT_ARTIFACT_PATH,
    dataset_path: Path = DEFAULT_EXTERNAL_DATASET_PATH,
    num_posterior_samples: int = 256,
    device: str = "cpu",
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    benchmark = load_effective_benchmark_test()
    external = evaluate_effective_external_posterior(
        artifact_path=artifact_path,
        dataset_path=dataset_path,
        device=device,
        num_posterior_samples=num_posterior_samples,
    )
    package = {"benchmark": benchmark, "external": external}
    figure_path = output_dir / "figure_reduced_recovered_vs_truth.png"
    results_path = output_dir / "reduced_recovered_vs_truth_results.json"
    summary_path = output_dir / "reduced_recovered_vs_truth_summary.md"
    _plot(package, figure_path)
    results_path.write_text(
        json.dumps(
            {
                "benchmark": as_serializable(benchmark),
                "external": as_serializable(external.__dict__),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    _write_summary(package, summary_path)
    return package


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Figure 4 for the effective reduced targets.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--num-posterior-samples", type=int, default=256)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    generate_effective_recovered_vs_truth_package(
        output_dir=args.output_dir,
        num_posterior_samples=args.num_posterior_samples,
        device=args.device,
    )


if __name__ == "__main__":
    main()
