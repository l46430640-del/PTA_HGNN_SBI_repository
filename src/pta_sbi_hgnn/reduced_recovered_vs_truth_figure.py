from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .benchmark import LinearLeastSquaresModel, Standardization, load_benchmark_config
from .benchmark_dataset import build_benchmark_splits, load_hgnn_v1_benchmark_dataset
from .plot_style import add_metric_box, add_panel_labels, apply_paper_style, color_for, identity_line, save_figure, style_axis


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BENCHMARK_CONFIG_PATH = ROOT / "configs" / "benchmark_reduced_astrophysical.yaml"
DEFAULT_EXTERNAL_RESULTS_PATH = ROOT / "outputs" / "sbi_reduced_external_test_wsl_256_mainline" / "external_test_results.json"
DEFAULT_OUTPUT_DIR = ROOT / "outputs" / "reduced_recovered_vs_truth_20260423"
apply_paper_style()


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _build_benchmark_model(result: dict[str, Any]) -> LinearLeastSquaresModel:
    model = result["model"]
    return LinearLeastSquaresModel(
        x_stats=Standardization(mean=np.asarray(model["x_mean"], dtype=float), scale=np.asarray(model["x_scale"], dtype=float)),
        y_stats=Standardization(mean=np.asarray(model["y_mean"], dtype=float), scale=np.asarray(model["y_scale"], dtype=float)),
        weights=np.asarray(model["weights"], dtype=float),
    )


def _load_benchmark_test_scatter(config_path: Path) -> dict[str, Any]:
    config = load_benchmark_config(config_path)
    benchmark_results_path = Path(config.output_dir) / config.output_filename
    benchmark_results = _load_json(benchmark_results_path)
    dataset_info = benchmark_results["dataset"]
    split_info = benchmark_results["split"]

    dataset = load_hgnn_v1_benchmark_dataset(
        dataset_info["dataset_path"],
        feature_field=config.feature_field,
        target_names=config.target_names,
        auxiliary_fields=config.auxiliary_fields,
        dataset_index_path=dataset_info.get("dataset_index_path"),
    )
    splits = build_benchmark_splits(
        dataset,
        train_fraction=float(split_info["train_fraction"]),
        val_fraction=float(split_info["val_fraction"]),
        seed=int(split_info["seed"]),
        shuffle=bool(split_info["shuffle"]),
    )
    model = _build_benchmark_model(benchmark_results)
    test_split = splits["test"]
    predictions = model.predict(test_split.features)
    per_target_metrics = benchmark_results["results"]["test"]["per_target"]
    return {
        "target_names": list(dataset.target_names),
        "truth": np.asarray(test_split.targets, dtype=float),
        "prediction": np.asarray(predictions, dtype=float),
        "per_target_metrics": per_target_metrics,
        "n_samples": int(test_split.n_samples),
        "source_result_path": str(benchmark_results_path),
        "dataset_path": str(dataset.dataset_path),
    }


def _load_external_scatter(results_path: Path) -> dict[str, Any]:
    result = _load_json(results_path)
    return {
        "target_names": list(result["target_names"]),
        "truth": np.asarray(result["posterior_examples"]["truth"], dtype=float),
        "prediction": np.asarray(result["posterior_examples"]["posterior_mean"], dtype=float),
        "per_target_metrics": {
            name: {
                "mae": float(result["results"]["posterior_mean_mae"][idx]),
                "rmse": float(result["results"]["posterior_mean_rmse"][idx]),
                "bias": float(result["results"]["posterior_mean_bias"][idx]),
                "coverage_90": float(result["results"]["empirical_coverage"]["0.9"][idx]),
            }
            for idx, name in enumerate(result["target_names"])
        },
        "n_samples": int(result["n_evaluated"]),
        "source_result_path": str(results_path),
    }


def _target_display_name(name: str) -> str:
    mapping = {
        "beta": r"$\beta$",
        "phi_star": r"$\phi_\star$",
        "m_eff": r"$m_{\rm eff}$",
    }
    return mapping.get(name, name)


def _metric_text_for_benchmark(metrics: dict[str, float]) -> str:
    return "\n".join(
        [
            f"r = {metrics['pearson_r']:.3f}",
            f"MAE = {metrics['mae']:.3g}",
            f"split acc = {metrics['median_split_accuracy']:.3f}",
        ]
    )


def _metric_text_for_external(metrics: dict[str, float]) -> str:
    return "\n".join(
        [
            f"MAE = {metrics['mae']:.3g}",
            f"bias = {metrics['bias']:.3g}",
            f"cov90 = {metrics['coverage_90']:.3f}",
        ]
    )


def _plot_recovered_vs_truth(package: dict[str, Any], output_path: Path) -> None:
    target_names = package["benchmark"]["target_names"]
    fig, axes = plt.subplots(2, len(target_names), figsize=(11.6, 6.3), constrained_layout=True)

    for col, name in enumerate(target_names):
        display = _target_display_name(name)

        # Benchmark row
        axis = axes[0, col]
        truth = package["benchmark"]["truth"][:, col]
        pred = package["benchmark"]["prediction"][:, col]
        metrics = package["benchmark"]["per_target_metrics"][name]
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
        add_metric_box(axis, _metric_text_for_benchmark(metrics))

        # External SBI row
        axis = axes[1, col]
        truth = package["external"]["truth"][:, col]
        pred = package["external"]["prediction"][:, col]
        metrics = package["external"]["per_target_metrics"][name]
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
        add_metric_box(axis, _metric_text_for_external(metrics))

    add_panel_labels(axes)
    fig.suptitle("Recovered-vs-truth validation for the reduced astrophysical headline targets", y=1.03)
    save_figure(fig, output_path)


def _write_summary(package: dict[str, Any], output_path: Path) -> None:
    benchmark = package["benchmark"]
    external = package["external"]
    lines = [
        "# Reduced Recovered-vs-Truth Summary",
        "",
        "## Scope",
        "",
        "This asset builds the main-text validation figure for the reduced astrophysical headline target set.",
        "",
        f"- benchmark source: `{benchmark['source_result_path']}`",
        f"- external SBI source: `{external['source_result_path']}`",
        f"- headline targets: {', '.join(benchmark['target_names'])}",
        f"- benchmark test samples: `{benchmark['n_samples']}`",
        f"- external SBI samples: `{external['n_samples']}`",
        "",
        "## Main Reading",
        "",
        f"1. `beta` is the cleanest headline quantity: benchmark test `r = {benchmark['per_target_metrics']['beta']['pearson_r']:.3f}` and external SBI `coverage_90 = {external['per_target_metrics']['beta']['coverage_90']:.3f}`.",
        f"2. `phi_star` remains conditional but usable: benchmark test `r = {benchmark['per_target_metrics']['phi_star']['pearson_r']:.3f}` and external SBI `coverage_90 = {external['per_target_metrics']['phi_star']['coverage_90']:.3f}`.",
        f"3. `m_eff` sustains the mass-side headline claim: benchmark test `r = {benchmark['per_target_metrics']['m_eff']['pearson_r']:.3f}` and external SBI `coverage_90 = {external['per_target_metrics']['m_eff']['coverage_90']:.3f}`.",
        "",
        "## Why This Figure Matters",
        "",
        "Figure 4 is the first direct validation closure of the paper's reduced astrophysical story.",
        "Figures 2 and 3 explain why these three directions should matter physically;",
        "Figure 4 shows that the same three directions are actually recoverable in both the reduced benchmark and the inference-grade ext256 test.",
        "",
        "## Output",
        "",
        f"- figure: `{package['figure_path']}`",
        f"- machine-readable results: `{package['results_path']}`",
        "",
    ]
    output_path.write_text("\n".join(lines), encoding="utf-8")


def generate_recovered_vs_truth_package(
    *,
    benchmark_config_path: Path = DEFAULT_BENCHMARK_CONFIG_PATH,
    external_results_path: Path = DEFAULT_EXTERNAL_RESULTS_PATH,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> dict[str, Any]:
    benchmark = _load_benchmark_test_scatter(benchmark_config_path)
    external = _load_external_scatter(external_results_path)
    package = {
        "benchmark": benchmark,
        "external": external,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    figure_path = output_dir / "figure_reduced_recovered_vs_truth.png"
    results_path = output_dir / "reduced_recovered_vs_truth_results.json"
    summary_path = output_dir / "reduced_recovered_vs_truth_summary.md"
    package["figure_path"] = str(figure_path)
    package["results_path"] = str(results_path)
    _plot_recovered_vs_truth(package, figure_path)
    serializable = {
        "benchmark": {
            **benchmark,
            "truth": benchmark["truth"].tolist(),
            "prediction": benchmark["prediction"].tolist(),
        },
        "external": {
            **external,
            "truth": external["truth"].tolist(),
            "prediction": external["prediction"].tolist(),
        },
        "figure_path": package["figure_path"],
        "results_path": package["results_path"],
    }
    results_path.write_text(json.dumps(serializable, indent=2), encoding="utf-8")
    _write_summary(package, summary_path)
    return package


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the Figure 4 recovered-vs-truth package.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    generate_recovered_vs_truth_package(output_dir=args.output_dir)


if __name__ == "__main__":
    main()
