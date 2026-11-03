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
    DEFAULT_EXTERNAL_RESULTS_PATH,
    as_serializable,
    evaluate_effective_external_posterior,
    load_effective_benchmark_test,
)
from .effective_target_directions import PHI_EFF_BETA_WEIGHT, PHI_EFF_PHI_WEIGHT, phi_eff_definition
from .phi_effective_direction_search import DEFAULT_OUTPUT_DIR as DEFAULT_PHI_SEARCH_DIR
from .mass_side_effective_direction_figure import generate_mass_side_effective_direction_package
from .plot_style import add_panel_labels, apply_paper_style, color_for, save_figure, style_axis


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = ROOT / "outputs" / "effective_direction_basis_20260423"
apply_paper_style()


def _load_raw_external_metrics(results_path: Path) -> dict[str, float]:
    payload = json.loads(results_path.read_text(encoding="utf-8"))
    names = list(payload["target_names"])
    phi_index = names.index("phi_star")
    return {
        "mae": float(payload["results"]["posterior_mean_mae"][phi_index]),
        "coverage_90": float(payload["results"]["empirical_coverage"]["0.9"][phi_index]),
    }


def _load_phi_search_payload(search_dir: Path) -> dict[str, Any]:
    path = search_dir / "phi_effective_direction_search_results.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _collect_phi_eff_comparison() -> dict[str, Any]:
    benchmark = load_effective_benchmark_test()
    external_eff = evaluate_effective_external_posterior(num_posterior_samples=256)
    external_raw = _load_raw_external_metrics(DEFAULT_EXTERNAL_RESULTS_PATH)
    search_payload = _load_phi_search_payload(DEFAULT_PHI_SEARCH_DIR)
    raw_phi_benchmark_mae = float(np.mean(np.abs(benchmark["raw_prediction"][:, 1] - benchmark["raw_truth"][:, 1])))
    phi_eff_benchmark_mae = float(np.mean(np.abs(benchmark["prediction"][:, 1] - benchmark["truth"][:, 1])))
    phi_eff_external_mae = float(np.mean(np.abs(external_eff.posterior_mean[:, 1] - external_eff.truth[:, 1])))
    phi_eff_external_mean_abs_z = float(np.nanmean(np.abs(external_eff.z_score[:, 1])))
    selection_rule = search_payload["selection_rule"]
    return {
        "definition": phi_eff_definition(),
        "direction": {
            "phi_weight": float(PHI_EFF_PHI_WEIGHT),
            "beta_weight": float(PHI_EFF_BETA_WEIGHT),
            "angle_deg": float(np.degrees(np.arctan2(PHI_EFF_BETA_WEIGHT, PHI_EFF_PHI_WEIGHT))),
        },
        "search": {
            "selected": search_payload["best"],
            "global_best": search_payload["global_best"],
            "selection_rule": selection_rule,
        },
        "benchmark": {
            "raw_phi_mae": raw_phi_benchmark_mae,
            "phi_eff_mae": phi_eff_benchmark_mae,
            "phi_eff_r": float(benchmark["per_target_metrics"]["phi_eff"]["pearson_r"]),
        },
        "external": {
            "raw_phi_mae": external_raw["mae"],
            "raw_phi_coverage_90": external_raw["coverage_90"],
            "phi_eff_mae": phi_eff_external_mae,
            "phi_eff_coverage_90": float(external_eff.coverage_90[1]),
            "phi_eff_mean_abs_z": phi_eff_external_mean_abs_z,
        },
    }


def _plot(payload: dict[str, Any], output_path: Path) -> None:
    phi_eff = payload["phi_eff"]
    m_eff = payload["m_eff"]
    m_metrics = m_eff["directional_scan"]["baseline_key_metrics"]

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.55), constrained_layout=True)

    ax = axes[0]
    ax.set_title(r"$\phi_{\rm eff}$ in the $\beta-\phi_\star$ plane")
    ax.set_xlabel(r"$z(\phi_\star)$")
    ax.set_ylabel(r"$z(\beta)$")
    ax.axhline(0.0, color="0.75", lw=0.7)
    ax.axvline(0.0, color="0.75", lw=0.7)
    ax.arrow(0.0, 0.0, PHI_EFF_PHI_WEIGHT, PHI_EFF_BETA_WEIGHT, width=0.010, color=color_for("phi_eff"), length_includes_head=True)
    ax.text(
        0.60,
        -0.85,
        rf"$\phi_{{\rm eff}}={PHI_EFF_PHI_WEIGHT:.3f}\,z(\phi_\star){PHI_EFF_BETA_WEIGHT:+.3f}\,z(\beta)$",
        color=color_for("phi_eff"),
        fontsize=6.9,
    )
    ax.set_xlim(-1.2, 1.2)
    ax.set_ylim(-1.2, 1.2)
    style_axis(ax)

    ax = axes[1]
    x = np.arange(2, dtype=float)
    width = 0.28
    benchmark_vals = [phi_eff["benchmark"]["raw_phi_mae"], phi_eff["benchmark"]["phi_eff_mae"]]
    external_vals = [phi_eff["external"]["raw_phi_mae"], phi_eff["external"]["phi_eff_mae"]]
    cov_vals = [phi_eff["external"]["raw_phi_coverage_90"], phi_eff["external"]["phi_eff_coverage_90"]]
    ax.bar(x - width, benchmark_vals, width=width, color=color_for("benchmark"), label="benchmark MAE")
    ax.bar(x, external_vals, width=width, color=color_for("external"), label="ext256 MAE")
    ax2 = ax.twinx()
    ax2.bar(x + width, cov_vals, width=width, color=color_for("m_eff"), alpha=0.78, label="ext256 cov90")
    ax.set_xticks(x, ["raw " + r"$\phi_\star$", r"$\phi_{\rm eff}$"])
    ax.set_ylabel("MAE")
    ax2.set_ylabel("coverage_90")
    ax.set_title(r"$\phi_{\rm eff}$ stabilizes the normalization-side direction")
    style_axis(ax, grid=False, ygrid=True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_linewidth(0.7)
    ax2.spines["right"].set_color("#4B5563")
    ax2.tick_params(axis="y", which="major", length=3.0, width=0.7, colors="#4B5563", direction="out")
    handles, labels = ax.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(handles + handles2, labels + labels2, frameon=False, fontsize=6.9, loc="upper right")

    ax = axes[2]
    categories = ["raw " + r"$\phi_\star$", "raw logM", r"$m_{\rm eff}$", "orthogonal"]
    values = [
        m_metrics["phi_axis"]["projection_mae"],
        m_metrics["logm_axis"]["projection_mae"],
        m_metrics["m_eff"]["projection_mae"],
        m_metrics["orthogonal"]["projection_mae"],
    ]
    ax.bar(categories, values, color=["#A7ADB5", "#6B7280", color_for("m_eff"), "#F0A36F"])
    ax.set_ylabel("projected normalized MAE")
    ax.set_title(r"$m_{\rm eff}$ remains the mass-side loading direction")
    style_axis(ax, grid=False, ygrid=True)

    add_panel_labels(axes)
    fig.suptitle("Effective directions of the reduced astrophysical manifold", y=1.04)
    save_figure(fig, output_path)


def _write_summary(payload: dict[str, Any], output_path: Path) -> None:
    phi_eff = payload["phi_eff"]
    m_metrics = payload["m_eff"]["directional_scan"]["baseline_key_metrics"]
    lines = [
        "# Effective Direction Summary",
        "",
        "## Main Reading",
        "",
        f"1. The normalization-side headline direction is now selected by a constrained benchmark+external angle search, not by a hand-picked rotation. The chosen direction is `{phi_eff['definition']}`.",
        f"2. Relative to raw `phi_star`, `phi_eff` improves benchmark MAE from `{phi_eff['benchmark']['raw_phi_mae']:.4f}` to `{phi_eff['benchmark']['phi_eff_mae']:.4f}` and external-test MAE from `{phi_eff['external']['raw_phi_mae']:.4f}` to `{phi_eff['external']['phi_eff_mae']:.4f}`.",
        f"3. External-test `coverage_90` is `{phi_eff['external']['phi_eff_coverage_90']:.3f}` and the mean absolute z-score of the transformed posterior is `{phi_eff['external']['phi_eff_mean_abs_z']:.3f}`; the direction is selected within the admissible normalization-side sector rather than allowed to collapse back onto the `beta` axis.",
        f"4. The mass-side story remains unchanged: `m_eff` has the smallest projected normalized MAE (`{m_metrics['m_eff']['projection_mae']:.4f}`), outperforming raw `phi_star` (`{m_metrics['phi_axis']['projection_mae']:.4f}`) and raw `logM` (`{m_metrics['logm_axis']['projection_mae']:.4f}`).",
        "",
        "## Scientific Reading",
        "",
        "`phi_eff` is now a geometry-supported normalization-side effective direction: we search the `beta-phi_star` plane jointly on benchmark and external posterior performance, but only within the physically admissible sector where the direction remains normalization-dominant and beta-compensating. The effective reduced manifold is therefore described by one evolution direction (`beta`), one compensated normalization direction (`phi_eff`), and one mass-side loading direction (`m_eff`).",
        "",
    ]
    output_path.write_text("\n".join(lines), encoding="utf-8")


def generate_effective_direction_package(*, output_dir: Path = DEFAULT_OUTPUT_DIR) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "phi_eff": _collect_phi_eff_comparison(),
        "m_eff": generate_mass_side_effective_direction_package(output_dir=output_dir / "_tmp_m_eff_reference"),
    }
    figure_path = output_dir / "figure_effective_directions.png"
    results_path = output_dir / "effective_direction_results.json"
    summary_path = output_dir / "effective_direction_summary.md"
    _plot(payload, figure_path)
    results_path.write_text(json.dumps(as_serializable(payload), indent=2), encoding="utf-8")
    _write_summary(payload, summary_path)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the effective-direction figure package.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    generate_effective_direction_package(output_dir=args.output_dir)


if __name__ == "__main__":
    main()
