from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.image as mpimg
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle

from .effective_posterior_analysis import as_serializable
from .plot_style import apply_paper_style, color_for, crop_white_margin, save_figure


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = ROOT / "outputs" / "manuscript_figure_redesign_20260424"
RAW_VS_EFFECTIVE_DIR = ROOT / "outputs" / "raw_vs_effective_degeneracy_20260424"
TIME_SCALING_DIR = ROOT / "outputs" / "future_pta_time_scaling_20260424"
POWERLAW_DIR = ROOT / "outputs" / "powerlaw_bridge_20260424"
INFO_GEOMETRY_DIR = ROOT / "outputs" / "effective_basis_information_geometry_20260424"
PHI_TEST_DIR = ROOT / "outputs" / "phi_eff_reparameterization_test_20260424"
apply_paper_style()


def required_input_paths() -> dict[str, Path]:
    return {
        "raw_bad_effective_good": RAW_VS_EFFECTIVE_DIR / "figure_raw_bad_effective_good_corner.png",
        "raw_vs_effective_systematic": RAW_VS_EFFECTIVE_DIR / "figure_systematic_recovery_comparison.png",
        "raw_vs_effective_results": RAW_VS_EFFECTIVE_DIR / "raw_vs_effective_degeneracy_results.json",
        "time_scaling_figure": TIME_SCALING_DIR / "figure_parameter_unlock_trajectory.png",
        "time_scaling_results": TIME_SCALING_DIR / "future_pta_time_scaling_results.json",
        "powerlaw_figure": POWERLAW_DIR / "figure_effective_to_powerlaw_response.png",
        "powerlaw_results": POWERLAW_DIR / "powerlaw_bridge_results.json",
        "information_geometry_results": INFO_GEOMETRY_DIR / "effective_basis_information_geometry_results.json",
        "phi_eff_reparameterization_results": PHI_TEST_DIR / "phi_eff_reparameterization_test_results.json",
    }


def validate_input_paths(paths: dict[str, Path]) -> None:
    missing = [f"{name}: {path}" for name, path in paths.items() if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing manuscript-figure input assets:\n" + "\n".join(missing))


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_metric_bundle(paths: dict[str, Path] | None = None) -> dict[str, Any]:
    input_paths = paths or required_input_paths()
    validate_input_paths(input_paths)
    raw = _load_json(input_paths["raw_vs_effective_results"])
    time_scaling = _load_json(input_paths["time_scaling_results"])
    powerlaw = _load_json(input_paths["powerlaw_results"])
    info = _load_json(input_paths["information_geometry_results"])
    phi_test = _load_json(input_paths["phi_eff_reparameterization_results"])
    return {
        "raw_vs_effective": {
            "contrast_sample_index": raw["contrast_example"]["sample_index"],
            "contrast_raw_max_abs_z": raw["contrast_example"]["raw_max_abs_z"],
            "contrast_effective_max_abs_z": raw["contrast_example"]["effective_max_abs_z"],
            "raw_median_max_abs_z": raw["systematic"]["raw_4d"]["median_sample_max_abs_z"],
            "effective_median_max_abs_z": raw["systematic"]["effective_3d"]["median_sample_max_abs_z"],
            "raw_any_outside_2sigma": raw["systematic"]["raw_4d"]["fraction_any_target_outside_2sigma"],
            "effective_any_outside_2sigma": raw["systematic"]["effective_3d"]["fraction_any_target_outside_2sigma"],
        },
        "information_geometry": {
            "m_eff_precision_alignment": info["summary"]["m_eff_alignment_with_precision_axis"]["median"],
            "phi_eff_precision_alignment": info["summary"]["phi_eff_alignment_with_precision_axis"]["median"],
        },
        "phi_eff_reparameterization": {
            "selected_angle_deg": phi_test["selected_best"]["angle_deg"],
            "selected_nmae": phi_test["selected_best"]["nmae"],
            "selected_coverage_90": phi_test["selected_best"]["coverage_90"],
            "relaxed_angle_deg": phi_test["relaxed_best_reference"]["angle_deg"],
            "relaxed_beta_corr": phi_test["relaxed_best_reference"]["beta_truth_abs_corr"],
        },
        "time_scaling": {
            "beta_m_eff_15yr": time_scaling["anchor_numbers"]["beta_m_eff_distinguishable_fraction_15yr"],
            "beta_m_eff_20yr": time_scaling["anchor_numbers"]["beta_m_eff_distinguishable_fraction_20yr"],
            "beta_m_eff_25yr": time_scaling["anchor_numbers"]["beta_m_eff_distinguishable_fraction_25yr"],
        },
        "powerlaw": {
            "baseline_alpha": powerlaw["baseline"]["powerlaw"]["alpha"],
            "baseline_gamma_cp": powerlaw["baseline"]["powerlaw"]["gamma_cp"],
            "d_gamma_cp_d_beta": powerlaw["response_derivatives"]["beta"]["d_gamma_cp_dx"],
            "d_gamma_cp_d_phi_eff": powerlaw["response_derivatives"]["phi_eff"]["d_gamma_cp_dx"],
            "d_gamma_cp_d_m_eff": powerlaw["response_derivatives"]["m_eff"]["d_gamma_cp_dx"],
        },
    }


def _axis_off(axis: plt.Axes) -> None:
    axis.set_xticks([])
    axis.set_yticks([])
    axis.set_frame_on(False)


def _draw_box(axis: plt.Axes, xy: tuple[float, float], width: float, height: float, title: str, body: str, color: str) -> None:
    rect = Rectangle(xy, width, height, facecolor=color, edgecolor="0.35", linewidth=0.75, alpha=0.92)
    axis.add_patch(rect)
    x, y = xy
    axis.text(x + 0.024, y + height - 0.048, title, fontsize=8.8, weight="bold", va="top", ha="left", color="0.05")
    axis.text(x + 0.024, y + height - 0.118, body, fontsize=6.9, va="top", ha="left", color="0.12", linespacing=1.12)


def build_conceptual_workflow_figure(metrics: dict[str, Any], output_path: Path) -> None:
    fig, axis = plt.subplots(figsize=(12.8, 5.7))
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    _axis_off(axis)
    boxes = [
        (
            (0.04, 0.56),
            0.20,
            0.31,
            "SMBHB population",
            "population coordinates:\n$\\phi_\\star$, $\\beta$,\n$M_{\\rm BH,max}$, $b_{\\rm BH}$\n\nphenomenological\nSMBHB population\nkernel",
            "#DDEBF7",
        ),
        (
            (0.29, 0.56),
            0.20,
            0.31,
            "PTA response filter",
            "strain moments,\nfrequency response,\nposterior covariance,\nfinite source dominance",
            "#E3F0E8",
        ),
        (
            (0.54, 0.56),
            0.20,
            0.31,
            "Effective manifold",
            "headline coordinates:\n$\\beta+\\phi_{\\rm eff}+m_{\\rm eff}$\n\nrecoverable and partly\ndistinguishable",
            "#F7E8D9",
        ),
        (
            (0.79, 0.56),
            0.17,
            0.31,
            "Physical reading",
            "$\\beta$: spectral slope\n$\\phi_{\\rm eff}$: compensated\namplitude direction\n$m_{\\rm eff}$: mass loading /\nbright-source tail",
            "#E9E3F5",
        ),
    ]
    for xy, width, height, title, body, color in boxes:
        _draw_box(axis, xy, width, height, title, body, color)
    for x0, x1 in ((0.245, 0.285), (0.495, 0.535), (0.745, 0.785)):
        axis.add_patch(FancyArrowPatch((x0, 0.695), (x1, 0.695), arrowstyle="-|>", mutation_scale=18, lw=1.4, color="0.25"))

    callouts = [
        (
            0.08,
            0.29,
            "Why not raw 4D?",
            f"raw median max $|z|$ = {metrics['raw_vs_effective']['raw_median_max_abs_z']:.2f}\n"
            f"effective median max $|z|$ = {metrics['raw_vs_effective']['effective_median_max_abs_z']:.2f}\n"
            "raw coordinates remain conditional",
        ),
        (
            0.39,
            0.29,
            "Basis support",
            f"$m_{{\\rm eff}}$ precision alignment = {metrics['information_geometry']['m_eff_precision_alignment']:.3f}\n"
            f"$\\phi_{{\\rm eff}}$ precision alignment = {metrics['information_geometry']['phi_eff_precision_alignment']:.3f}\n"
            "$\\phi_{\\rm eff}$ is supported but not unique",
        ),
        (
            0.69,
            0.29,
            "Forecast bridge",
            f"$\\beta-m_{{\\rm eff}}$ distinguishable fraction:\n15 yr {metrics['time_scaling']['beta_m_eff_15yr']:.3f}"
            f" -> 25 yr {metrics['time_scaling']['beta_m_eff_25yr']:.3f}\n"
            f"baseline $\\gamma_{{\\rm cp}}$ = {metrics['powerlaw']['baseline_gamma_cp']:.3f}",
        ),
    ]
    for x, y, title, body in callouts:
        _draw_box(axis, (x, y), 0.24, 0.23, title, body, "#f7f7f7")
    axis.text(
        0.5,
        0.93,
        "PTA-like observations project SMBHB population physics onto an effective astrophysical manifold",
        ha="center",
        va="center",
        fontsize=11.0,
        weight="bold",
    )
    axis.text(
        0.5,
        0.07,
        "Scientific use: organize what current PTA-like data can recover, what remains conditional, and what future PTA data should sharpen first.",
        ha="center",
        va="center",
        fontsize=7.8,
        color="0.25",
    )
    save_figure(fig, output_path)


def build_money_plot(paths: dict[str, Path], metrics: dict[str, Any], output_path: Path) -> None:
    corner_image = crop_white_margin(mpimg.imread(paths["raw_bad_effective_good"]), pad=8)
    systematic_image = crop_white_margin(mpimg.imread(paths["raw_vs_effective_systematic"]), pad=8)
    fig = plt.figure(figsize=(12.8, 8.6), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 0.95], width_ratios=[1.12, 0.88])
    ax_corner = fig.add_subplot(gs[0, :])
    ax_systematic = fig.add_subplot(gs[1, 0])
    ax_text = fig.add_subplot(gs[1, 1])
    for axis, image in ((ax_corner, corner_image), (ax_systematic, systematic_image)):
        axis.imshow(image)
        axis.axis("off")
    ax_text.axis("off")
    text = "\n".join(
        [
            "Systematic external-test comparison",
            "",
            f"raw 4D median max |z|: {metrics['raw_vs_effective']['raw_median_max_abs_z']:.3f}",
            f"effective 3D median max |z|: {metrics['raw_vs_effective']['effective_median_max_abs_z']:.3f}",
            "",
            f"raw 4D any target >2 sigma: {metrics['raw_vs_effective']['raw_any_outside_2sigma']:.3f}",
            f"effective 3D any target >2 sigma: {metrics['raw_vs_effective']['effective_any_outside_2sigma']:.3f}",
            "",
            "Interpretation",
            "The raw 4D space is a conditional population coordinate system.",
            "The effective 3D space is closer to the current PTA-like observable manifold.",
            "",
            "Boundary",
            "This figure does not promote raw 4D inference to the headline result.",
            "The systematic table, not the illustrative example alone, carries the claim.",
        ]
    )
    ax_text.text(0.02, 0.98, text, va="top", ha="left", fontsize=8.6, linespacing=1.25)
    fig.suptitle("Raw coordinates versus the effective SMBHB manifold", y=1.01)
    save_figure(fig, output_path)


def build_unlock_synthesis(paths: dict[str, Path], metrics: dict[str, Any], output_path: Path) -> None:
    unlock_image = crop_white_margin(mpimg.imread(paths["time_scaling_figure"]), pad=8)
    powerlaw_image = crop_white_margin(mpimg.imread(paths["powerlaw_figure"]), pad=8)
    fig = plt.figure(figsize=(12.8, 8.9), constrained_layout=True)
    gs = fig.add_gridspec(2, 1, height_ratios=[0.95, 1.05])
    ax_unlock = fig.add_subplot(gs[0, 0])
    ax_power = fig.add_subplot(gs[1, 0])
    for axis, image in ((ax_unlock, unlock_image), (ax_power, powerlaw_image)):
        axis.imshow(image)
        axis.axis("off")
    fig.suptitle(
        "Future unlock trajectory and bridge to PTA power-law language",
        y=1.01,
    )
    save_figure(fig, output_path)


def generate_manuscript_figure_redesign_package(output_dir: Path = DEFAULT_OUTPUT_DIR) -> dict[str, Any]:
    paths = required_input_paths()
    metrics = load_metric_bundle(paths)
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "conceptual_workflow": output_dir / "figure_conceptual_workflow_effective_manifold.png",
        "raw_vs_effective_money_plot": output_dir / "figure_raw_vs_effective_money_plot.png",
        "unlock_powerlaw_synthesis": output_dir / "figure_unlock_powerlaw_synthesis.png",
        "summary": output_dir / "manuscript_figure_redesign_summary.md",
        "results": output_dir / "manuscript_figure_redesign_results.json",
    }
    build_conceptual_workflow_figure(metrics, outputs["conceptual_workflow"])
    build_money_plot(paths, metrics, outputs["raw_vs_effective_money_plot"])
    build_unlock_synthesis(paths, metrics, outputs["unlock_powerlaw_synthesis"])
    payload = {
        "input_paths": {key: str(value) for key, value in paths.items()},
        "outputs": {key: str(value) for key, value in outputs.items()},
        "metrics": metrics,
        "main_reading": (
            "The paper-facing figure set now separates the conceptual projection, the raw-vs-effective posterior "
            "comparison, and the future/power-law synthesis. The figures use existing evidence assets only."
        ),
        "claim_scope": "figure redesign only; no retraining, no new posterior calibration, no promotion of raw 4D to headline inference",
    }
    outputs["results"].write_text(json.dumps(as_serializable(payload), indent=2), encoding="utf-8")
    _write_summary(payload, outputs["summary"])
    return payload


def _write_summary(payload: dict[str, Any], path: Path) -> None:
    metrics = payload["metrics"]
    lines = [
        "# Manuscript Figure Redesign Summary",
        "",
        "## Outputs",
        "",
        f"- conceptual workflow: `{payload['outputs']['conceptual_workflow']}`",
        f"- raw-vs-effective money plot: `{payload['outputs']['raw_vs_effective_money_plot']}`",
        f"- unlock/power-law synthesis: `{payload['outputs']['unlock_powerlaw_synthesis']}`",
        "",
        "## Main Reading",
        "",
        payload["main_reading"],
        "",
        "## Quantitative Anchors",
        "",
        f"- raw 4D median max |z|: `{metrics['raw_vs_effective']['raw_median_max_abs_z']:.3f}`",
        f"- effective 3D median max |z|: `{metrics['raw_vs_effective']['effective_median_max_abs_z']:.3f}`",
        f"- m_eff precision-axis alignment: `{metrics['information_geometry']['m_eff_precision_alignment']:.3f}`",
        f"- phi_eff precision-axis alignment: `{metrics['information_geometry']['phi_eff_precision_alignment']:.3f}`",
        f"- beta-m_eff distinguishable fraction: `{metrics['time_scaling']['beta_m_eff_15yr']:.3f}` at 15 yr to `{metrics['time_scaling']['beta_m_eff_25yr']:.3f}` at 25 yr",
        f"- baseline gamma_cp: `{metrics['powerlaw']['baseline_gamma_cp']:.3f}`",
        "",
        "## Scope",
        "",
        payload["claim_scope"],
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate paper-facing manuscript figure redesign assets.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    generate_manuscript_figure_redesign_package(output_dir=args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
