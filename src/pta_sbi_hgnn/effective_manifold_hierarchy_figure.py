from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

from .effective_target_directions import m_eff_definition, phi_eff_definition, target_display_name
from .plot_style import (
    CLASS_COLORS,
    add_panel_labels,
    apply_paper_style,
    color_for,
    save_figure,
    style_axis,
)


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RECOVERED_PATH = (
    ROOT / "outputs" / "reduced_recovered_vs_truth_phi_eff_20260423" / "reduced_recovered_vs_truth_results.json"
)
DEFAULT_RESPONSE_PATH = (
    ROOT / "outputs" / "parameter_response_forecast_phi_eff_20260423" / "parameter_response_results.json"
)
DEFAULT_DIRECTION_PATH = ROOT / "outputs" / "effective_direction_basis_20260423" / "effective_direction_results.json"
DEFAULT_DISTINGUISHABILITY_PATH = (
    ROOT
    / "outputs"
    / "recoverability_distinguishability_20260423"
    / "recoverability_distinguishability_results.json"
)
DEFAULT_POSTERIOR_PATH = (
    ROOT
    / "outputs"
    / "representative_joint_posterior_phi_eff_20260423"
    / "representative_joint_posterior_results.json"
)
DEFAULT_OUTPUT_DIR = ROOT / "outputs" / "effective_manifold_hierarchy_20260424"
apply_paper_style()


HEADLINE_TARGETS = ("beta", "phi_eff", "m_eff")


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _range_ratio(entries: list[dict[str, Any]], metric: str, baseline: float) -> tuple[float, float]:
    values = np.asarray([item["summary"][metric] / max(baseline, 1.0e-300) for item in entries], dtype=float)
    return float(np.min(values)), float(np.max(values))


def _collect_response_evidence(response_payload: dict[str, Any]) -> dict[str, dict[str, float | str]]:
    scans = response_payload["scans"]
    baseline = scans["baseline"]["summary"]
    beta_range = _range_ratio(scans["beta"], "high_frequency_fraction", baseline["high_frequency_fraction"])
    phi_range = _range_ratio(scans["phi_eff"], "integrated_strain_power", baseline["integrated_strain_power"])
    mass_range = _range_ratio(scans["m_eff"], "bright_source_dominance", baseline["bright_source_dominance"])
    return {
        "beta": {
            "observable": "spectral tilt",
            "metric": "high-frequency fraction",
            "min_ratio": beta_range[0],
            "max_ratio": beta_range[1],
        },
        "phi_eff": {
            "observable": "normalization",
            "metric": "integrated strain power",
            "min_ratio": phi_range[0],
            "max_ratio": phi_range[1],
        },
        "m_eff": {
            "observable": "mass loading",
            "metric": "bright-source dominance",
            "min_ratio": mass_range[0],
            "max_ratio": mass_range[1],
        },
    }


def collect_hierarchy_payload(
    *,
    recovered_path: Path = DEFAULT_RECOVERED_PATH,
    response_path: Path = DEFAULT_RESPONSE_PATH,
    direction_path: Path = DEFAULT_DIRECTION_PATH,
    distinguishability_path: Path = DEFAULT_DISTINGUISHABILITY_PATH,
    posterior_path: Path = DEFAULT_POSTERIOR_PATH,
) -> dict[str, Any]:
    recovered = _load_json(recovered_path)
    response = _load_json(response_path)
    direction = _load_json(direction_path)
    distinguishability = _load_json(distinguishability_path)
    posterior = _load_json(posterior_path)

    target_names = list(recovered["benchmark"]["target_names"])
    benchmark_metrics = recovered["benchmark"]["per_target_metrics"]
    coverage = dict(zip(recovered["external"]["target_names"], recovered["external"]["coverage_90"], strict=True))
    response_evidence = _collect_response_evidence(response)
    representative_count = len(posterior["selections"])
    representative_max_abs_z = {
        name: float(
            max(
                abs(item["diagnostics"]["z_score"][target_names.index(name)])
                for item in posterior["selections"]
            )
        )
        for name in target_names
    }

    headline = []
    roles = {
        "beta": "evolution / spectral-shape direction",
        "phi_eff": "compensated normalization-side direction",
        "m_eff": "mass-side loading direction",
    }
    for name in HEADLINE_TARGETS:
        headline.append(
            {
                "name": name,
                "display": target_display_name(name),
                "role": roles[name],
                "benchmark_r": float(benchmark_metrics[name]["pearson_r"]),
                "external_coverage_90": float(coverage[name]),
                "representative_max_abs_z": representative_max_abs_z[name],
                "response": response_evidence[name],
            }
        )

    m_metrics = direction["m_eff"]["directional_scan"]["baseline_key_metrics"]
    supplementary = [
        {
            "name": "raw phi_star",
            "status": "conditional normalization coordinate",
            "reason": "replaced in the headline set by the beta-compensated phi_eff direction",
            "evidence": {
                "benchmark_mae_raw_phi": float(direction["phi_eff"]["benchmark"]["raw_phi_mae"]),
                "benchmark_mae_phi_eff": float(direction["phi_eff"]["benchmark"]["phi_eff_mae"]),
                "external_mae_raw_phi": float(direction["phi_eff"]["external"]["raw_phi_mae"]),
                "external_mae_phi_eff": float(direction["phi_eff"]["external"]["phi_eff_mae"]),
            },
        },
        {
            "name": "raw M_BH_max",
            "status": "conditional mass-side coordinate",
            "reason": "summarized more stably by the mass-side loading direction m_eff",
            "evidence": {
                "projected_nmae_raw_logm": float(m_metrics["logm_axis"]["projection_mae"]),
                "projected_nmae_m_eff": float(m_metrics["m_eff"]["projection_mae"]),
            },
        },
    ]

    frontier = [
        {
            "name": "b_BH",
            "status": "future-sensitive frontier",
            "reason": "not part of the validated headline posterior; tied to higher-order population structure",
        },
        {
            "name": "clustering / anisotropy-like information",
            "status": "future-sensitive frontier",
            "reason": "requires information beyond the current recoverable effective manifold",
        },
    ]

    pairs = []
    for item in distinguishability["pairs"]:
        pair = tuple(item["pair"])
        pairs.append(
            {
                "pair": list(pair),
                "display": f"{target_display_name(pair[0])} - {target_display_name(pair[1])}",
                "distinguishable_fraction": float(item["class_fractions"]["distinguishable"]),
                "boundary_fraction": float(item["class_fractions"]["boundary"]),
                "mixed_fraction": float(item["class_fractions"]["mixed"]),
                "median_distinguishability": float(item["median_distinguishability"]),
            }
        )

    strongest_pair = max(pairs, key=lambda item: item["distinguishable_fraction"])
    return {
        "headline_manifold": headline,
        "supplementary_quantities": supplementary,
        "future_frontier": frontier,
        "pairwise_distinguishability": pairs,
        "strongest_pair": strongest_pair,
        "definitions": {
            "phi_eff": phi_eff_definition(),
            "m_eff": m_eff_definition(),
        },
        "representative_regime_count": representative_count,
        "core_claim": (
            "Current PTA-like data first senses a low-dimensional astrophysical manifold "
            "spanned by beta, phi_eff, and m_eff, not the full raw 4D parameter space."
        ),
    }


def _rounded_box(axis: plt.Axes, xy: tuple[float, float], width: float, height: float, color: str, text: str) -> None:
    patch = FancyBboxPatch(
        xy,
        width,
        height,
        boxstyle="round,pad=0.018,rounding_size=0.025",
        linewidth=1.2,
        edgecolor=color,
        facecolor=color,
        alpha=0.12,
    )
    axis.add_patch(patch)
    axis.text(
        xy[0] + width / 2,
        xy[1] + height / 2,
        text,
        ha="center",
        va="center",
        fontsize=7.6,
        color="#1f2933",
        linespacing=1.18,
    )


def _plot_headline_evidence(axis: plt.Axes, payload: dict[str, Any]) -> None:
    axis.set_title("Headline recoverable manifold", pad=10)
    names = [item["display"] for item in payload["headline_manifold"]]
    y = np.arange(len(names), dtype=float)
    r = np.asarray([item["benchmark_r"] for item in payload["headline_manifold"]], dtype=float)
    cov = np.asarray([item["external_coverage_90"] for item in payload["headline_manifold"]], dtype=float)
    max_z = np.asarray([item["representative_max_abs_z"] for item in payload["headline_manifold"]], dtype=float)
    height = 0.24
    axis.barh(y - height, r, height=height, color=color_for("benchmark"), label="benchmark r")
    axis.barh(y, cov, height=height, color=color_for("external"), label="ext256 coverage_90")
    axis.barh(y + height, max_z, height=height, color="#A7ADB5", label="max |z| in Fig.5")
    axis.axvline(0.9, color="0.55", lw=0.75, ls=(0, (3.0, 2.0)))
    axis.axvline(1.0, color="0.55", lw=0.75)
    axis.set_yticks(y, names)
    axis.set_xlim(0.0, 1.08)
    axis.invert_yaxis()
    axis.set_xlabel("evidence score")
    style_axis(axis, grid=False, xgrid=True)
    axis.legend(
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=0.88,
        fontsize=6.8,
        loc="lower right",
    )
    for index, item in enumerate(payload["headline_manifold"]):
        response = item["response"]
        axis.text(
            0.02,
            index + 0.43,
            f"{response['observable']}: {response['min_ratio']:.2f}-{response['max_ratio']:.2f} x",
            fontsize=6.6,
            color="0.28",
        )


def _plot_hierarchy(axis: plt.Axes, payload: dict[str, Any]) -> None:
    axis.set_title("Astrophysical hierarchy synthesized from Figures 2-6", pad=10)
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.axis("off")
    _rounded_box(
        axis,
        (0.08, 0.68),
        0.84,
        0.21,
        color_for("effective"),
        "Headline recoverable manifold\n"
        r"$\beta$  +  $\phi_{\rm eff}$  +  $m_{\rm eff}$"
        "\nrecoverable, posterior-readable, partly distinguishable",
    )
    _rounded_box(
        axis,
        (0.12, 0.41),
        0.76,
        0.16,
        color_for("beta"),
        "Supplementary / conditional quantities\n"
        r"raw $\phi_\star$, raw $M_{\rm BH,max}$"
        "\ninterpretable through effective directions",
    )
    _rounded_box(
        axis,
        (0.16, 0.16),
        0.68,
        0.14,
        color_for("phi_eff"),
        "Future-sensitive frontier\n"
        r"$b_{\rm BH}$, clustering / anisotropy-like information"
        "\nnot a current headline posterior claim",
    )
    axis.annotate("", xy=(0.50, 0.67), xytext=(0.50, 0.57), arrowprops={"arrowstyle": "-|>", "lw": 1.0, "color": "0.35"})
    axis.annotate("", xy=(0.50, 0.40), xytext=(0.50, 0.30), arrowprops={"arrowstyle": "-|>", "lw": 1.0, "color": "0.35"})
    axis.text(
        0.5,
        0.02,
        "Reading: the raw 4D population space is not the headline object; the effective manifold is.",
        ha="center",
        va="bottom",
        fontsize=6.6,
        color="0.25",
    )


def _plot_distinguishability(axis: plt.Axes, payload: dict[str, Any]) -> None:
    axis.set_title("Which effective planes are opening first?", pad=10)
    pairs = payload["pairwise_distinguishability"]
    labels = [item["display"] for item in pairs]
    y = np.arange(len(labels), dtype=float)
    clear = np.asarray([item["distinguishable_fraction"] for item in pairs], dtype=float)
    boundary = np.asarray([item["boundary_fraction"] for item in pairs], dtype=float)
    mixed = np.asarray([item["mixed_fraction"] for item in pairs], dtype=float)
    axis.barh(y, clear, color=CLASS_COLORS["distinguishable"], label="distinguishable")
    axis.barh(y, boundary, left=clear, color=CLASS_COLORS["boundary"], label="boundary")
    axis.barh(y, mixed, left=clear + boundary, color=CLASS_COLORS["mixed"], label="mixed")
    axis.set_yticks(y, labels)
    axis.set_xlim(0, 1)
    axis.invert_yaxis()
    axis.set_xlabel("fraction of ext256 benchmark samples")
    style_axis(axis, grid=False, xgrid=True)
    axis.legend(frameon=False, fontsize=6.9, loc="lower right")
    strongest = payload["strongest_pair"]
    axis.text(
        0.02,
        0.98,
        f"clearest now: {strongest['display']} ({strongest['distinguishable_fraction']:.3f})",
        transform=axis.transAxes,
        ha="left",
        va="top",
        fontsize=6.8,
        color="#1f2933",
    )


def _plot(payload: dict[str, Any], output_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.75), constrained_layout=True)
    _plot_headline_evidence(axes[0], payload)
    _plot_hierarchy(axes[1], payload)
    _plot_distinguishability(axes[2], payload)
    fig.suptitle(
        "Effective astrophysical manifold hierarchy for current PTA-like data",
        y=1.06,
    )
    add_panel_labels(axes)
    save_figure(fig, output_path)


def _write_summary(payload: dict[str, Any], output_path: Path) -> None:
    lines = [
        "# Effective Manifold Hierarchy Summary",
        "",
        "## Main Reading",
        "",
        "Figure 7 synthesizes Figures 2-6 into a single astrophysical hierarchy.",
        "The current headline object is the low-dimensional manifold spanned by `beta + phi_eff + m_eff`, not the full raw 4D SMBHB population parameter space.",
        "",
        "## Headline Recoverable Manifold",
        "",
    ]
    for item in payload["headline_manifold"]:
        response = item["response"]
        lines.append(
            f"- `{item['name']}`: {item['role']}; benchmark `r = {item['benchmark_r']:.3f}`, "
            f"ext256 `coverage_90 = {item['external_coverage_90']:.3f}`, "
            f"Fig.5 max `|z| = {item['representative_max_abs_z']:.3f}`, "
            f"{response['metric']} response `{response['min_ratio']:.3f}-{response['max_ratio']:.3f} x` baseline."
        )
    lines.extend(
        [
            "",
            "## Supplementary / Conditional Quantities",
            "",
        ]
    )
    for item in payload["supplementary_quantities"]:
        lines.append(f"- `{item['name']}`: {item['status']}; {item['reason']}.")
    lines.extend(
        [
            "",
            "## Future-Sensitive Frontier",
            "",
        ]
    )
    for item in payload["future_frontier"]:
        lines.append(f"- `{item['name']}`: {item['status']}; {item['reason']}.")
    strongest = payload["strongest_pair"]
    lines.extend(
        [
            "",
            "## Distinguishability Reading",
            "",
            f"The clearest currently distinguishable effective plane is `{strongest['display']}`, with distinguishable fraction `{strongest['distinguishable_fraction']:.3f}`.",
            "This supports the hierarchy reading: evolution-side and mass-side loading information are opening most clearly, while normalization-side distinguishability remains more conditional.",
            "",
            "## Core Claim",
            "",
            payload["core_claim"],
            "",
        ]
    )
    output_path.write_text("\n".join(lines), encoding="utf-8")


def generate_effective_manifold_hierarchy_package(
    *,
    recovered_path: Path = DEFAULT_RECOVERED_PATH,
    response_path: Path = DEFAULT_RESPONSE_PATH,
    direction_path: Path = DEFAULT_DIRECTION_PATH,
    distinguishability_path: Path = DEFAULT_DISTINGUISHABILITY_PATH,
    posterior_path: Path = DEFAULT_POSTERIOR_PATH,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = collect_hierarchy_payload(
        recovered_path=recovered_path,
        response_path=response_path,
        direction_path=direction_path,
        distinguishability_path=distinguishability_path,
        posterior_path=posterior_path,
    )
    figure_path = output_dir / "figure_effective_manifold_hierarchy.png"
    summary_path = output_dir / "effective_manifold_hierarchy_summary.md"
    results_path = output_dir / "effective_manifold_hierarchy_results.json"
    _plot(payload, figure_path)
    _write_summary(payload, summary_path)
    results_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Figure 7 effective-manifold / hierarchy package.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    generate_effective_manifold_hierarchy_package(output_dir=args.output_dir)


if __name__ == "__main__":
    main()
