from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .config import PopulationConfig, PrototypeConfig, load_config
from .cosmology import build_cosmology_backend
from .effective_target_directions import (
    PHI_EFF_BETA_WEIGHT,
    PHI_EFF_PHI_WEIGHT,
    load_effective_target_context,
    phi_eff_definition,
)
from .grid import build_grids
from .parameter_response_figure import (
    DEFAULT_CONFIG_PATH,
    DEFAULT_EXT_DATASET_PATH,
    MASS_PIVOT_MSUN,
    m_eff_track_points,
    summarize_population_response,
)
from .population_model import compute_population_terms
from .plot_style import add_panel_labels, apply_paper_style, color_for, save_figure, set_shared_legend, style_axis


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = ROOT / "outputs" / "parameter_response_forecast_phi_eff_20260423"
apply_paper_style()


def _response_ratio(value: float, baseline: float) -> float:
    if not np.isfinite(baseline) or baseline == 0.0:
        return np.nan
    return float(value) / float(baseline)


def _population_config_with(base: PrototypeConfig, **updates: float) -> PrototypeConfig:
    new_population = PopulationConfig(**{**base.population.__dict__, **updates})
    updated = copy.deepcopy(base)
    object.__setattr__(updated, "population", new_population)
    return updated


def phi_eff_track_points(
    *,
    baseline_beta: float,
    baseline_phi_star: float,
    context,
    delta_values: np.ndarray,
) -> list[dict[str, float]]:
    direction = np.asarray([PHI_EFF_PHI_WEIGHT, PHI_EFF_BETA_WEIGHT], dtype=float)
    direction /= np.linalg.norm(direction)
    orthogonal = np.asarray([-direction[1], direction[0]], dtype=float)
    baseline_z = np.asarray(
        [
            (baseline_phi_star - context.phi_mean) / context.phi_std,
            (baseline_beta - context.beta_mean) / context.beta_std,
        ],
        dtype=float,
    )
    baseline_t = float(direction @ baseline_z)
    orthogonal_coordinate = float(orthogonal @ baseline_z)
    points: list[dict[str, float]] = []
    for delta in np.asarray(delta_values, dtype=float).tolist():
        target_z = direction * (baseline_t + delta) + orthogonal * orthogonal_coordinate
        phi_star = context.phi_mean + context.phi_std * target_z[0]
        beta = context.beta_mean + context.beta_std * target_z[1]
        points.append(
            {
                "delta_phi_eff": float(delta),
                "phi_star": float(phi_star),
                "beta": float(beta),
            }
        )
    return points


def _build_scan_results(config: PrototypeConfig, *, context_dataset_path: Path = DEFAULT_EXT_DATASET_PATH) -> dict[str, Any]:
    grids = build_grids(config)
    cosmology = build_cosmology_backend(config.cosmology)
    context = load_effective_target_context(context_dataset_path)

    baseline_result = compute_population_terms(config, grids, cosmology)
    baseline_summary = summarize_population_response(baseline_result)

    beta_values = np.linspace(2.0, 10.0 / 3.0, 7, dtype=float)
    phi_eff_points = phi_eff_track_points(
        baseline_beta=config.population.beta,
        baseline_phi_star=config.population.phi_star,
        context=context,
        delta_values=np.linspace(-1.0, 1.0, 7, dtype=float),
    )
    m_eff_points = m_eff_track_points(
        baseline_phi_star=config.population.phi_star,
        baseline_m_bh_max=config.population.M_BH_max,
        context=context,
        delta_values=np.linspace(-1.0, 1.0, 7, dtype=float),
    )

    scans: dict[str, Any] = {
        "baseline": {
            "population": {
                "beta": float(config.population.beta),
                "phi_star": float(config.population.phi_star),
                "M_BH_max": float(config.population.M_BH_max),
            },
            "summary": baseline_summary,
        },
        "beta": [],
        "phi_eff": [],
        "m_eff": [],
        "phi_eff_definition": phi_eff_definition(),
    }

    for beta in beta_values.tolist():
        candidate = _population_config_with(config, beta=float(beta))
        summary = summarize_population_response(compute_population_terms(candidate, grids, cosmology))
        scans["beta"].append({"beta": float(beta), "summary": summary})

    for point in phi_eff_points:
        candidate = _population_config_with(config, beta=float(point["beta"]), phi_star=float(point["phi_star"]))
        summary = summarize_population_response(compute_population_terms(candidate, grids, cosmology))
        scans["phi_eff"].append({**point, "summary": summary})

    for point in m_eff_points:
        candidate = _population_config_with(
            config,
            phi_star=float(point["phi_star"]),
            M_BH_max=float(point["M_BH_max"]),
        )
        summary = summarize_population_response(compute_population_terms(candidate, grids, cosmology))
        scans["m_eff"].append({**point, "summary": summary})
    return scans


def _plot(scans: dict[str, Any], output_path: Path) -> None:
    baseline = scans["baseline"]["summary"]
    metrics = [
        ("integrated_strain_power", "integrated strain power", color_for("phi_eff")),
        ("high_frequency_fraction", "high-frequency fraction", color_for("beta")),
        ("bright_source_dominance", "bright-source dominance", color_for("m_eff")),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.45), constrained_layout=True)
    panel_specs = [
        ("beta", r"$\beta$", r"$\beta$ scan", lambda item: item["beta"]),
        ("phi_eff", r"$\Delta\phi_{\rm eff}$", r"$\Delta\phi_{\rm eff}$ scan", lambda item: item["delta_phi_eff"]),
        ("m_eff", r"$\Delta m_{\rm eff}$", r"$\Delta m_{\rm eff}$ scan", lambda item: item["delta_m_eff"]),
    ]
    for panel_index, (axis, (scan_key, x_label, title, getter)) in enumerate(zip(axes, panel_specs, strict=True)):
        entries = scans[scan_key]
        x_values = np.asarray([getter(item) for item in entries], dtype=float)
        for metric_key, metric_label, color in metrics:
            y_values = np.asarray(
                [_response_ratio(item["summary"][metric_key], baseline[metric_key]) for item in entries],
                dtype=float,
            )
            axis.plot(x_values, y_values, marker="o", lw=1.55, color=color, label=metric_label)
        axis.axhline(1.0, color="0.50", ls=(0, (3.0, 2.0)), lw=0.85)
        axis.set_title(title)
        axis.set_xlabel(x_label)
        if panel_index == 0:
            axis.set_ylabel("response / baseline")
        else:
            axis.set_ylabel("")
        style_axis(axis)
    add_panel_labels(axes)
    set_shared_legend(fig, axes, ncol=3, y=1.04)
    fig.suptitle("Response of the effective astrophysical coordinates", y=1.09)
    save_figure(fig, output_path)


def _write_summary(scans: dict[str, Any], output_path: Path) -> None:
    baseline = scans["baseline"]["summary"]
    beta_entries = scans["beta"]
    phi_entries = scans["phi_eff"]
    m_entries = scans["m_eff"]
    beta_hi = beta_entries[-1]["summary"]["high_frequency_fraction"] / baseline["high_frequency_fraction"]
    beta_lo = beta_entries[0]["summary"]["high_frequency_fraction"] / baseline["high_frequency_fraction"]
    phi_hi = phi_entries[-1]["summary"]["integrated_strain_power"] / baseline["integrated_strain_power"]
    phi_lo = phi_entries[0]["summary"]["integrated_strain_power"] / baseline["integrated_strain_power"]
    m_hi = m_entries[-1]["summary"]["bright_source_dominance"] / baseline["bright_source_dominance"]
    m_lo = m_entries[0]["summary"]["bright_source_dominance"] / baseline["bright_source_dominance"]
    lines = [
        "# Effective Parameter Response Summary",
        "",
        f"- definition: `{scans['phi_eff_definition']}`",
        "",
        "## Main Reading",
        "",
        f"1. `beta` remains the cleanest spectral-tilt direction: the high-frequency fraction changes from `{beta_lo:.3f} x` to `{beta_hi:.3f} x` the baseline.",
        f"2. `phi_eff` is a normalization-side effective direction after removing the part already captured by `beta`: integrated strain power changes from `{phi_lo:.3f} x` to `{phi_hi:.3f} x` the baseline.",
        f"3. `m_eff` remains the mass-side loading direction: bright-source dominance changes from `{m_lo:.3f} x` to `{m_hi:.3f} x` the baseline.",
        "",
        "## Scientific Reading",
        "",
        "`phi_eff` is introduced because the raw `phi_star` axis is conditionally unstable in representative posteriors, whereas the `beta-phi_star` compensated direction is better aligned with what the current PTA-like chain can actually recover.",
        "",
    ]
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def generate_effective_parameter_response_package(
    *,
    config_path: Path = DEFAULT_CONFIG_PATH,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    context_dataset_path: Path = DEFAULT_EXT_DATASET_PATH,
) -> dict[str, Any]:
    config = load_config(config_path)
    scans = _build_scan_results(config, context_dataset_path=context_dataset_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    figure_path = output_dir / "figure_parameter_response.png"
    summary_path = output_dir / "parameter_response_summary.md"
    results_path = output_dir / "parameter_response_results.json"
    _plot(scans, figure_path)
    _write_summary(scans, summary_path)
    payload = {"baseline_config_path": str(config_path), "scans": scans}
    results_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the effective-parameter response figure package.")
    parser.add_argument("--config", type=str, default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--output-dir", type=str, default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--context-dataset", type=str, default=str(DEFAULT_EXT_DATASET_PATH))
    args = parser.parse_args()
    generate_effective_parameter_response_package(
        config_path=Path(args.config),
        output_dir=Path(args.output_dir),
        context_dataset_path=Path(args.context_dataset),
    )


if __name__ == "__main__":
    main()
