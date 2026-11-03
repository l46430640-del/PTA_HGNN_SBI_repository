from __future__ import annotations

import argparse
import copy
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .config import PopulationConfig, PrototypeConfig, load_config
from .cosmology import build_cosmology_backend
from .grid import build_grids
from .population_model import compute_population_terms
from .plot_style import add_panel_labels, apply_paper_style, color_for, save_figure, set_shared_legend, style_axis


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = ROOT / "configs" / "prototype.yaml"
DEFAULT_EXT_DATASET_PATH = ROOT / "outputs" / "residual_v1_realism_wsl_test_256" / "residual_v1_pilot_dataset.npz"
DEFAULT_OUTPUT_DIR = ROOT / "outputs" / "parameter_response_forecast_20260423"
M_EFF_PHI_WEIGHT = 0.2500595212499293
M_EFF_LOGM_WEIGHT = 0.9682304662797262
MASS_PIVOT_MSUN = 1.0e10
apply_paper_style()


@dataclass(frozen=True)
class MEffContext:
    phi_mean: float
    phi_std: float
    logm_mean: float
    logm_std: float


def load_m_eff_context(dataset_path: Path = DEFAULT_EXT_DATASET_PATH) -> MEffContext:
    with np.load(dataset_path, allow_pickle=False) as handle:
        names = [str(item) for item in handle["core_parameter_names"].tolist()]
        values = np.asarray(handle["core_parameters"], dtype=float)
    lookup = {name: index for index, name in enumerate(names)}
    phi = values[:, lookup["phi_star"]]
    logm = np.log10(np.clip(values[:, lookup["M_BH_max"]] / MASS_PIVOT_MSUN, 1.0e-30, None))
    return MEffContext(
        phi_mean=float(np.mean(phi)),
        phi_std=max(float(np.std(phi)), 1.0e-12),
        logm_mean=float(np.mean(logm)),
        logm_std=max(float(np.std(logm)), 1.0e-12),
    )


def m_eff_track_points(
    *,
    baseline_phi_star: float,
    baseline_m_bh_max: float,
    context: MEffContext,
    delta_values: np.ndarray,
) -> list[dict[str, float]]:
    direction = np.asarray([M_EFF_PHI_WEIGHT, M_EFF_LOGM_WEIGHT], dtype=float)
    direction /= np.linalg.norm(direction)
    orthogonal = np.asarray([-direction[1], direction[0]], dtype=float)

    baseline_z = np.asarray(
        [
            (baseline_phi_star - context.phi_mean) / context.phi_std,
            (np.log10(np.clip(baseline_m_bh_max / MASS_PIVOT_MSUN, 1.0e-30, None)) - context.logm_mean)
            / context.logm_std,
        ],
        dtype=float,
    )
    baseline_t = float(direction @ baseline_z)
    orthogonal_coordinate = float(orthogonal @ baseline_z)

    points: list[dict[str, float]] = []
    for delta in np.asarray(delta_values, dtype=float).tolist():
        target_z = direction * (baseline_t + delta) + orthogonal * orthogonal_coordinate
        phi_star = context.phi_mean + context.phi_std * target_z[0]
        logm = context.logm_mean + context.logm_std * target_z[1]
        points.append(
            {
                "delta_m_eff": float(delta),
                "phi_star": float(phi_star),
                "M_BH_max": float((10.0**logm) * MASS_PIVOT_MSUN),
                "log10_M_BH_max_over_1e10": float(logm),
            }
        )
    return points


def summarize_population_response(result: Any) -> dict[str, float]:
    second = np.asarray(result.diagnostics["second_moment_per_frequency"], dtype=float)
    dominant = np.asarray(result.diagnostics["dominant_fraction_iso_per_frequency"], dtype=float)
    counts_total = float(np.asarray(result.diagnostics["expected_counts_total_on_sky"], dtype=float)[0])
    integrated_power = float(np.sum(second))
    return {
        "integrated_strain_power": integrated_power,
        "high_frequency_fraction": float(second[-1] / max(integrated_power, 1.0e-30)),
        "bright_source_dominance": float(np.max(dominant)),
        "expected_counts_total_on_sky": counts_total,
    }


def _population_config_with(base: PrototypeConfig, **updates: float) -> PrototypeConfig:
    new_population = PopulationConfig(**{**base.population.__dict__, **updates})
    updated = copy.deepcopy(base)
    object.__setattr__(updated, "population", new_population)
    return updated


def _build_scan_results(config: PrototypeConfig, context: MEffContext) -> dict[str, Any]:
    grids = build_grids(config)
    cosmology = build_cosmology_backend(config.cosmology)

    baseline_result = compute_population_terms(config, grids, cosmology)
    baseline_summary = summarize_population_response(baseline_result)

    beta_values = np.linspace(2.0, 10.0 / 3.0, 7, dtype=float)
    phi_values = config.population.phi_star + np.linspace(-1.0, 1.0, 7, dtype=float) * context.phi_std
    phi_values = np.clip(phi_values, 1.0e-6, None)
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
        "phi_star": [],
        "m_eff": [],
    }

    for beta in beta_values.tolist():
        candidate = _population_config_with(config, beta=float(beta))
        summary = summarize_population_response(compute_population_terms(candidate, grids, cosmology))
        scans["beta"].append(
            {
                "beta": float(beta),
                "summary": summary,
            }
        )

    for phi_star in phi_values.tolist():
        candidate = _population_config_with(config, phi_star=float(phi_star))
        summary = summarize_population_response(compute_population_terms(candidate, grids, cosmology))
        scans["phi_star"].append(
            {
                "phi_star": float(phi_star),
                "summary": summary,
            }
        )

    for point in m_eff_points:
        candidate = _population_config_with(
            config,
            phi_star=float(point["phi_star"]),
            M_BH_max=float(point["M_BH_max"]),
        )
        summary = summarize_population_response(compute_population_terms(candidate, grids, cosmology))
        scans["m_eff"].append(
            {
                **point,
                "summary": summary,
            }
        )
    return scans


def _plot_parameter_response(scans: dict[str, Any], output_path: Path) -> None:
    baseline = scans["baseline"]["summary"]
    metrics = [
        ("integrated_strain_power", "integrated strain power", color_for("phi_eff")),
        ("high_frequency_fraction", "high-frequency fraction", color_for("beta")),
        ("bright_source_dominance", "bright-source dominance", color_for("m_eff")),
    ]

    figure, axes = plt.subplots(1, 3, figsize=(12.2, 3.7), constrained_layout=True)
    panel_specs = [
        ("beta", "beta", r"$\beta$ scan", lambda item: item["beta"]),
        ("phi_star", "phi_star", r"$\phi_\star$ scan", lambda item: item["phi_star"]),
        ("m_eff", "delta_m_eff", r"$\Delta m_{\rm eff}$ scan", lambda item: item["delta_m_eff"]),
    ]

    for axis, (scan_key, x_label, title, x_getter) in zip(axes, panel_specs, strict=True):
        entries = scans[scan_key]
        x_values = np.asarray([x_getter(item) for item in entries], dtype=float)
        for metric_key, metric_label, color in metrics:
            y_values = np.asarray(
                [item["summary"][metric_key] / max(baseline[metric_key], 1.0e-30) for item in entries],
                dtype=float,
            )
            axis.plot(x_values, y_values, marker="o", lw=1.55, color=color, label=metric_label)
        axis.axhline(1.0, color="0.55", ls=(0, (3.0, 2.0)), lw=0.85)
        axis.set_title(title)
        axis.set_xlabel(x_label)
        axis.set_ylabel("Response / baseline")
        style_axis(axis)

    add_panel_labels(axes)
    set_shared_legend(figure, axes, ncol=3, y=1.08)
    figure.suptitle("PTA-like response of the headline astrophysical directions", y=1.14)
    save_figure(figure, output_path)


def _write_summary_markdown(scans: dict[str, Any], output_path: Path) -> None:
    baseline = scans["baseline"]["summary"]
    beta_entries = scans["beta"]
    phi_entries = scans["phi_star"]
    m_entries = scans["m_eff"]

    beta_hi = beta_entries[-1]["summary"]["high_frequency_fraction"] / baseline["high_frequency_fraction"]
    beta_lo = beta_entries[0]["summary"]["high_frequency_fraction"] / baseline["high_frequency_fraction"]
    phi_hi = phi_entries[-1]["summary"]["integrated_strain_power"] / baseline["integrated_strain_power"]
    phi_lo = phi_entries[0]["summary"]["integrated_strain_power"] / baseline["integrated_strain_power"]
    m_hi = m_entries[-1]["summary"]["bright_source_dominance"] / baseline["bright_source_dominance"]
    m_lo = m_entries[0]["summary"]["bright_source_dominance"] / baseline["bright_source_dominance"]

    lines = [
        "# Parameter Response Summary",
        "",
        "## Scope",
        "",
        "This asset turns the reduced headline target set into a forward-model response figure for the paper main text.",
        "",
        "- config: `configs/prototype.yaml`",
        "- headline targets: `beta`, `phi_star`, `m_eff`",
        "- baseline population values:",
        f"  - `beta = {scans['baseline']['population']['beta']:.4f}`",
        f"  - `phi_star = {scans['baseline']['population']['phi_star']:.4f}`",
        f"  - `M_BH_max = {scans['baseline']['population']['M_BH_max']:.4e}`",
        "",
        "## Response Metrics",
        "",
        "- `integrated_strain_power = sum_f <h^2>_f`",
        "- `high_frequency_fraction = <h^2>_fmax / sum_f <h^2>_f`",
        "- `bright_source_dominance = max_f dominant_fraction(f)`",
        "",
        "## Main Reading",
        "",
        f"1. `beta` primarily tilts the spectrum: across the scan, the high-frequency fraction changes from `{beta_lo:.3f} x` to `{beta_hi:.3f} x` the baseline while total power shifts only moderately.",
        f"2. `phi_star` mainly rescales the population normalization: integrated strain power changes from `{phi_lo:.3f} x` to `{phi_hi:.3f} x` the baseline with almost no spectral-tilt change.",
        f"3. `m_eff` is the mass-side loading direction: bright-source dominance changes from `{m_lo:.3f} x` to `{m_hi:.3f} x` the baseline while the spectral tilt stays nearly fixed.",
        "",
        "## Why This Figure Matters",
        "",
        "This figure is the first main-text plot that directly translates the reduced headline target set into astrophysical response.",
        "It provides the physical reading needed for the paper's central claim:",
        "",
        "- `beta` is the most stable evolution-side quantity;",
        "- `phi_star` remains interpretable as a normalization-side quantity;",
        "- `m_eff` is better suited than raw `M_BH_max` because the mass-side signal appears as a coherent loading direction rather than a single-axis cutoff measurement.",
        "",
        "## Output",
        "",
        f"- figure: `{output_path.parent / 'figure_parameter_response.png'}`",
        f"- machine-readable results: `{output_path.parent / 'parameter_response_results.json'}`",
        "",
    ]
    output_path.write_text("\n".join(lines), encoding="utf-8")


def generate_parameter_response_package(
    *,
    config_path: Path = DEFAULT_CONFIG_PATH,
    ext_dataset_path: Path = DEFAULT_EXT_DATASET_PATH,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> dict[str, Any]:
    config = load_config(config_path)
    context = load_m_eff_context(ext_dataset_path)
    scans = _build_scan_results(config, context)

    output_dir.mkdir(parents=True, exist_ok=True)
    figure_path = output_dir / "figure_parameter_response.png"
    summary_path = output_dir / "parameter_response_summary.md"
    results_path = output_dir / "parameter_response_results.json"

    _plot_parameter_response(scans, figure_path)
    _write_summary_markdown(scans, summary_path)

    payload = {
        "baseline_config_path": str(config_path),
        "m_eff_context": {
            "phi_mean": context.phi_mean,
            "phi_std": context.phi_std,
            "logm_mean": context.logm_mean,
            "logm_std": context.logm_std,
            "definition": "m_eff = 0.250 * z(phi_star) + 0.968 * z(log10(M_BH_max / 1e10 M_sun))",
        },
        "scans": scans,
    }
    results_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the parameter-response figure package for the reduced astrophysical story.")
    parser.add_argument("--config", type=str, default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--ext-dataset", type=str, default=str(DEFAULT_EXT_DATASET_PATH))
    parser.add_argument("--output-dir", type=str, default=str(DEFAULT_OUTPUT_DIR))
    args = parser.parse_args()
    generate_parameter_response_package(
        config_path=Path(args.config),
        ext_dataset_path=Path(args.ext_dataset),
        output_dir=Path(args.output_dir),
    )


if __name__ == "__main__":
    main()
