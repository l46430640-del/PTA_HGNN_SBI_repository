from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .config import PopulationConfig, PrototypeConfig, load_config
from .cosmology import build_cosmology_backend
from .effective_posterior_analysis import as_serializable
from .effective_target_directions import load_effective_target_context, phi_eff_definition
from .grid import build_grids
from .parameter_response_effective_figure import phi_eff_track_points
from .parameter_response_figure import DEFAULT_CONFIG_PATH, DEFAULT_EXT_DATASET_PATH, m_eff_track_points
from .population_model import compute_population_terms
from .plot_style import add_panel_labels, apply_paper_style, color_for, save_figure, style_axis


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = ROOT / "outputs" / "powerlaw_bridge_20260424"
SECONDS_PER_YEAR = 365.25 * 24.0 * 3600.0
F_YR_HZ = 1.0 / SECONDS_PER_YEAR
apply_paper_style()


def fit_powerlaw_bridge(frequency_hz: np.ndarray, h_c: np.ndarray, f_ref_hz: float = F_YR_HZ) -> dict[str, float]:
    frequency = np.asarray(frequency_hz, dtype=float)
    strain = np.asarray(h_c, dtype=float)
    mask = (frequency > 0.0) & (strain > 0.0) & np.isfinite(frequency) & np.isfinite(strain)
    if np.count_nonzero(mask) < 2:
        raise ValueError("At least two positive finite frequency/strain points are required.")
    x = np.log(frequency[mask] / float(f_ref_hz))
    y = np.log(strain[mask])
    alpha, log_a = np.polyfit(x, y, deg=1)
    gamma_cp = 3.0 - 2.0 * alpha
    residual = y - (alpha * x + log_a)
    return {
        "A": float(np.exp(log_a)),
        "log10_A": float(log_a / np.log(10.0)),
        "alpha": float(alpha),
        "gamma_cp": float(gamma_cp),
        "rms_log_residual": float(np.sqrt(np.mean(residual**2))),
        "n_frequency_bins": int(np.count_nonzero(mask)),
    }


def _population_config_with(base: PrototypeConfig, **updates: float) -> PrototypeConfig:
    new_population = PopulationConfig(**{**base.population.__dict__, **updates})
    updated = copy.deepcopy(base)
    object.__setattr__(updated, "population", new_population)
    return updated


def _powerlaw_from_config(config: PrototypeConfig) -> dict[str, Any]:
    grids = build_grids(config)
    cosmology = build_cosmology_backend(config.cosmology)
    result = compute_population_terms(config, grids, cosmology)
    h2 = np.asarray(result.diagnostics["second_moment_per_frequency"], dtype=float)
    h_c = np.sqrt(np.maximum(h2, 0.0))
    fit = fit_powerlaw_bridge(grids.frequencies_hz, h_c)
    return {
        "frequency_hz": grids.frequencies_hz,
        "h_c": h_c,
        "second_moment_per_frequency": h2,
        "fit": fit,
    }


def _fit_scan(x_name: str, entries: list[dict[str, Any]]) -> dict[str, float]:
    x = np.asarray([entry[x_name] for entry in entries], dtype=float)
    log_a = np.asarray([entry["powerlaw"]["log10_A"] for entry in entries], dtype=float)
    alpha = np.asarray([entry["powerlaw"]["alpha"] for entry in entries], dtype=float)
    gamma = np.asarray([entry["powerlaw"]["gamma_cp"] for entry in entries], dtype=float)
    return {
        "d_log10_A_dx": float(np.polyfit(x, log_a, deg=1)[0]),
        "d_alpha_dx": float(np.polyfit(x, alpha, deg=1)[0]),
        "d_gamma_cp_dx": float(np.polyfit(x, gamma, deg=1)[0]),
        "log10_A_span": float(np.max(log_a) - np.min(log_a)),
        "alpha_span": float(np.max(alpha) - np.min(alpha)),
        "gamma_cp_span": float(np.max(gamma) - np.min(gamma)),
    }


def build_powerlaw_bridge_payload(
    *,
    config_path: Path = DEFAULT_CONFIG_PATH,
    ext_dataset_path: Path = DEFAULT_EXT_DATASET_PATH,
) -> dict[str, Any]:
    config = load_config(config_path)
    context = load_effective_target_context(ext_dataset_path)
    baseline = _powerlaw_from_config(config)
    baseline_beta = float(config.population.beta)
    baseline_phi = float(config.population.phi_star)
    baseline_mmax = float(config.population.M_BH_max)
    beta_values = np.linspace(2.0, 10.0 / 3.0, 7, dtype=float)
    phi_points = phi_eff_track_points(
        baseline_beta=baseline_beta,
        baseline_phi_star=baseline_phi,
        context=context,
        delta_values=np.linspace(-1.0, 1.0, 7, dtype=float),
    )
    m_points = m_eff_track_points(
        baseline_phi_star=baseline_phi,
        baseline_m_bh_max=baseline_mmax,
        context=context,
        delta_values=np.linspace(-1.0, 1.0, 7, dtype=float),
    )

    scans: dict[str, list[dict[str, Any]]] = {"beta": [], "phi_eff": [], "m_eff": []}
    for beta in beta_values.tolist():
        candidate = _population_config_with(config, beta=float(beta))
        fit = _powerlaw_from_config(candidate)["fit"]
        scans["beta"].append({"beta": float(beta), "powerlaw": fit})
    for point in phi_points:
        candidate = _population_config_with(config, beta=float(point["beta"]), phi_star=float(point["phi_star"]))
        fit = _powerlaw_from_config(candidate)["fit"]
        scans["phi_eff"].append({**point, "powerlaw": fit})
    for point in m_points:
        candidate = _population_config_with(
            config,
            phi_star=float(point["phi_star"]),
            M_BH_max=float(point["M_BH_max"]),
        )
        fit = _powerlaw_from_config(candidate)["fit"]
        scans["m_eff"].append({**point, "powerlaw": fit})

    response_derivatives = {
        "beta": _fit_scan("beta", scans["beta"]),
        "phi_eff": _fit_scan("delta_phi_eff", scans["phi_eff"]),
        "m_eff": _fit_scan("delta_m_eff", scans["m_eff"]),
    }
    return {
        "source_config_path": str(config_path),
        "frequency_reference": {
            "f_yr_hz": F_YR_HZ,
            "note": "A is extrapolated to 1/yr from the implemented low-frequency grid.",
        },
        "bridge_formulae": {
            "h_c": "h_c(f) = A * (f/f_yr)^alpha",
            "gamma_cp": "gamma_cp = 3 - 2*alpha",
            "moment_convention": "h_c^2(f) is identified with the implemented second strain moment per frequency for this local bridge.",
        },
        "baseline": {
            "population": {
                "beta": baseline_beta,
                "phi_star": baseline_phi,
                "M_BH_max": baseline_mmax,
            },
            "powerlaw": baseline["fit"],
            "frequency_hz": baseline["frequency_hz"],
            "h_c": baseline["h_c"],
        },
        "scans": scans,
        "response_derivatives": response_derivatives,
        "phi_eff_definition": phi_eff_definition(),
        "main_reading": (
            "beta maps most directly onto the spectral-index/gamma_cp direction, while phi_eff and m_eff mainly move "
            "the effective amplitude side of the power-law bridge; m_eff also carries bright-source heavy-tail physics "
            "that a single power-law amplitude cannot fully represent."
        ),
        "scope": "local forward-response bridge to PTA power-law language; not a replacement for the SMBHB population model",
    }


def _scan_arrays(entries: list[dict[str, Any]], x_name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x = np.asarray([item[x_name] for item in entries], dtype=float)
    log_a = np.asarray([item["powerlaw"]["log10_A"] for item in entries], dtype=float)
    alpha = np.asarray([item["powerlaw"]["alpha"] for item in entries], dtype=float)
    gamma = np.asarray([item["powerlaw"]["gamma_cp"] for item in entries], dtype=float)
    return x, log_a, alpha, gamma


def _plot(payload: dict[str, Any], output_path: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(12.6, 6.0), constrained_layout=True, sharex="col")
    specs = [
        ("beta", "beta", r"$\beta$"),
        ("phi_eff", "delta_phi_eff", r"$\Delta\phi_{\rm eff}$"),
        ("m_eff", "delta_m_eff", r"$\Delta m_{\rm eff}$"),
    ]
    for column, (scan_key, x_name, x_label) in enumerate(specs):
        x, log_a, alpha, gamma = _scan_arrays(payload["scans"][scan_key], x_name)
        color = color_for(scan_key)
        axes[0, column].plot(x, log_a, marker="o", lw=1.65, color=color)
        axes[0, column].axhline(payload["baseline"]["powerlaw"]["log10_A"], color="0.45", ls=(0, (1.5, 2.0)), lw=0.85)
        axes[0, column].set_title(f"{scan_key} response")
        axes[0, column].set_ylabel(r"$\log_{10}A$")
        style_axis(axes[0, column])

        axes[1, column].plot(x, gamma, marker="s", lw=1.65, color=color)
        axes[1, column].axhline(payload["baseline"]["powerlaw"]["gamma_cp"], color="0.45", ls=(0, (1.5, 2.0)), lw=0.85)
        axes[1, column].set_xlabel(x_label)
        axes[1, column].set_ylabel(r"$\gamma_{\rm cp}=3-2\alpha$")
        style_axis(axes[1, column])
        if np.nanmax(gamma) - np.nanmin(gamma) < 0.02:
            center = float(payload["baseline"]["powerlaw"]["gamma_cp"])
            axes[1, column].set_ylim(center - 0.05, center + 0.05)
    add_panel_labels(axes)
    fig.suptitle("Bridge from effective SMBHB coordinates to PTA power-law language", y=1.04)
    save_figure(fig, output_path)


def _write_summary(payload: dict[str, Any], output_path: Path) -> None:
    baseline = payload["baseline"]["powerlaw"]
    deriv = payload["response_derivatives"]
    lines = [
        "# Traditional Power-law Bridge Summary",
        "",
        "## Scope",
        "",
        "This package maps the current effective SMBHB directions onto the familiar PTA power-law notation as a local forward-response bridge.",
        "It does not replace the astrophysical population model and does not promote a power-law posterior to the headline result.",
        "",
        "## Formulae",
        "",
        "- `h_c(f) = A (f/f_yr)^alpha`",
        "- `gamma_cp = 3 - 2 alpha`",
        "- for this bridge, `h_c^2(f)` is identified with the implemented second strain moment per frequency",
        "",
        "## Baseline Fit",
        "",
        f"- `log10_A = {baseline['log10_A']:.3f}`",
        f"- `alpha = {baseline['alpha']:.3f}`",
        f"- `gamma_cp = {baseline['gamma_cp']:.3f}`",
        f"- RMS log residual across implemented frequency bins: `{baseline['rms_log_residual']:.3e}`",
        "",
        "## Response Derivatives",
        "",
        f"- beta: `d log10_A / d beta = {deriv['beta']['d_log10_A_dx']:.3f}`, `d gamma_cp / d beta = {deriv['beta']['d_gamma_cp_dx']:.3f}`",
        f"- phi_eff: `d log10_A / d phi_eff = {deriv['phi_eff']['d_log10_A_dx']:.3f}`, `d gamma_cp / d phi_eff = {deriv['phi_eff']['d_gamma_cp_dx']:.3f}`",
        f"- m_eff: `d log10_A / d m_eff = {deriv['m_eff']['d_log10_A_dx']:.3f}`, `d gamma_cp / d m_eff = {deriv['m_eff']['d_gamma_cp_dx']:.3f}`",
        "",
        "## Main Reading",
        "",
        payload["main_reading"],
        "",
        "## Boundary",
        "",
        "The amplitude `A` is extrapolated to `f_yr=1/yr` from the implemented low-frequency grid, so the robust use of this result is the local response direction in `(log10 A, gamma_cp)`, not the absolute value of `A` as an observational measurement.",
        "",
    ]
    output_path.write_text("\n".join(lines), encoding="utf-8")


def generate_powerlaw_bridge_package(
    *,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    config_path: Path = DEFAULT_CONFIG_PATH,
    ext_dataset_path: Path = DEFAULT_EXT_DATASET_PATH,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = build_powerlaw_bridge_payload(config_path=config_path, ext_dataset_path=ext_dataset_path)
    _plot(payload, output_dir / "figure_effective_to_powerlaw_response.png")
    _write_summary(payload, output_dir / "powerlaw_bridge_summary.md")
    (output_dir / "powerlaw_bridge_results.json").write_text(
        json.dumps(as_serializable(payload), indent=2),
        encoding="utf-8",
    )
    return payload


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate a local bridge from effective SMBHB coordinates to PTA power-law notation.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--config-path", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--ext-dataset-path", type=Path, default=DEFAULT_EXT_DATASET_PATH)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    generate_powerlaw_bridge_package(
        output_dir=args.output_dir,
        config_path=args.config_path,
        ext_dataset_path=args.ext_dataset_path,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
