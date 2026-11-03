from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .config import PopulationConfig, PrototypeConfig, load_config
from .cosmology import build_cosmology_backend
from .grid import build_grids
from .parameter_response_figure import (
    DEFAULT_EXT_DATASET_PATH,
    MASS_PIVOT_MSUN,
    M_EFF_LOGM_WEIGHT,
    M_EFF_PHI_WEIGHT,
    load_m_eff_context,
    summarize_population_response,
)
from .population_model import compute_population_terms
from .plot_style import add_panel_labels, apply_paper_style, color_for, save_figure, style_axis


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = ROOT / "configs" / "prototype.yaml"
DEFAULT_BASELINE_RESULTS_PATH = ROOT / "outputs" / "sbi_4d_external_test_wsl_256_bal_cdf0p25_z0p01" / "external_test_results.json"
DEFAULT_SUPPORTFIX_RESULTS_PATH = (
    ROOT / "outputs" / "sbi_4d_external_test_wsl_256_18432_supportfix_v1_bal_cdf0p25_z0p01" / "external_test_results.json"
)
DEFAULT_OUTPUT_DIR = ROOT / "outputs" / "mass_side_effective_direction_20260423"
apply_paper_style()


def _population_config_with(base: PrototypeConfig, **updates: float) -> PrototypeConfig:
    new_population = PopulationConfig(**{**base.population.__dict__, **updates})
    updated = copy.deepcopy(base)
    object.__setattr__(updated, "population", new_population)
    return updated


def _load_external_plane(results_path: Path) -> dict[str, np.ndarray]:
    obj = json.loads(results_path.read_text(encoding="utf-8"))
    names = list(obj["target_names"])
    truth = np.asarray(obj["posterior_examples"]["truth"], dtype=float)
    pred = np.asarray(obj["posterior_examples"]["posterior_mean"], dtype=float)
    lookup = {name: idx for idx, name in enumerate(names)}
    phi_truth = truth[:, lookup["phi_star"]]
    logm_truth = np.log10(np.clip(truth[:, lookup["M_BH_max"]] / MASS_PIVOT_MSUN, 1.0e-30, None))
    phi_pred = pred[:, lookup["phi_star"]]
    logm_pred = np.log10(np.clip(pred[:, lookup["M_BH_max"]] / MASS_PIVOT_MSUN, 1.0e-30, None))
    return {
        "phi_truth": phi_truth,
        "logm_truth": logm_truth,
        "phi_pred": phi_pred,
        "logm_pred": logm_pred,
    }


def _z_plane(phi: np.ndarray, logm: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mean = np.asarray([float(np.mean(phi)), float(np.mean(logm))], dtype=float)
    std = np.asarray([max(float(np.std(phi)), 1.0e-12), max(float(np.std(logm)), 1.0e-12)], dtype=float)
    z = np.column_stack([(phi - mean[0]) / std[0], (logm - mean[1]) / std[1]])
    return z, mean, std, np.asarray([M_EFF_PHI_WEIGHT, M_EFF_LOGM_WEIGHT], dtype=float)


def directional_projection_metrics(
    truth_z: np.ndarray,
    pred_z: np.ndarray,
    *,
    theta_grid: np.ndarray,
) -> dict[str, np.ndarray]:
    maes: list[float] = []
    corrs: list[float] = []
    for theta in theta_grid.tolist():
        direction = np.asarray([math.cos(theta), math.sin(theta)], dtype=float)
        truth_proj = truth_z @ direction
        pred_proj = pred_z @ direction
        maes.append(float(np.mean(np.abs(pred_proj - truth_proj))))
        corrs.append(float(np.corrcoef(pred_proj, truth_proj)[0, 1]))
    return {
        "theta_rad": np.asarray(theta_grid, dtype=float),
        "theta_deg": np.asarray(theta_grid, dtype=float) * 180.0 / math.pi,
        "projection_mae": np.asarray(maes, dtype=float),
        "projection_corr": np.asarray(corrs, dtype=float),
    }


def _track_points(
    *,
    baseline_phi_star: float,
    baseline_m_bh_max: float,
    context_mean: np.ndarray,
    context_std: np.ndarray,
    direction: np.ndarray,
    orthogonal: np.ndarray,
    delta_values: np.ndarray,
    move_along: str,
) -> list[dict[str, float]]:
    baseline_z = np.asarray(
        [
            (baseline_phi_star - context_mean[0]) / context_std[0],
            (np.log10(np.clip(baseline_m_bh_max / MASS_PIVOT_MSUN, 1.0e-30, None)) - context_mean[1]) / context_std[1],
        ],
        dtype=float,
    )
    base_t = float(direction @ baseline_z)
    base_o = float(orthogonal @ baseline_z)
    points: list[dict[str, float]] = []
    for delta in np.asarray(delta_values, dtype=float).tolist():
        if move_along == "m_eff":
            target_z = direction * (base_t + delta) + orthogonal * base_o
        else:
            target_z = direction * base_t + orthogonal * (base_o + delta)
        phi_star = float(context_mean[0] + context_std[0] * target_z[0])
        logm = float(context_mean[1] + context_std[1] * target_z[1])
        points.append(
            {
                "delta": float(delta),
                "phi_star": phi_star,
                "log10_M_BH_max_over_1e10": logm,
                "M_BH_max": float((10.0**logm) * MASS_PIVOT_MSUN),
            }
        )
    return points


def _track_loading(config: PrototypeConfig, *, points: list[dict[str, float]]) -> list[dict[str, float]]:
    grids = build_grids(config)
    cosmology = build_cosmology_backend(config.cosmology)
    outputs: list[dict[str, float]] = []
    for point in points:
        candidate = _population_config_with(
            config,
            phi_star=float(point["phi_star"]),
            M_BH_max=float(point["M_BH_max"]),
        )
        summary = summarize_population_response(compute_population_terms(candidate, grids, cosmology))
        outputs.append({**point, **summary})
    return outputs


def _normalize_direction(direction: np.ndarray) -> np.ndarray:
    vector = np.asarray(direction, dtype=float)
    return vector / np.linalg.norm(vector)


def _angle_deg(direction: np.ndarray) -> float:
    return float(math.degrees(math.atan2(direction[1], direction[0])))


def _key_metrics(truth_z: np.ndarray, pred_z: np.ndarray, direction: np.ndarray) -> dict[str, float]:
    truth_proj = truth_z @ direction
    pred_proj = pred_z @ direction
    return {
        "projection_mae": float(np.mean(np.abs(pred_proj - truth_proj))),
        "projection_corr": float(np.corrcoef(pred_proj, truth_proj)[0, 1]),
    }


def _plot_figure(package: dict[str, Any], output_path: Path) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(12.6, 4.0), constrained_layout=True)

    # Panel A: geometry in z plane.
    geometry = package["geometry"]
    axis = axes[0]
    truth_z = np.asarray(geometry["truth_z"], dtype=float)
    baseline_z = np.asarray(geometry["baseline_z"], dtype=float)
    axis.scatter(truth_z[:, 0], truth_z[:, 1], s=13, alpha=0.32, color=color_for("effective"), edgecolors="none", rasterized=True)
    axis.scatter([baseline_z[0]], [baseline_z[1]], s=60, color="black", marker="x", label="Baseline")
    for label, color, vector in [
        (r"$m_{\rm eff}$", color_for("m_eff"), np.asarray(geometry["m_eff_direction"], dtype=float)),
        ("raw logM axis", color_for("raw"), np.asarray(geometry["logm_axis"], dtype=float)),
        ("orthogonal", "#7E57C2", np.asarray(geometry["orthogonal_direction"], dtype=float)),
    ]:
        axis.arrow(
            baseline_z[0],
            baseline_z[1],
            1.15 * vector[0],
            1.15 * vector[1],
            width=0.015,
            head_width=0.10,
            head_length=0.12,
            length_includes_head=True,
            color=color,
            alpha=0.95,
            label=label,
        )
    axis.set_xlabel(r"$z(\phi_\star)$")
    axis.set_ylabel(r"$z(\log_{10}(M_{\rm BH,max}/10^{10} M_\odot))$")
    axis.set_title("Mass-side geometry in the external benchmark")
    style_axis(axis)
    axis.legend(frameon=False, fontsize=9, loc="upper left")

    # Panel B: recoverability by direction.
    axis = axes[1]
    baseline_curve = package["directional_scan"]["baseline"]
    supportfix_curve = package["directional_scan"]["supportfix"]
    axis.plot(baseline_curve["theta_deg"], baseline_curve["projection_mae"], lw=1.65, color=color_for("effective"), label="Canonical baseline")
    axis.plot(supportfix_curve["theta_deg"], supportfix_curve["projection_mae"], lw=1.45, color=color_for("phi_eff"), label="Failed supportfix candidate")
    for x, color, label in [
        (geometry["m_eff_angle_deg"], color_for("m_eff"), r"$m_{\rm eff}$"),
        (90.0, color_for("raw"), "raw logM"),
        (0.0, "#7f7f7f", r"$\phi_\star$"),
    ]:
        axis.axvline(x, color=color, ls="--", lw=1.2, alpha=0.9, label=label)
    axis.set_xlabel("Direction angle in z-plane [deg]")
    axis.set_ylabel("Projected normalized MAE")
    axis.set_title("Recoverability prefers the mass-side effective direction")
    style_axis(axis)
    axis.legend(frameon=False, fontsize=8, loc="upper left")

    # Panel C: physical loading along m_eff vs orthogonal direction.
    axis = axes[2]
    baseline_summary = package["loading"]["baseline_summary"]
    for track_key, color in [("m_eff_track", color_for("m_eff")), ("orthogonal_track", "#7E57C2")]:
        entries = package["loading"][track_key]
        delta = np.asarray([item["delta"] for item in entries], dtype=float)
        integrated = np.asarray([item["integrated_strain_power"] / baseline_summary["integrated_strain_power"] for item in entries])
        dominance = np.asarray([item["bright_source_dominance"] / baseline_summary["bright_source_dominance"] for item in entries])
        axis.plot(delta, integrated, lw=2.2, color=color, label=f"{track_key.replace('_', ' ')}: total power")
        axis.plot(delta, dominance, lw=2.0, ls="--", color=color, label=f"{track_key.replace('_', ' ')}: bright-source dominance")
    axis.axhline(1.0, color="0.55", ls=(0, (3.0, 2.0)), lw=0.85)
    axis.set_xlabel(r"Displacement in standardized mass-side plane")
    axis.set_ylabel("Response / baseline")
    axis.set_title("m_eff tracks the mass-side loading of the signal")
    style_axis(axis)
    axis.legend(frameon=False, fontsize=7.5, loc="upper left")

    add_panel_labels(axes)
    figure.suptitle("Mass-side effective direction of the PTA-like benchmark", y=1.05)
    save_figure(figure, output_path)


def _write_summary(package: dict[str, Any], output_path: Path) -> None:
    geometry = package["geometry"]
    baseline_metrics = package["directional_scan"]["baseline_key_metrics"]
    supportfix_metrics = package["directional_scan"]["supportfix_key_metrics"]
    loading = package["loading"]
    m_track = loading["m_eff_track"]
    o_track = loading["orthogonal_track"]
    lines = [
        "# Mass-Side Effective Direction Summary",
        "",
        "## Scope",
        "",
        "This asset turns the mass-side headline quantity `m_eff` into a paper-grade geometry figure.",
        "",
        "- baseline config: `configs/prototype.yaml`",
        "- external recoverability source: `outputs/sbi_4d_external_test_wsl_256_bal_cdf0p25_z0p01/external_test_results.json`",
        "- failed-candidate comparison: `outputs/sbi_4d_external_test_wsl_256_18432_supportfix_v1_bal_cdf0p25_z0p01/external_test_results.json`",
        "",
        "## Direction Definition",
        "",
        f"- `m_eff = {M_EFF_PHI_WEIGHT:.3f} * z(phi_star) + {M_EFF_LOGM_WEIGHT:.3f} * z(log10(M_BH_max / 1e10 M_sun))`",
        f"- mass-side direction angle: `{geometry['m_eff_angle_deg']:.2f} deg`",
        f"- raw `log10(M_BH_max)` axis angle: `90.00 deg`",
        f"- orthogonal direction angle: `{geometry['orthogonal_angle_deg']:.2f} deg`",
        "",
        "## Recoverability Reading",
        "",
        f"1. On the canonical external benchmark, the best projection angle is `{geometry['baseline_best_angle_deg']:.2f} deg`, essentially identical to the adopted `m_eff` direction.",
        f"2. Along `m_eff`, projected normalized MAE is `{baseline_metrics['m_eff']['projection_mae']:.4f}`, better than raw `phi_star` (`{baseline_metrics['phi_axis']['projection_mae']:.4f}`) and slightly better than raw `logM` (`{baseline_metrics['logm_axis']['projection_mae']:.4f}`).",
        f"3. Even on the failed supportfix candidate, `m_eff` remains close to the best recoverable mass-side direction: `{supportfix_metrics['m_eff']['projection_mae']:.4f}` vs raw `phi_star` `{supportfix_metrics['phi_axis']['projection_mae']:.4f}`.",
        "",
        "## Physical Reading",
        "",
        f"1. Moving along `m_eff` changes integrated strain power from `{m_track[0]['integrated_strain_power'] / loading['baseline_summary']['integrated_strain_power']:.3f} x` to `{m_track[-1]['integrated_strain_power'] / loading['baseline_summary']['integrated_strain_power']:.3f} x` the baseline.",
        f"2. Along the same direction, bright-source dominance changes from `{m_track[0]['bright_source_dominance'] / loading['baseline_summary']['bright_source_dominance']:.3f} x` to `{m_track[-1]['bright_source_dominance'] / loading['baseline_summary']['bright_source_dominance']:.3f} x` the baseline.",
        f"3. The orthogonal direction is more weakly aligned with recoverability: its projected normalized MAE is `{baseline_metrics['orthogonal']['projection_mae']:.4f}` on the canonical benchmark.",
        "",
        "## Scientific Claim Supported By This Figure",
        "",
        "This figure supports the mass-side part of the paper's headline claim:",
        "",
        "- current PTA-like information does not first recover a raw cutoff parameter;",
        "- instead, it first recovers a coherent mass-side loading direction;",
        "- `m_eff` is the current fixed expression of that direction.",
        "",
        "## Output",
        "",
        f"- figure: `{package['figure_path']}`",
        f"- machine-readable results: `{package['results_path']}`",
        "",
    ]
    output_path.write_text("\n".join(lines), encoding="utf-8")


def generate_mass_side_effective_direction_package(
    *,
    config_path: Path = DEFAULT_CONFIG_PATH,
    baseline_results_path: Path = DEFAULT_BASELINE_RESULTS_PATH,
    supportfix_results_path: Path = DEFAULT_SUPPORTFIX_RESULTS_PATH,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> dict[str, Any]:
    config = load_config(config_path)
    context = load_m_eff_context(DEFAULT_EXT_DATASET_PATH)
    baseline_plane = _load_external_plane(baseline_results_path)
    supportfix_plane = _load_external_plane(supportfix_results_path)

    truth_z, mean, std, raw_direction = _z_plane(baseline_plane["phi_truth"], baseline_plane["logm_truth"])
    pred_baseline = np.column_stack(
        [
            (baseline_plane["phi_pred"] - mean[0]) / std[0],
            (baseline_plane["logm_pred"] - mean[1]) / std[1],
        ]
    )
    supportfix_truth_z = np.column_stack(
        [
            (supportfix_plane["phi_truth"] - mean[0]) / std[0],
            (supportfix_plane["logm_truth"] - mean[1]) / std[1],
        ]
    )
    pred_supportfix = np.column_stack(
        [
            (supportfix_plane["phi_pred"] - mean[0]) / std[0],
            (supportfix_plane["logm_pred"] - mean[1]) / std[1],
        ]
    )

    m_eff_direction = _normalize_direction(raw_direction)
    orthogonal = _normalize_direction(np.asarray([-m_eff_direction[1], m_eff_direction[0]], dtype=float))
    phi_axis = np.asarray([1.0, 0.0], dtype=float)
    logm_axis = np.asarray([0.0, 1.0], dtype=float)
    baseline_z = np.asarray(
        [
            (config.population.phi_star - mean[0]) / std[0],
            (np.log10(config.population.M_BH_max / MASS_PIVOT_MSUN) - mean[1]) / std[1],
        ],
        dtype=float,
    )

    theta_grid = np.linspace(0.0, math.pi, 721, dtype=float)
    baseline_scan = directional_projection_metrics(truth_z, pred_baseline, theta_grid=theta_grid)
    supportfix_scan = directional_projection_metrics(supportfix_truth_z, pred_supportfix, theta_grid=theta_grid)
    baseline_best_idx = int(np.argmin(baseline_scan["projection_mae"]))
    supportfix_best_idx = int(np.argmin(supportfix_scan["projection_mae"]))

    delta_values = np.linspace(-1.0, 1.0, 7, dtype=float)
    m_track_points = _track_points(
        baseline_phi_star=config.population.phi_star,
        baseline_m_bh_max=config.population.M_BH_max,
        context_mean=mean,
        context_std=std,
        direction=m_eff_direction,
        orthogonal=orthogonal,
        delta_values=delta_values,
        move_along="m_eff",
    )
    orth_track_points = _track_points(
        baseline_phi_star=config.population.phi_star,
        baseline_m_bh_max=config.population.M_BH_max,
        context_mean=mean,
        context_std=std,
        direction=m_eff_direction,
        orthogonal=orthogonal,
        delta_values=delta_values,
        move_along="orthogonal",
    )
    baseline_summary = summarize_population_response(
        compute_population_terms(config, build_grids(config), build_cosmology_backend(config.cosmology))
    )
    m_track = _track_loading(config, points=m_track_points)
    orth_track = _track_loading(config, points=orth_track_points)

    package = {
        "geometry": {
            "truth_z": truth_z.tolist(),
            "baseline_z": baseline_z.tolist(),
            "mean": mean.tolist(),
            "std": std.tolist(),
            "m_eff_direction": m_eff_direction.tolist(),
            "orthogonal_direction": orthogonal.tolist(),
            "phi_axis": phi_axis.tolist(),
            "logm_axis": logm_axis.tolist(),
            "m_eff_angle_deg": _angle_deg(m_eff_direction),
            "orthogonal_angle_deg": _angle_deg(orthogonal),
            "baseline_best_angle_deg": float(baseline_scan["theta_deg"][baseline_best_idx]),
            "supportfix_best_angle_deg": float(supportfix_scan["theta_deg"][supportfix_best_idx]),
        },
        "directional_scan": {
            "baseline": {key: value.tolist() for key, value in baseline_scan.items()},
            "supportfix": {key: value.tolist() for key, value in supportfix_scan.items()},
            "baseline_key_metrics": {
                "m_eff": _key_metrics(truth_z, pred_baseline, m_eff_direction),
                "orthogonal": _key_metrics(truth_z, pred_baseline, orthogonal),
                "phi_axis": _key_metrics(truth_z, pred_baseline, phi_axis),
                "logm_axis": _key_metrics(truth_z, pred_baseline, logm_axis),
            },
            "supportfix_key_metrics": {
                "m_eff": _key_metrics(supportfix_truth_z, pred_supportfix, m_eff_direction),
                "orthogonal": _key_metrics(supportfix_truth_z, pred_supportfix, orthogonal),
                "phi_axis": _key_metrics(supportfix_truth_z, pred_supportfix, phi_axis),
                "logm_axis": _key_metrics(supportfix_truth_z, pred_supportfix, logm_axis),
            },
        },
        "loading": {
            "baseline_summary": baseline_summary,
            "m_eff_track": m_track,
            "orthogonal_track": orth_track,
        },
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    figure_path = output_dir / "figure_mass_side_effective_direction.png"
    results_path = output_dir / "mass_side_effective_direction_results.json"
    summary_path = output_dir / "mass_side_effective_direction_summary.md"
    package["figure_path"] = str(figure_path)
    package["results_path"] = str(results_path)
    _plot_figure(package, figure_path)
    results_path.write_text(json.dumps(package, indent=2), encoding="utf-8")
    _write_summary(package, summary_path)
    return package


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the Figure 3 mass-side effective direction package.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    generate_mass_side_effective_direction_package(output_dir=args.output_dir)


if __name__ == "__main__":
    main()
