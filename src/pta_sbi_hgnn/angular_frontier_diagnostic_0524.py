from __future__ import annotations

import argparse
import csv
import json
import shutil
from dataclasses import replace
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from .config import PopulationConfig, PrototypeConfig, load_config
from .grid import build_grids
from .lss_field import _real_spherical_harmonic_basis, generate_lss_field
from .modulation import apply_lss_modulation, summarize_lss_modulation
from .plot_style import BLUE, GREEN, ORANGE, PURPLE, VERMILLION, apply_paper_style, save_figure, style_axes
from .population_model import compute_population_terms
from .pta_response import build_pulsar_directions, hellings_downs_matrix, isotropic_hd_diagnostic, project_background_map


ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "configs" / "prototype_realism_minimal.yaml"
EXTERNAL_DATASET_PATH = ROOT / "outputs" / "residual_v1_realism_wsl_test_256" / "residual_v1_pilot_dataset.npz"
OUTPUT_DIR = ROOT / "outputs" / "angular_frontier_diagnostic_0524"
REPORT_IMAGE_DIR = ROOT / "reports" / "image"

SEED = 20260525
B_BH_SCAN = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0)
POPULATION_FIELDS = ("phi_star", "epsilon0", "M_BH_max", "beta", "gamma")


def to_jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): to_jsonable(val) for key, val in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(item) for item in value]
    return value


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(to_jsonable(payload), indent=2), encoding="utf-8")


def read_external_population_medians(
    dataset_path: Path,
    base_population: PopulationConfig,
) -> tuple[dict[str, float], dict[str, str]]:
    fallback: dict[str, float] = {name: float(getattr(base_population, name)) for name in POPULATION_FIELDS}
    source: dict[str, str] = {name: "config_default" for name in POPULATION_FIELDS}
    if not dataset_path.exists():
        return fallback, source

    dataset = np.load(dataset_path, allow_pickle=True)
    if "core_parameter_names" not in dataset or "core_parameters" not in dataset:
        return fallback, source

    names = [str(item) for item in np.asarray(dataset["core_parameter_names"]).tolist()]
    values = np.asarray(dataset["core_parameters"], dtype=float)
    medians = dict(fallback)
    for field in POPULATION_FIELDS:
        if field not in names:
            continue
        column = values[:, names.index(field)]
        medians[field] = float(np.nanmedian(column))
        source[field] = "external_median"
    return medians, source


def config_with_population(base_config: PrototypeConfig, medians: dict[str, float], b_bh: float) -> PrototypeConfig:
    population = replace(
        base_config.population,
        phi_star=medians["phi_star"],
        epsilon0=medians["epsilon0"],
        M_BH_max=medians["M_BH_max"],
        beta=medians["beta"],
        gamma=medians["gamma"],
        b_BH=float(b_bh),
    )
    return replace(base_config, seed=SEED, population=population)


def pulsar_directions_from_dataset_or_config(dataset_path: Path, config: PrototypeConfig) -> np.ndarray:
    if dataset_path.exists():
        dataset = np.load(dataset_path, allow_pickle=True)
        if "pulsar_direction_unit_vector" in dataset:
            directions = np.asarray(dataset["pulsar_direction_unit_vector"], dtype=float)
            if directions.ndim == 3:
                return directions[0]
            if directions.ndim == 2:
                return directions
    _, directions = build_pulsar_directions(config.pulsars)
    return directions


def hd_fit_metrics(matrix: np.ndarray, hd_template: np.ndarray) -> dict[str, float]:
    mask = ~np.eye(matrix.shape[0], dtype=bool)
    measured = np.asarray(matrix, dtype=float)[mask]
    template = np.asarray(hd_template, dtype=float)[mask]
    amplitude = float(np.sum(measured * template) / max(np.sum(template**2), 1.0e-30))
    model = amplitude * template
    residual = measured - model
    corr = float(np.corrcoef(measured, model)[0, 1]) if measured.size >= 2 else 1.0
    residual_scatter = float(np.sqrt(np.mean(residual**2)) / max(np.sqrt(np.mean(model**2)), 1.0e-30))
    return {
        "hd_best_fit_amplitude": amplitude,
        "hd_offdiag_correlation": corr,
        "hd_fractional_residual_scatter": residual_scatter,
        "hd_offdiag_rms": float(np.sqrt(np.mean(measured**2))) if measured.size else 0.0,
    }


def low_ell_power_fractions(sky_dirs: np.ndarray, fractional_map: np.ndarray, ell_max: int = 3) -> dict[str, float]:
    basis, metadata = _real_spherical_harmonic_basis(sky_dirs, ell_max)
    centered = np.asarray(fractional_map, dtype=float)
    centered = centered - float(np.mean(centered))
    coefficients, *_ = np.linalg.lstsq(basis, centered, rcond=None)
    power_by_ell: dict[int, float] = {ell: 0.0 for ell in range(1, ell_max + 1)}
    for coefficient, (ell, _m, _kind) in zip(coefficients, metadata, strict=True):
        power_by_ell[ell] += float(coefficient**2)
    total = sum(power_by_ell.values())
    return {
        "dipole_power": power_by_ell.get(1, 0.0),
        "quadrupole_power": power_by_ell.get(2, 0.0),
        "octupole_power": power_by_ell.get(3, 0.0),
        "dipole_fraction": power_by_ell.get(1, 0.0) / max(total, 1.0e-30),
        "quadrupole_fraction": power_by_ell.get(2, 0.0) / max(total, 1.0e-30),
        "octupole_fraction": power_by_ell.get(3, 0.0) / max(total, 1.0e-30),
        "low_ell_power_total": total,
        "low_ell_amplitude": float(np.sqrt(max(total, 0.0))),
    }


def scan_single_bbh(
    config: PrototypeConfig,
    grids: Any,
    lss_delta: np.ndarray,
    pulsar_dirs: np.ndarray,
) -> dict[str, Any]:
    population = compute_population_terms(config, grids)
    local_expected = apply_lss_modulation(population.expected_counts_iso, lss_delta, config.population.b_BH)
    lss_summary = summarize_lss_modulation(
        population.expected_counts_iso,
        local_expected,
        lss_delta,
        config.population.b_BH,
    )

    second_contribution = local_expected * population.source_power_squared[..., None]
    h2_map_per_frequency = np.sum(second_contribution, axis=(1, 2))
    h2_map_total = np.sum(h2_map_per_frequency, axis=0)
    map_mean = float(np.mean(h2_map_total))
    map_denominator = map_mean if map_mean > 0.0 else np.finfo(float).tiny
    fractional_map = h2_map_total / map_denominator - 1.0
    p05, p95 = np.percentile(fractional_map, [5.0, 95.0])

    _, cross_power = project_background_map(h2_map_per_frequency, pulsar_dirs, grids.sky.sky_dirs)
    hd_template = hellings_downs_matrix(pulsar_dirs)
    pair_metrics = hd_fit_metrics(np.sum(cross_power, axis=0), hd_template)

    isotropic_reference = pair_metrics["hd_best_fit_amplitude"] * hd_template
    mask = ~np.eye(hd_template.shape[0], dtype=bool)
    anisotropic_excess = np.sum(cross_power, axis=0)[mask] - isotropic_reference[mask]
    pair_anisotropic_to_hd = float(
        np.sqrt(np.mean(anisotropic_excess**2))
        / max(np.sqrt(np.mean(isotropic_reference[mask] ** 2)), 1.0e-30)
    )

    low_ell = low_ell_power_fractions(grids.sky.sky_dirs, fractional_map, ell_max=3)
    return {
        "b_BH": float(config.population.b_BH),
        "sky_scheme": grids.sky.scheme,
        "sky_mean_preservation_error": float(np.asarray(lss_summary["sky_mean_preservation_error_max"])[0]),
        "lss_modulation_rms": float(np.asarray(lss_summary["mapping_std"])[0]),
        "lss_modulation_min": float(np.asarray(lss_summary["mapping_min"])[0]),
        "lss_modulation_max": float(np.asarray(lss_summary["mapping_max"])[0]),
        "h2_map_fractional_rms": float(np.std(fractional_map)),
        "h2_map_fractional_p05": float(p05),
        "h2_map_fractional_p95": float(p95),
        "h2_map_fractional_p95_minus_p05": float(p95 - p05),
        "h2_map_total": float(np.sum(h2_map_total)),
        "pair_anisotropic_to_hd_rms_ratio": pair_anisotropic_to_hd,
        **pair_metrics,
        **low_ell,
    }


def monotonic_non_decreasing(values: list[float], tolerance: float = 1.0e-12) -> bool:
    return all(next_value + tolerance >= value for value, next_value in zip(values, values[1:], strict=False))


def write_scan_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = [
        "b_BH",
        "sky_mean_preservation_error",
        "lss_modulation_rms",
        "h2_map_fractional_rms",
        "h2_map_fractional_p95_minus_p05",
        "dipole_fraction",
        "quadrupole_fraction",
        "octupole_fraction",
        "low_ell_amplitude",
        "pair_anisotropic_to_hd_rms_ratio",
        "hd_fractional_residual_scatter",
        "hd_offdiag_correlation",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})


def plot_angular_frontier(
    rows: list[dict[str, Any]],
    hd_check: dict[str, Any],
    output_dir: Path,
    report_image_dir: Path | None = REPORT_IMAGE_DIR,
) -> dict[str, str]:
    apply_paper_style()
    mpl.rcParams["mathtext.default"] = "it"

    b = np.asarray([row["b_BH"] for row in rows], dtype=float)
    modulation_rms = np.asarray([row["lss_modulation_rms"] for row in rows], dtype=float)
    h2_rms = np.asarray([row["h2_map_fractional_rms"] for row in rows], dtype=float)
    modulation_growth = modulation_rms / max(float(np.max(modulation_rms)), 1.0e-30)
    h2_growth = h2_rms / max(float(np.max(h2_rms)), 1.0e-30)
    dipole = np.sqrt(np.asarray([row["dipole_power"] for row in rows], dtype=float))
    quadrupole = np.sqrt(np.asarray([row["quadrupole_power"] for row in rows], dtype=float))
    octupole = np.sqrt(np.asarray([row["octupole_power"] for row in rows], dtype=float))
    pair_ratio = np.asarray([row["pair_anisotropic_to_hd_rms_ratio"] for row in rows], dtype=float)
    hd_residual = np.asarray([row["hd_fractional_residual_scatter"] for row in rows], dtype=float)

    fig, axes = plt.subplots(1, 3, figsize=(7.05, 2.55))
    style_axes(axes, grid=True)

    axes[0].plot(b, modulation_growth, marker="o", color=BLUE, label=r"LSS modulation")
    axes[0].plot(b, h2_growth, marker="s", color=GREEN, label=r"$H^{(2)}$ map")
    axes[0].set_xlabel(r"$b_{\mathrm{BH}}$")
    axes[0].set_ylabel(r"value / value at $b_{\mathrm{BH}}=3$")
    axes[0].set_title("Angular response growth")
    axes[0].legend(loc="upper left")

    axes[1].plot(b, dipole, marker="o", color=VERMILLION, label=r"$\ell=1$")
    axes[1].plot(b, quadrupole, marker="s", color=PURPLE, label=r"$\ell=2$")
    axes[1].plot(b, octupole, marker="^", color=ORANGE, label=r"$\ell=3$")
    axes[1].plot(b, pair_ratio, marker="D", color=GREEN, label="pair residual")
    axes[1].set_xlabel(r"$b_{\mathrm{BH}}$")
    axes[1].set_ylabel("amplitude")
    axes[1].set_title("Low-order angular modes")
    axes[1].legend(loc="upper left", ncol=2)

    measured = np.asarray(hd_check["measured_offdiag_normalized"], dtype=float)
    template = np.asarray(hd_check["hd_template_offdiag"], dtype=float)
    axes[2].axline((0.0, 0.0), slope=1.0, color="#4B5563", lw=0.9, ls=(0, (3, 2)))
    axes[2].scatter(template, measured, color=BLUE, s=20, zorder=3)
    lo = float(min(np.min(template), np.min(measured)))
    hi = float(max(np.max(template), np.max(measured)))
    pad = 0.08 * max(hi - lo, 1.0e-6)
    axes[2].set_xlim(lo - pad, hi + pad)
    axes[2].set_ylim(lo - pad, hi + pad)
    axes[2].set_xlabel(r"HD template")
    axes[2].set_ylabel(r"isotropic response")
    axes[2].set_title("Hellings-Downs response")
    axes[2].text(
        0.04,
        0.96,
        rf"$r={hd_check['offdiag_correlation']:.3f}$" + "\n" + rf"fractional RMS={hd_check['fractional_residual_scatter']:.3f}",
        transform=axes[2].transAxes,
        ha="left",
        va="top",
        fontsize=7.0,
    )

    fig.subplots_adjust(left=0.07, right=0.99, bottom=0.23, top=0.83, wspace=0.38)
    output_dir.mkdir(parents=True, exist_ok=True)
    pdf = output_dir / "figure_angular_response.pdf"
    png = output_dir / "figure_angular_response.png"
    save_figure(fig, pdf, dpi=600)

    # Recreate the figure for PNG because save_figure closes the figure.
    fig, axes = plt.subplots(1, 3, figsize=(7.05, 2.55))
    style_axes(axes, grid=True)
    axes[0].plot(b, modulation_growth, marker="o", color=BLUE, label=r"LSS modulation")
    axes[0].plot(b, h2_growth, marker="s", color=GREEN, label=r"$H^{(2)}$ map")
    axes[0].set_xlabel(r"$b_{\mathrm{BH}}$")
    axes[0].set_ylabel(r"value / value at $b_{\mathrm{BH}}=3$")
    axes[0].set_title("Angular response growth")
    axes[0].legend(loc="upper left")
    axes[1].plot(b, dipole, marker="o", color=VERMILLION, label=r"$\ell=1$")
    axes[1].plot(b, quadrupole, marker="s", color=PURPLE, label=r"$\ell=2$")
    axes[1].plot(b, octupole, marker="^", color=ORANGE, label=r"$\ell=3$")
    axes[1].plot(b, pair_ratio, marker="D", color=GREEN, label="pair residual")
    axes[1].set_xlabel(r"$b_{\mathrm{BH}}$")
    axes[1].set_ylabel("amplitude")
    axes[1].set_title("Low-order angular modes")
    axes[1].legend(loc="upper left", ncol=2)
    axes[2].axline((0.0, 0.0), slope=1.0, color="#4B5563", lw=0.9, ls=(0, (3, 2)))
    axes[2].scatter(template, measured, color=BLUE, s=20, zorder=3)
    axes[2].set_xlim(lo - pad, hi + pad)
    axes[2].set_ylim(lo - pad, hi + pad)
    axes[2].set_xlabel(r"HD template")
    axes[2].set_ylabel(r"isotropic response")
    axes[2].set_title("Hellings-Downs response")
    axes[2].text(
        0.04,
        0.96,
        rf"$r={hd_check['offdiag_correlation']:.3f}$" + "\n" + rf"fractional RMS={hd_check['fractional_residual_scatter']:.3f}",
        transform=axes[2].transAxes,
        ha="left",
        va="top",
        fontsize=7.0,
    )
    fig.subplots_adjust(left=0.07, right=0.99, bottom=0.23, top=0.83, wspace=0.38)
    save_figure(fig, png, dpi=600)

    manifest = {
        "pdf": str(pdf),
        "png": str(png),
    }
    if report_image_dir is not None:
        report_pdf = report_image_dir / pdf.name
        report_png = report_image_dir / png.name
        report_image_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(pdf, report_pdf)
        shutil.copy2(png, report_png)
        manifest.update({"report_pdf": str(report_pdf), "report_png": str(report_png)})
    return manifest


def build_hd_convention_check(pulsar_dirs: np.ndarray, sky_dirs: np.ndarray) -> dict[str, Any]:
    diagnostic = isotropic_hd_diagnostic(pulsar_dirs, sky_dirs)
    hd_matrix = hellings_downs_matrix(pulsar_dirs)
    mask = ~np.eye(hd_matrix.shape[0], dtype=bool)
    amplitude = float(np.asarray(diagnostic["fitted_hd_amplitude"])[0])
    measured = np.asarray(diagnostic["measured_isotropic_cross"], dtype=float)
    hd_template_offdiag = hd_matrix[mask]
    measured_normalized = measured[mask] / max(amplitude, 1.0e-30)
    residual = float(np.asarray(diagnostic["offdiag_rms_fractional_residual"])[0])
    status = "validation" if residual <= 0.05 else "convention_diagnostic_only"
    return {
        "status": status,
        "fitted_hd_amplitude": amplitude,
        "offdiag_correlation": float(np.asarray(diagnostic["offdiag_correlation"])[0]),
        "fractional_residual_scatter": residual,
        "hd_template_offdiag": hd_template_offdiag,
        "measured_offdiag_normalized": measured_normalized,
        "note": (
            "The HD panel checks the adopted response convention; residual scatter <= 0.05 is recorded as "
            "a convention validation, while larger scatter is retained as a diagnostic-only comparison."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the angular-frontier diagnostic.")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--external-dataset", type=Path, default=EXTERNAL_DATASET_PATH)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--no-report-copy", action="store_true")
    args = parser.parse_args()
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    config = load_config(args.config)
    medians, median_sources = read_external_population_medians(args.external_dataset, config.population)
    base_scan_config = config_with_population(config, medians, b_bh=0.0)
    grids = build_grids(base_scan_config)
    pulsar_dirs = pulsar_directions_from_dataset_or_config(args.external_dataset, config)

    rng = np.random.default_rng(SEED)
    lss = generate_lss_field(base_scan_config, grids, rng)
    rows = [
        scan_single_bbh(config_with_population(config, medians, b_bh=b_bh), grids, lss.delta, pulsar_dirs)
        for b_bh in B_BH_SCAN
    ]
    hd_check = build_hd_convention_check(pulsar_dirs, grids.sky.sky_dirs)
    figure_manifest = plot_angular_frontier(
        rows,
        hd_check,
        output_dir,
        report_image_dir=None if args.no_report_copy else REPORT_IMAGE_DIR,
    )

    checks = {
        "b0_lss_modulation_rms": rows[0]["lss_modulation_rms"],
        "b0_sky_mean_preservation_error": rows[0]["sky_mean_preservation_error"],
        "lss_modulation_rms_non_decreasing": monotonic_non_decreasing(
            [float(row["lss_modulation_rms"]) for row in rows]
        ),
        "h2_map_fractional_rms_non_decreasing": monotonic_non_decreasing(
            [float(row["h2_map_fractional_rms"]) for row in rows]
        ),
        "hd_check_status": hd_check["status"],
        "hd_fractional_residual_scatter": hd_check["fractional_residual_scatter"],
    }
    payload = {
        "status": "complete",
        "inputs": {
            "config": args.config,
            "external_dataset": args.external_dataset,
            "seed": SEED,
            "b_BH_scan": B_BH_SCAN,
        },
        "population_parameter_medians": medians,
        "population_parameter_sources": median_sources,
        "grid": {
            "frequency_count": int(grids.frequencies_hz.size),
            "redshift_count": int(grids.redshifts.size),
            "mass_count": int(grids.masses_msun.size),
            "sky_pixel_count": int(grids.sky.sky_dirs.shape[0]),
            "sky_scheme": grids.sky.scheme,
        },
        "checks": checks,
        "scan": rows,
        "hd_convention_check": hd_check,
        "figure": figure_manifest,
        "scientific_boundary": (
            "Forward-level angular frontier diagnostic only; b_BH is not added to the posterior target set."
        ),
    }

    write_json(output_dir / "angular_frontier_results.json", payload)
    write_json(output_dir / "hd_convention_check.json", hd_check)
    write_scan_csv(output_dir / "angular_frontier_scan.csv", rows)
    write_json(output_dir / "figure_manifest.json", figure_manifest)
    print(json.dumps(to_jsonable({"result": output_dir / "angular_frontier_results.json", "figure": figure_manifest}), indent=2))


if __name__ == "__main__":
    main()
