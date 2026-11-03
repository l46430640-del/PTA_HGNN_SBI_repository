from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import math
import shutil
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from .config import PopulationConfig, load_config
from .grid import build_grids
from .heavy_asset_recovery_0522 import EXTERNAL_DATASET_PATH, ROOT
from .population_model import compute_population_terms


OUTPUT_DIR = ROOT / "outputs" / "meff_mass_bin_attribution_0523"
REPORT_IMAGE_DIR = ROOT / "reports" / "image"
BASE_CONFIG_PATH = ROOT / "configs" / "prototype_realism_minimal.yaml"
TARGET_CONTEXT_PATH = ROOT / "outputs" / "direction_and_basis_audit_0522" / "target_context.json"
BOOTSTRAP_REPLICATES = 10_000
BOOTSTRAP_SEED = 20260524
MASS_PIVOT_MSUN = 1.0e10
M_EFF_PHI_WEIGHT = 0.2500595212499293
M_EFF_LOGM_WEIGHT = 0.9682304662797262


def apply_style() -> None:
    mpl.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "mathtext.fontset": "dejavusans",
            "mathtext.default": "it",
            "font.size": 8.0,
            "axes.titlesize": 8.6,
            "axes.labelsize": 8.0,
            "xtick.labelsize": 7.2,
            "ytick.labelsize": 7.2,
            "legend.fontsize": 7.0,
            "axes.edgecolor": "#596170",
            "axes.labelcolor": "#151515",
            "xtick.color": "#596170",
            "ytick.color": "#596170",
            "text.color": "#151515",
            "axes.linewidth": 0.65,
            "xtick.major.width": 0.65,
            "ytick.major.width": 0.65,
            "xtick.major.size": 2.7,
            "ytick.major.size": 2.7,
            "xtick.minor.size": 1.6,
            "ytick.minor.size": 1.6,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.minor.visible": True,
            "ytick.minor.visible": True,
            "grid.color": "#E8EBF0",
            "grid.linewidth": 0.45,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def to_jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(item) for item in value]
    return value


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(to_jsonable(payload), indent=2, ensure_ascii=False), encoding="utf-8")


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as handle:
        return {key: handle[key] for key in handle.files}


def core_lookup(arrays: dict[str, np.ndarray]) -> dict[str, int]:
    return {str(name): index for index, name in enumerate(arrays["core_parameter_names"].tolist())}


def compute_meff(core_parameters: np.ndarray, lookup: dict[str, int], context: dict[str, Any]) -> np.ndarray:
    phi = core_parameters[:, lookup["phi_star"]]
    ell_m = np.log10(np.clip(core_parameters[:, lookup["M_BH_max"]] / MASS_PIVOT_MSUN, 1.0e-30, None))
    z_phi = (phi - float(context["phi_star_mean"])) / float(context["phi_star_std"])
    z_ell = (ell_m - float(context["ell_M_mean"])) / float(context["ell_M_std"])
    return M_EFF_PHI_WEIGHT * z_phi + M_EFF_LOGM_WEIGHT * z_ell


def config_with_population(base_config: Any, overrides: dict[str, float]) -> Any:
    allowed = set(PopulationConfig.__dataclass_fields__.keys())
    population_updates = {key: float(value) for key, value in overrides.items() if key in allowed}
    population = dataclasses.replace(base_config.population, **population_updates)
    return dataclasses.replace(base_config, population=population)


def compute_sample_moments(core_parameters: np.ndarray, lookup: dict[str, int]) -> dict[str, Any]:
    base_config = load_config(BASE_CONFIG_PATH)
    grids = build_grids(base_config)
    names = list(lookup.keys())
    second_by_mass = np.zeros((core_parameters.shape[0], grids.masses_msun.size), dtype=float)
    fourth_by_mass = np.zeros_like(second_by_mass)
    second_total = np.zeros(core_parameters.shape[0], dtype=float)
    fourth_total = np.zeros(core_parameters.shape[0], dtype=float)
    total_consistency_error = np.zeros((core_parameters.shape[0], 2), dtype=float)

    for index, row in enumerate(core_parameters):
        overrides = {name: float(row[lookup[name]]) for name in names}
        config = config_with_population(base_config, overrides)
        result = compute_population_terms(config, grids)
        second_tensor = np.asarray(result.second_moment_iso, dtype=float)
        fourth_tensor = np.asarray(result.fourth_moment_iso, dtype=float)
        second_by_mass[index] = np.sum(second_tensor, axis=(0, 1))
        fourth_by_mass[index] = np.sum(fourth_tensor, axis=(0, 1))
        second_total[index] = float(np.sum(second_by_mass[index]))
        fourth_total[index] = float(np.sum(fourth_by_mass[index]))
        diag_second = float(np.sum(result.diagnostics["second_moment_per_frequency"]))
        diag_fourth = float(np.sum(result.diagnostics["fourth_moment_per_frequency"]))
        total_consistency_error[index, 0] = abs(second_total[index] - diag_second) / max(abs(diag_second), 1.0e-300)
        total_consistency_error[index, 1] = abs(fourth_total[index] - diag_fourth) / max(abs(diag_fourth), 1.0e-300)

    return {
        "masses_msun": np.asarray(grids.masses_msun, dtype=float),
        "frequency_count": int(grids.frequencies_hz.size),
        "redshift_count": int(grids.redshifts.size),
        "mass_count": int(grids.masses_msun.size),
        "second_by_mass": second_by_mass,
        "fourth_by_mass": fourth_by_mass,
        "second_total": second_total,
        "fourth_total": fourth_total,
        "participation": np.square(second_total) / np.clip(fourth_total, 1.0e-300, None),
        "consistency_error": total_consistency_error,
    }


def quantile_summary(values: np.ndarray) -> dict[str, Any]:
    return {
        "median": np.median(values, axis=0),
        "p16": np.quantile(values, 0.16, axis=0),
        "p84": np.quantile(values, 0.84, axis=0),
        "p025": np.quantile(values, 0.025, axis=0),
        "p975": np.quantile(values, 0.975, axis=0),
    }


def bootstrap_median(values: np.ndarray, rng: np.random.Generator) -> dict[str, Any]:
    samples = np.asarray(values, dtype=float)
    indices = rng.integers(0, samples.shape[0], size=(BOOTSTRAP_REPLICATES, samples.shape[0]), endpoint=False)
    boot = np.median(samples[indices], axis=1)
    return quantile_summary(boot)


def bootstrap_ratio(high_values: np.ndarray, mid_values: np.ndarray, rng: np.random.Generator) -> dict[str, float]:
    high = np.asarray(high_values, dtype=float)
    mid = np.asarray(mid_values, dtype=float)
    high_idx = rng.integers(0, high.shape[0], size=(BOOTSTRAP_REPLICATES, high.shape[0]), endpoint=False)
    mid_idx = rng.integers(0, mid.shape[0], size=(BOOTSTRAP_REPLICATES, mid.shape[0]), endpoint=False)
    ratios = np.median(high[high_idx], axis=1) / np.clip(np.median(mid[mid_idx], axis=1), 1.0e-300, None)
    summary = quantile_summary(ratios)
    return {key: float(value) for key, value in summary.items()}


def group_by_meff(meff: np.ndarray) -> dict[str, np.ndarray]:
    lo, hi = np.quantile(meff, [1.0 / 3.0, 2.0 / 3.0])
    return {
        "low": np.where(meff <= lo)[0],
        "mid": np.where((meff > lo) & (meff <= hi))[0],
        "high": np.where(meff > hi)[0],
    }


def summarize_groups(moments: dict[str, Any], meff: np.ndarray) -> dict[str, Any]:
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    second = np.asarray(moments["second_by_mass"], dtype=float)
    fourth = np.asarray(moments["fourth_by_mass"], dtype=float)
    second_total = np.asarray(moments["second_total"], dtype=float)
    fourth_total = np.asarray(moments["fourth_total"], dtype=float)
    participation = np.asarray(moments["participation"], dtype=float)
    second_fraction = second / np.clip(np.sum(second, axis=1, keepdims=True), 1.0e-300, None)
    fourth_fraction = fourth / np.clip(np.sum(fourth, axis=1, keepdims=True), 1.0e-300, None)
    groups = group_by_meff(meff)
    group_payload: dict[str, Any] = {}
    for group_name, indices in groups.items():
        group_payload[group_name] = {
            "n": int(indices.size),
            "m_eff_median": float(np.median(meff[indices])),
            "second_fraction_by_mass": bootstrap_median(second_fraction[indices], rng),
            "fourth_fraction_by_mass": bootstrap_median(fourth_fraction[indices], rng),
            "total_second": bootstrap_median(second_total[indices, None], rng),
            "total_fourth": bootstrap_median(fourth_total[indices, None], rng),
            "participation": bootstrap_median(participation[indices, None], rng),
            "highest_mass_second_fraction": bootstrap_median(second_fraction[indices, -1:], rng),
            "highest_mass_fourth_fraction": bootstrap_median(fourth_fraction[indices, -1:], rng),
        }
    high = groups["high"]
    mid = groups["mid"]
    ratio_payload = {
        "total_second_high_to_mid": bootstrap_ratio(second_total[high], second_total[mid], rng),
        "total_fourth_high_to_mid": bootstrap_ratio(fourth_total[high], fourth_total[mid], rng),
        "participation_high_to_mid": bootstrap_ratio(participation[high], participation[mid], rng),
        "highest_mass_second_fraction_high_to_mid": bootstrap_ratio(second_fraction[high, -1], second_fraction[mid, -1], rng),
        "highest_mass_fourth_fraction_high_to_mid": bootstrap_ratio(fourth_fraction[high, -1], fourth_fraction[mid, -1], rng),
    }
    return {
        "groups": group_payload,
        "ratios": ratio_payload,
        "tertile_thresholds": {
            "low_mid": float(np.quantile(meff, 1.0 / 3.0)),
            "mid_high": float(np.quantile(meff, 2.0 / 3.0)),
        },
    }


def write_group_csv(path: Path, masses_msun: np.ndarray, summary: dict[str, Any]) -> None:
    rows: list[dict[str, Any]] = []
    for group_name, group in summary["groups"].items():
        for index, mass in enumerate(masses_msun):
            rows.append(
                {
                    "group": group_name,
                    "n": group["n"],
                    "log10_mass_msun": math.log10(float(mass)),
                    "second_fraction_median": group["second_fraction_by_mass"]["median"][index],
                    "second_fraction_p16": group["second_fraction_by_mass"]["p16"][index],
                    "second_fraction_p84": group["second_fraction_by_mass"]["p84"][index],
                    "fourth_fraction_median": group["fourth_fraction_by_mass"]["median"][index],
                    "fourth_fraction_p16": group["fourth_fraction_by_mass"]["p16"][index],
                    "fourth_fraction_p84": group["fourth_fraction_by_mass"]["p84"][index],
                }
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_ratio_csv(path: Path, summary: dict[str, Any]) -> None:
    rows = [{"metric": key, **value} for key, value in summary["ratios"].items()]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_attribution(
    masses_msun: np.ndarray,
    summary: dict[str, Any],
    *,
    output_dir: Path = OUTPUT_DIR,
    report_image_dir: Path | None = REPORT_IMAGE_DIR,
) -> dict[str, str]:
    apply_style()
    colors = {"low": "#6B7280", "mid": "#0072B2", "high": "#009E73"}
    labels = {"low": r"low $m_{\rm eff}$", "mid": r"mid $m_{\rm eff}$", "high": r"high $m_{\rm eff}$"}
    x = np.log10(masses_msun)
    fig = plt.figure(figsize=(7.05, 3.05))
    grid = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.15, 0.85], wspace=0.38)
    axes = [fig.add_subplot(grid[0, i]) for i in range(3)]

    for group_name in ("low", "mid", "high"):
        group = summary["groups"][group_name]
        for ax, key in zip(axes[:2], ("second_fraction_by_mass", "fourth_fraction_by_mass"), strict=True):
            median = np.asarray(group[key]["median"], dtype=float)
            p16 = np.asarray(group[key]["p16"], dtype=float)
            p84 = np.asarray(group[key]["p84"], dtype=float)
            ax.plot(x, median, marker="o", ms=3.0, lw=1.25, color=colors[group_name], label=labels[group_name])
            ax.fill_between(x, p16, p84, color=colors[group_name], alpha=0.13, linewidth=0)

    axes[0].set_title(r"Mean-power moment $H^{(2)}$", loc="left", fontweight="bold", pad=3)
    axes[1].set_title(r"Finite-source moment $H^{(4)}$", loc="left", fontweight="bold", pad=3)
    for ax in axes[:2]:
        ax.set_xlabel(r"$\log_{10}(M_{\rm BH}/M_\odot)$")
        ax.set_ylim(-0.03, 1.03)
        ax.set_ylabel("fraction by mass bin")
        ax.grid(alpha=0.65)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
    axes[0].legend(loc="upper left", handlelength=1.4, borderpad=0.2)

    ratio_items = [
        (r"total $H^{(2)}$", "total_second_high_to_mid", "#6B7280"),
        (r"total $H^{(4)}$", "total_fourth_high_to_mid", "#009E73"),
        (r"$N_{\rm eff}$", "participation_high_to_mid", "#D55E00"),
    ]
    y = np.arange(len(ratio_items))
    for ypos, (label, key, color) in zip(y, ratio_items, strict=True):
        item = summary["ratios"][key]
        median = float(item["median"])
        lo = float(item["p16"])
        hi = float(item["p84"])
        axes[2].errorbar(
            math.log10(max(median, 1.0e-300)),
            ypos,
            xerr=np.asarray([[math.log10(max(median, 1.0e-300)) - math.log10(max(lo, 1.0e-300))], [math.log10(max(hi, 1.0e-300)) - math.log10(max(median, 1.0e-300))]]),
            marker="o",
            ms=3.8,
            lw=1.0,
            color=color,
            capsize=2.0,
        )
    axes[2].axvline(0.0, color="#9AA3AF", lw=0.8, ls="--")
    axes[2].set_yticks(y)
    axes[2].set_yticklabels([item[0] for item in ratio_items])
    axes[2].set_xlabel(r"$\log_{10}({\rm high}/{\rm mid})$")
    axes[2].set_title(r"High-$m_{\rm eff}$ shift", loc="left", fontweight="bold", pad=3)
    axes[2].grid(axis="x", alpha=0.65)
    for spine in ("top", "right"):
        axes[2].spines[spine].set_visible(False)
    fig.subplots_adjust(left=0.075, right=0.985, top=0.82, bottom=0.22, wspace=0.42)

    output_dir.mkdir(parents=True, exist_ok=True)
    pdf = output_dir / "figure_meff_mass_bin_attribution_0523.pdf"
    png = output_dir / "figure_meff_mass_bin_attribution_0523.png"
    fig.savefig(pdf)
    fig.savefig(png, dpi=600)
    plt.close(fig)
    manifest = {"pdf": str(pdf), "png": str(png)}
    if report_image_dir is not None:
        report_image_dir.mkdir(parents=True, exist_ok=True)
        report_pdf = report_image_dir / pdf.name
        report_png = report_image_dir / png.name
        shutil.copyfile(pdf, report_pdf)
        shutil.copyfile(png, report_png)
        manifest.update({"report_pdf": str(report_pdf), "report_png": str(report_png)})
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate m_eff mass-bin attribution.")
    parser.add_argument("--dataset", type=Path, default=EXTERNAL_DATASET_PATH)
    parser.add_argument("--target-context", type=Path, default=TARGET_CONTEXT_PATH)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--no-report-copy", action="store_true")
    args = parser.parse_args()
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    arrays = load_npz(args.dataset)
    required = {"sample_ids", "core_parameter_names", "core_parameters"}
    missing = sorted(required - set(arrays))
    if missing:
        raise KeyError(f"External dataset is missing required keys: {missing}")
    lookup = core_lookup(arrays)
    required_parameters = {"phi_star", "M_BH_max", "beta", "gamma", "b_BH", "epsilon0"}
    missing_parameters = sorted(required_parameters - set(lookup))
    if missing_parameters:
        raise KeyError(f"External dataset is missing required core parameters: {missing_parameters}")
    core = np.asarray(arrays["core_parameters"], dtype=float)
    context = load_json(args.target_context)
    meff = compute_meff(core, lookup, context)
    moments = compute_sample_moments(core, lookup)
    summary = summarize_groups(moments, meff)
    masses = np.asarray(moments["masses_msun"], dtype=float)

    payload = {
        "status": "complete",
        "inputs": {
            "coordinate_selection_dataset": args.dataset,
            "target_context": args.target_context,
            "base_config": BASE_CONFIG_PATH,
        },
        "n": int(core.shape[0]),
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "seed": BOOTSTRAP_SEED,
        "grid": {
            "frequency_count": moments["frequency_count"],
            "redshift_count": moments["redshift_count"],
            "mass_count": moments["mass_count"],
            "masses_msun": masses,
        },
        "consistency": {
            "max_relative_second_error": float(np.max(moments["consistency_error"][:, 0])),
            "max_relative_fourth_error": float(np.max(moments["consistency_error"][:, 1])),
            "all_finite_nonnegative": bool(
                np.all(np.isfinite(moments["second_by_mass"]))
                and np.all(np.isfinite(moments["fourth_by_mass"]))
                and np.all(moments["second_by_mass"] >= 0.0)
                and np.all(moments["fourth_by_mass"] >= 0.0)
            ),
        },
        "summary": summary,
        "interpretation": (
            "High m_eff preferentially amplifies the high-mass contribution to the compound-Poisson fourth moment, "
            "while reducing the effective participation proxy relative to the mid-m_eff tertile."
        ),
    }
    figure_manifest = plot_attribution(
        masses,
        summary,
        output_dir=output_dir,
        report_image_dir=None if args.no_report_copy else REPORT_IMAGE_DIR,
    )
    payload["figure_manifest"] = figure_manifest
    write_json(output_dir / "meff_mass_bin_attribution_results.json", payload)
    write_group_csv(output_dir / "meff_mass_bin_group_summary.csv", masses, summary)
    write_ratio_csv(output_dir / "meff_mass_bin_ratio_summary.csv", summary)
    write_json(output_dir / "figure_manifest.json", figure_manifest)
    print(json.dumps(to_jsonable({"result": output_dir / "meff_mass_bin_attribution_results.json", "figure": figure_manifest}), indent=2))


if __name__ == "__main__":
    main()
