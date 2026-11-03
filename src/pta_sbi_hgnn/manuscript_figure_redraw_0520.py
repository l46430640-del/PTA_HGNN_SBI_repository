from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch


ROOT = Path(__file__).resolve().parents[2]

DEFAULT_OUTPUT_DIR = ROOT / "outputs" / "manuscript_figures_0520_redraw"
PARAMETER_RESPONSE_PATH = (
    ROOT / "outputs" / "parameter_response_forecast_phi_eff_20260423" / "parameter_response_results.json"
)
INFORMATION_GEOMETRY_PATH = (
    ROOT / "outputs" / "effective_basis_information_geometry_20260424" / "effective_basis_information_geometry_results.json"
)
RECOVERY_PATH = ROOT / "outputs" / "reduced_recovered_vs_truth_phi_eff_20260423" / "reduced_recovered_vs_truth_results.json"
POSTERIOR_PATH = (
    ROOT
    / "outputs"
    / "representative_joint_posterior_phi_eff_20260423"
    / "representative_joint_posterior_results.json"
)
SEPARATION_PATH = (
    ROOT
    / "outputs"
    / "recoverability_distinguishability_20260423"
    / "recoverability_distinguishability_results.json"
)
TIME_SCALING_PATH = ROOT / "outputs" / "future_pta_time_scaling_20260424" / "future_pta_time_scaling_results.json"


INK = "#171717"
MUTED = "#555F6D"
GRID = "#E7EAF0"
LIGHT = "#F5F6F8"
GRAY = "#8A9099"

BETA = "#0072B2"
PHI = "#D55E00"
MEFF = "#009E73"
SKY = "#56B4E9"
ORANGE = "#E69F00"

TARGET_COLORS = {"beta": BETA, "phi_eff": PHI, "m_eff": MEFF}
TARGET_LABELS = {
    "beta": r"$\beta$",
    "phi_eff": r"$\phi_{\rm eff}$",
    "m_eff": r"$m_{\rm eff}$",
}
TARGET_SHORT = {"beta": "beta", "phi_eff": "phi", "m_eff": "mass"}
OBSERVABLES = (
    ("integrated_strain_power", "strain\npower"),
    ("high_frequency_fraction", "high-freq.\nfraction"),
    ("bright_source_dominance", "bright-source\ndominance"),
    ("expected_counts_total_on_sky", "source\ncount"),
)
DOMINANT_OBSERVABLE = {
    "beta": "high_frequency_fraction",
    "phi_eff": "integrated_strain_power",
    "m_eff": "bright_source_dominance",
}
OBS_LABEL = {
    "integrated_strain_power": "strain power",
    "high_frequency_fraction": "high-freq. fraction",
    "bright_source_dominance": "bright-source dominance",
    "expected_counts_total_on_sky": "source count",
}


def _apply_style() -> None:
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
            "legend.fontsize": 7.1,
            "axes.edgecolor": MUTED,
            "axes.labelcolor": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "text.color": INK,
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
            "grid.color": GRID,
            "grid.linewidth": 0.45,
            "grid.alpha": 1.0,
            "legend.frameon": False,
            "lines.linewidth": 1.2,
            "lines.markersize": 3.4,
            "patch.linewidth": 0.65,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _save_figure(fig: plt.Figure, output_dir: Path, stem: str) -> dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "pdf": output_dir / f"{stem}.pdf",
        "png": output_dir / f"{stem}.png",
    }
    fig.savefig(paths["pdf"], bbox_inches="tight", facecolor="white")
    fig.savefig(paths["png"], bbox_inches="tight", facecolor="white", dpi=600)
    plt.close(fig)
    return {key: str(value) for key, value in paths.items()}


def _clean_axis(axis: plt.Axes, *, grid: bool = False, xgrid: bool = False, ygrid: bool = False) -> None:
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.spines["left"].set_color(MUTED)
    axis.spines["bottom"].set_color(MUTED)
    axis.tick_params(direction="in", which="major", length=2.7, width=0.65)
    axis.tick_params(direction="in", which="minor", length=1.6, width=0.5)
    axis.set_axisbelow(True)
    if grid:
        axis.grid(True)
    elif xgrid:
        axis.grid(True, axis="x")
    elif ygrid:
        axis.grid(True, axis="y")


def _panel_label(axis: plt.Axes, label: str, *, x: float = -0.12, y: float = 1.04) -> None:
    axis.text(
        x,
        y,
        label,
        transform=axis.transAxes,
        ha="left",
        va="bottom",
        fontsize=8.4,
        fontweight="bold",
        color=INK,
    )


def _target_color(name: str) -> str:
    return TARGET_COLORS.get(name, GRAY)


def _scan_coordinate(target: str, rows: list[dict[str, Any]]) -> np.ndarray:
    if target == "beta":
        return np.asarray([row["beta"] for row in rows], dtype=float)
    if target == "phi_eff":
        return np.asarray([row["delta_phi_eff"] for row in rows], dtype=float)
    if target == "m_eff":
        return np.asarray([row["delta_m_eff"] for row in rows], dtype=float)
    raise KeyError(target)


def _observable_log_response(
    rows: list[dict[str, Any]],
    baseline: dict[str, float],
    observable: str,
) -> np.ndarray:
    values = np.asarray([row["summary"][observable] for row in rows], dtype=float)
    base = float(baseline[observable])
    return np.log10(np.maximum(values, 1.0e-300) / max(base, 1.0e-300))


def build_figure2_response(payload: dict[str, Any], output_dir: Path) -> dict[str, str]:
    scans = payload["scans"]
    baseline = scans["baseline"]["summary"]
    target_order = ("beta", "phi_eff", "m_eff")

    signed_ranges = np.zeros((len(target_order), len(OBSERVABLES)), dtype=float)
    dominant_ranges: list[tuple[str, str, float, float]] = []
    for row_index, target in enumerate(target_order):
        rows = sorted(scans[target], key=lambda item: float(_scan_coordinate(target, [item])[0]))
        observable_curves: dict[str, np.ndarray] = {}
        for col_index, (observable, _label) in enumerate(OBSERVABLES):
            curve = _observable_log_response(rows, baseline, observable)
            observable_curves[observable] = curve
            signed_ranges[row_index, col_index] = float(curve[-1] - curve[0])
        dominant_curve = observable_curves[DOMINANT_OBSERVABLE[target]]
        dominant_ranges.append(
            (
                target,
                DOMINANT_OBSERVABLE[target],
                float(np.nanmin(dominant_curve)),
                float(np.nanmax(dominant_curve)),
            )
        )

    max_abs = max(0.25, float(np.nanmax(np.abs(signed_ranges))))
    fig = plt.figure(figsize=(7.15, 2.95), constrained_layout=True)
    grid = fig.add_gridspec(1, 2, width_ratios=(1.18, 0.82), wspace=0.15)

    matrix_axis = fig.add_subplot(grid[0, 0])
    image = matrix_axis.imshow(
        signed_ranges,
        cmap="RdBu_r",
        norm=TwoSlopeNorm(vmin=-max_abs, vcenter=0.0, vmax=max_abs),
        aspect="auto",
    )
    matrix_axis.set_xticks(np.arange(len(OBSERVABLES)))
    matrix_axis.set_xticklabels([label for _observable, label in OBSERVABLES])
    matrix_axis.set_yticks(np.arange(len(target_order)))
    matrix_axis.set_yticklabels([TARGET_LABELS[target] for target in target_order])
    matrix_axis.set_title("signed response across scan")
    matrix_axis.tick_params(axis="x", length=0)
    matrix_axis.tick_params(axis="y", length=0)
    for row in range(signed_ranges.shape[0]):
        for col in range(signed_ranges.shape[1]):
            value = signed_ranges[row, col]
            matrix_axis.text(
                col,
                row,
                f"{value:+.2f}",
                ha="center",
                va="center",
                fontsize=6.7,
                color="white" if abs(value) > 0.55 * max_abs else INK,
            )
    for spine in matrix_axis.spines.values():
        spine.set_visible(False)
    colorbar = fig.colorbar(image, ax=matrix_axis, shrink=0.72, pad=0.02)
    colorbar.set_label(r"$\Delta\log_{10}(Q/Q_0)$")
    colorbar.ax.tick_params(labelsize=6.5, length=2.2)
    _panel_label(matrix_axis, "a")

    range_axis = fig.add_subplot(grid[0, 1])
    y = np.arange(len(dominant_ranges))
    for yy, (target, observable, low, high) in zip(y, dominant_ranges, strict=True):
        color = _target_color(target)
        range_axis.hlines(yy, low, high, color=color, lw=2.0)
        range_axis.plot([low, high], [yy, yy], "o", color=color, ms=3.2)
        range_axis.plot([0.0], [yy], marker="|", color=INK, ms=8.0, mew=0.9)
        range_axis.text(
            high + 0.035,
            yy,
            OBS_LABEL[observable],
            ha="left",
            va="center",
            fontsize=6.8,
        )
    range_axis.axvline(0.0, color=MUTED, lw=0.75, ls=(0, (3, 2)))
    range_axis.set_yticks(y)
    range_axis.set_yticklabels([TARGET_LABELS[target] for target, _obs, _lo, _hi in dominant_ranges])
    span = max(abs(float(np.min([item[2] for item in dominant_ranges]))), abs(float(np.max([item[3] for item in dominant_ranges]))))
    range_axis.set_xlim(-1.16 * span, 1.52 * span)
    range_axis.set_xlabel(r"$\log_{10}(Q/Q_0)$")
    range_axis.set_title("dominant response range")
    range_axis.invert_yaxis()
    _clean_axis(range_axis, xgrid=True)
    _panel_label(range_axis, "b", x=-0.18)
    return _save_figure(fig, output_dir, "figure2_effective_response")


def _axis_arrow(axis: plt.Axes, end: tuple[float, float], *, color: str, label: str, label_xy: tuple[float, float]) -> None:
    arrow = FancyArrowPatch((0.0, 0.0), end, arrowstyle="-|>", mutation_scale=10.5, lw=1.6, color=color)
    axis.add_patch(arrow)
    axis.text(label_xy[0], label_xy[1], label, color=color, fontsize=8.4, fontweight="bold")


def _standard_plane(axis: plt.Axes, *, title: str, xlabel: str, ylabel: str) -> None:
    axis.axhline(0.0, color="#ABB1BA", lw=0.75)
    axis.axvline(0.0, color="#ABB1BA", lw=0.75)
    axis.set_xlim(-1.1, 1.1)
    axis.set_ylim(-1.1, 1.1)
    axis.set_aspect("equal", adjustable="box")
    axis.set_title(title)
    axis.set_xlabel(xlabel)
    axis.set_ylabel(ylabel)
    _clean_axis(axis, grid=True)


def build_figure3_basis(payload: dict[str, Any], output_dir: Path) -> dict[str, str]:
    summary = payload["summary"]
    phi_align = summary["phi_eff_alignment_with_precision_axis"]
    m_align = summary["m_eff_alignment_with_precision_axis"]

    fig = plt.figure(figsize=(7.15, 2.85), constrained_layout=True)
    grid = fig.add_gridspec(1, 3, width_ratios=(1.0, 1.0, 0.88), wspace=0.20)
    ax_phi = fig.add_subplot(grid[0, 0])
    ax_mass = fig.add_subplot(grid[0, 1])
    ax_bar = fig.add_subplot(grid[0, 2])

    _standard_plane(
        ax_phi,
        title="normalization side",
        xlabel=r"$z(\phi_\star)$",
        ylabel=r"$z(\beta)$",
    )
    _axis_arrow(
        ax_phi,
        (0.707, -0.707),
        color=PHI,
        label=r"$\phi_{\rm eff}$",
        label_xy=(0.24, -0.62),
    )
    ax_phi.plot([0, 0.707], [0, -0.707], color=PHI, lw=0.75, ls=(0, (2.5, 2.0)))

    _standard_plane(
        ax_mass,
        title="mass side",
        xlabel=r"$z(\phi_\star)$",
        ylabel=r"$z(\log_{10}M_{\rm BH,max})$",
    )
    _axis_arrow(
        ax_mass,
        (0.250, 0.968),
        color=MEFF,
        label=r"$m_{\rm eff}$",
        label_xy=(0.22, 0.77),
    )
    ax_mass.plot([0, 0.250], [0, 0.968], color=MEFF, lw=0.75, ls=(0, (2.5, 2.0)))

    labels = [r"$\phi_{\rm eff}$", r"$m_{\rm eff}$"]
    values = [float(phi_align["median"]), float(m_align["median"])]
    lows = [float(phi_align["median"] - phi_align["p16"]), float(m_align["median"] - m_align["p16"])]
    highs = [float(phi_align["p84"] - phi_align["median"]), float(m_align["p84"] - m_align["median"])]
    colors = [PHI, MEFF]
    y = np.arange(len(labels))
    ax_bar.barh(y, values, color=colors, alpha=0.86, height=0.34)
    ax_bar.errorbar(values, y, xerr=[lows, highs], fmt="none", ecolor=INK, lw=0.8, capsize=2.2)
    ax_bar.axvline(0.7, color="#B9BEC7", lw=0.75, ls=(0, (3, 2)))
    ax_bar.set_yticks(y)
    ax_bar.set_yticklabels(labels)
    ax_bar.set_xlim(0.0, 1.04)
    ax_bar.set_xlabel("precision-axis alignment")
    ax_bar.set_title("posterior geometry")
    for yy, value in zip(y, values, strict=True):
        ax_bar.text(min(value + 0.035, 1.01), yy, f"{value:.3f}", va="center", ha="left", fontsize=6.8)
    ax_bar.invert_yaxis()
    _clean_axis(ax_bar, xgrid=True)

    _panel_label(ax_phi, "a")
    _panel_label(ax_mass, "b")
    _panel_label(ax_bar, "c")
    return _save_figure(fig, output_dir, "figure3_effective_basis_geometry")


def _binomial_sigma(fraction: float, n_samples: int) -> float:
    return float(np.sqrt(max(fraction * (1.0 - fraction), 0.0) / n_samples))


def build_figure4_recovery(payload: dict[str, Any], output_dir: Path) -> dict[str, str]:
    external = payload["external"]
    names = list(external["target_names"])
    truth = np.asarray(external["truth"], dtype=float)
    mean = np.asarray(external["posterior_mean"], dtype=float)
    std = np.asarray(external["posterior_std"], dtype=float)
    coverage = np.asarray(external["coverage_90"], dtype=float)
    n_samples = truth.shape[0]

    fig, axes = plt.subplots(1, 3, figsize=(7.15, 2.45), constrained_layout=True)
    for index, (axis, name) in enumerate(zip(axes, names, strict=True)):
        color = _target_color(name)
        x = truth[:, index]
        y = mean[:, index]
        sigma = std[:, index]
        limits = [float(np.nanmin([x.min(), y.min()])), float(np.nanmax([x.max(), y.max()]))]
        pad = 0.07 * max(limits[1] - limits[0], 1.0e-6)
        lo, hi = limits[0] - pad, limits[1] + pad
        axis.plot([lo, hi], [lo, hi], color=MUTED, lw=0.8, ls=(0, (3, 2)), zorder=1)
        order = np.argsort(x)
        sparse = order[:: max(1, len(order) // 42)]
        axis.errorbar(
            x[sparse],
            y[sparse],
            yerr=sigma[sparse],
            fmt="none",
            ecolor=color,
            elinewidth=0.45,
            alpha=0.22,
            zorder=1,
        )
        axis.scatter(x, y, s=11, color=color, alpha=0.56, edgecolors="none", zorder=2)
        cov = float(coverage[index])
        err = _binomial_sigma(cov, n_samples)
        med_width = float(np.median(sigma))
        axis.text(
            0.04,
            0.96,
            f"$C_{{90}}={cov:.3f}\\pm{err:.3f}$\nmedian $\\sigma={med_width:.3f}$",
            transform=axis.transAxes,
            ha="left",
            va="top",
            fontsize=6.5,
            linespacing=1.15,
            bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "#D9DDE5", "linewidth": 0.55},
        )
        axis.set_xlim(lo, hi)
        axis.set_ylim(lo, hi)
        axis.set_title(TARGET_LABELS[name])
        axis.set_xlabel("truth")
        if index == 0:
            axis.set_ylabel("posterior mean")
        _clean_axis(axis, grid=True)
        _panel_label(axis, chr(ord("a") + index))
    return _save_figure(fig, output_dir, "figure4_effective_recovery")


def _smooth2d(values: np.ndarray, passes: int = 2) -> np.ndarray:
    kernel = np.asarray([1.0, 4.0, 6.0, 4.0, 1.0], dtype=float)
    kernel /= kernel.sum()
    smoothed = np.asarray(values, dtype=float)
    for _ in range(passes):
        smoothed = np.apply_along_axis(lambda row: np.convolve(row, kernel, mode="same"), 0, smoothed)
        smoothed = np.apply_along_axis(lambda col: np.convolve(col, kernel, mode="same"), 1, smoothed)
    return smoothed


def _hpd_levels(density: np.ndarray, masses: tuple[float, float] = (0.90, 0.68)) -> list[float]:
    flat = np.asarray(density, dtype=float).ravel()
    flat = flat[np.isfinite(flat) & (flat > 0.0)]
    if flat.size == 0:
        return [0.0, 1.0]
    order = np.argsort(flat)[::-1]
    sorted_density = flat[order]
    cumulative = np.cumsum(sorted_density)
    cumulative /= cumulative[-1]
    levels = []
    for mass in masses:
        index = int(np.searchsorted(cumulative, mass, side="left"))
        index = min(index, sorted_density.size - 1)
        levels.append(float(sorted_density[index]))
    levels = sorted(set(levels))
    if len(levels) == 1:
        levels = [levels[0] * 0.75, levels[0]]
    return levels


def _contour_pair(
    axis: plt.Axes,
    samples: np.ndarray,
    truth: np.ndarray,
    mean: np.ndarray,
    pair: tuple[int, int],
    *,
    color: str,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
) -> None:
    x = samples[:, pair[0]]
    y = samples[:, pair[1]]
    counts, x_edges, y_edges = np.histogram2d(x, y, bins=42, range=[xlim, ylim])
    density = _smooth2d(counts.T, passes=2)
    x_centers = 0.5 * (x_edges[:-1] + x_edges[1:])
    y_centers = 0.5 * (y_edges[:-1] + y_edges[1:])
    x_grid, y_grid = np.meshgrid(x_centers, y_centers)
    levels = _hpd_levels(density)
    max_level = float(np.nanmax(density))
    if max_level > levels[-1]:
        axis.contourf(
            x_grid,
            y_grid,
            density,
            levels=[levels[0], levels[-1], max_level * 1.001],
            colors=[mpl.colors.to_rgba(color, 0.16), mpl.colors.to_rgba(color, 0.36)],
            antialiased=True,
        )
        axis.contour(x_grid, y_grid, density, levels=levels, colors=[color], linewidths=[0.75, 1.0])
    axis.scatter([truth[pair[0]]], [truth[pair[1]]], marker="*", s=38, color=color, edgecolors="white", lw=0.55, zorder=4)
    axis.scatter([mean[pair[0]]], [mean[pair[1]]], marker="s", s=16, color=INK, edgecolors="white", lw=0.35, zorder=5)
    axis.set_xlim(*xlim)
    axis.set_ylim(*ylim)
    _clean_axis(axis, grid=False)


def _local_limits(samples: np.ndarray, truth: np.ndarray, mean: np.ndarray, dim: int) -> tuple[float, float]:
    values = np.concatenate([samples[:, dim], [truth[dim], mean[dim]]])
    lo, hi = np.percentile(values, [0.3, 99.7])
    lo = min(float(lo), float(truth[dim]), float(mean[dim]))
    hi = max(float(hi), float(truth[dim]), float(mean[dim]))
    pad = 0.22 * max(hi - lo, 1.0e-4)
    return float(lo - pad), float(hi + pad)


def build_figure5_posteriors(payload: dict[str, Any], output_dir: Path) -> dict[str, str]:
    selections = payload["selections"]
    pairs = ((0, 1), (0, 2), (1, 2))
    pair_labels = (
        (r"$\beta$", r"$\phi_{\rm eff}$"),
        (r"$\beta$", r"$m_{\rm eff}$"),
        (r"$\phi_{\rm eff}$", r"$m_{\rm eff}$"),
    )
    fig, axes = plt.subplots(3, 3, figsize=(7.15, 5.35), constrained_layout=True)
    regime_names = [
        "lower quantile anchor",
        "central quantile anchor",
        "upper quantile anchor",
    ]
    regime_colors = [PHI, BETA, MEFF]
    for row_index, selection in enumerate(selections):
        diagnostics = selection["diagnostics"]
        samples = np.asarray(diagnostics["samples"], dtype=float)
        truth = np.asarray(diagnostics["truth"], dtype=float)
        mean = np.asarray(diagnostics["posterior_mean"], dtype=float)
        for col_index, (pair, labels) in enumerate(zip(pairs, pair_labels, strict=True)):
            axis = axes[row_index, col_index]
            xlim = _local_limits(samples, truth, mean, pair[0])
            ylim = _local_limits(samples, truth, mean, pair[1])
            _contour_pair(
                axis,
                samples,
                truth,
                mean,
                pair,
                color=regime_colors[row_index],
                xlim=xlim,
                ylim=ylim,
            )
            if row_index == 0:
                axis.set_title(f"{labels[0]} vs {labels[1]}")
            if row_index == 2:
                axis.set_xlabel(labels[0])
            else:
                axis.set_xticklabels([])
            if col_index == 0:
                axis.text(
                    -0.33,
                    0.50,
                    regime_names[row_index],
                    transform=axis.transAxes,
                    rotation=90,
                    ha="center",
                    va="center",
                    fontsize=7.2,
                    color=INK,
                )
            if row_index == 1:
                axis.set_ylabel(labels[1])
            else:
                axis.set_yticklabels([])
    handles = [
        Line2D([0], [0], marker="*", color="none", markerfacecolor=GRAY, markeredgecolor="white", markersize=7, label="truth"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor=INK, markeredgecolor="white", markersize=4.6, label="posterior mean"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.52, -0.035), ncol=2, frameon=False)
    return _save_figure(fig, output_dir, "figure_representative_posteriors")


def _pair_key(pair: list[str] | tuple[str, str]) -> str:
    return "-".join(pair)


def _pair_label(pair: list[str] | tuple[str, str]) -> str:
    return f"{TARGET_LABELS[pair[0]]}-{TARGET_LABELS[pair[1]]}"


def build_figure6_separation(
    separation_payload: dict[str, Any],
    recovery_payload: dict[str, Any],
    output_dir: Path,
) -> dict[str, str]:
    pair_records = {tuple(item["pair"]): item for item in separation_payload["pairs"]}
    display_pairs = [("beta", "m_eff"), ("phi_eff", "m_eff"), ("beta", "phi_eff")]
    n_samples = len(next(iter(pair_records.values()))["distinguishability_score"])
    fractions = np.asarray([pair_records[pair]["class_fractions"]["distinguishable"] for pair in display_pairs], dtype=float)
    errors = np.asarray([_binomial_sigma(value, n_samples) for value in fractions])
    med_d = np.asarray([pair_records[pair]["median_distinguishability"] for pair in display_pairs], dtype=float)
    med_bias = np.asarray([pair_records[pair]["median_bias_radius"] for pair in display_pairs], dtype=float)
    y = np.arange(len(display_pairs))

    fig = plt.figure(figsize=(7.15, 3.15), constrained_layout=True)
    grid = fig.add_gridspec(1, 3, width_ratios=(0.95, 0.95, 1.10), wspace=0.18)
    ax_frac = fig.add_subplot(grid[0, 0])
    ax_metric = fig.add_subplot(grid[0, 1])
    ax_map = fig.add_subplot(grid[0, 2])

    colors = [MEFF, ORANGE, SKY]
    ax_frac.hlines(y, 0.0, fractions, color="#C4C9D2", lw=1.0)
    ax_frac.errorbar(fractions, y, xerr=errors, fmt="o", color=INK, ecolor=INK, elinewidth=0.8, capsize=2.2, ms=3.5)
    for yy, value, err, color in zip(y, fractions, errors, colors, strict=True):
        ax_frac.plot(value, yy, "o", color=color, ms=4.0)
        ax_frac.text(min(value + err + 0.025, 0.47), yy, f"{value:.2f}", va="center", ha="left", fontsize=6.7)
    ax_frac.set_yticks(y)
    ax_frac.set_yticklabels([_pair_label(pair) for pair in display_pairs])
    ax_frac.set_xlim(0.0, 0.46)
    ax_frac.set_xlabel(r"$f_{\rm sep}$")
    ax_frac.set_title("local separated fraction")
    ax_frac.invert_yaxis()
    _clean_axis(ax_frac, xgrid=True)

    ax_metric.plot(med_d, y - 0.10, "o", color=INK, ms=3.8)
    ax_metric.plot(med_bias, y + 0.10, "s", color=GRAY, ms=3.5)
    ax_metric.axvline(1.0, color="#C4C9D2", lw=0.75, ls=(0, (3, 2)))
    ax_metric.set_yticks(y)
    ax_metric.set_yticklabels([])
    ax_metric.set_xlim(0.0, max(1.45, float(np.nanmax(med_d)) + 0.18))
    ax_metric.set_xlabel("local-radius units")
    ax_metric.set_title(r"median $D$ and bias radius")
    ax_metric.invert_yaxis()
    _clean_axis(ax_metric, xgrid=True)

    external = recovery_payload["external"]
    target_names = list(external["target_names"])
    truth = np.asarray(external["truth"], dtype=float)
    beta_index = target_names.index("beta")
    mass_index = target_names.index("m_eff")
    beta_mass = pair_records[("beta", "m_eff")]
    score = np.asarray(beta_mass["distinguishability_score"], dtype=float)
    clipped = np.clip(score, 0.0, 2.4)
    scatter = ax_map.scatter(
        truth[:, beta_index],
        truth[:, mass_index],
        c=clipped,
        cmap="viridis",
        s=12,
        alpha=0.80,
        edgecolors="none",
    )
    ax_map.set_xlabel(TARGET_LABELS["beta"])
    ax_map.set_ylabel(TARGET_LABELS["m_eff"])
    ax_map.set_title(r"example map: $\beta$-$m_{\rm eff}$")
    _clean_axis(ax_map, grid=True)
    colorbar = fig.colorbar(scatter, ax=ax_map, shrink=0.72, pad=0.02)
    colorbar.set_label(r"local $D$")
    colorbar.ax.tick_params(labelsize=6.4, length=2.2)

    _panel_label(ax_frac, "a")
    _panel_label(ax_metric, "b")
    _panel_label(ax_map, "c")
    return _save_figure(fig, output_dir, "figure6_local_separation_diagnostic")


def build_appendix_width_rescaling(payload: dict[str, Any], output_dir: Path) -> dict[str, str]:
    times = np.asarray(payload["times_yr"], dtype=float)
    time_keys = [f"{int(time)}yr" for time in times]

    fig, axes = plt.subplots(1, 2, figsize=(7.15, 2.85), constrained_layout=True)
    ax_width, ax_sep = axes

    width_items = payload["effective_width_trajectory"]
    width_values = np.asarray(
        [[item["width_by_time"][key] for key in time_keys] for item in width_items],
        dtype=float,
    )
    width_norm = Normalize(vmin=float(np.nanmin(width_values)), vmax=float(np.nanmax(width_values)))
    width_image = ax_width.imshow(width_values, cmap="YlGnBu", norm=width_norm, aspect="auto")
    ax_width.set_xticks(np.arange(len(times)))
    ax_width.set_xticklabels([f"{int(time)}" for time in times])
    ax_width.set_yticks(np.arange(len(width_items)))
    ax_width.set_yticklabels([TARGET_LABELS[item["name"]] for item in width_items])
    ax_width.set_xlabel("assumed span [yr]")
    ax_width.set_title("posterior width")
    for row in range(width_values.shape[0]):
        for col in range(width_values.shape[1]):
            cell = float(width_values[row, col])
            text_color = "white" if width_norm(cell) > 0.62 else INK
            ax_width.text(col, row, f"{cell:.3f}", ha="center", va="center", fontsize=6.5, color=text_color)
    for spine in ax_width.spines.values():
        spine.set_visible(False)
    ax_width.tick_params(length=0)
    cbar_width = fig.colorbar(width_image, ax=ax_width, shrink=0.74, pad=0.025)
    cbar_width.set_label("median width")
    cbar_width.ax.tick_params(labelsize=6.4, length=2.2)

    pair_items = payload["pairwise_distinguishability_trajectory"]
    sep_values = np.asarray(
        [[item["fractions_by_time"][key]["distinguishable"] for key in time_keys] for item in pair_items],
        dtype=float,
    )
    sep_norm = Normalize(vmin=0.0, vmax=max(0.55, float(np.nanmax(sep_values))))
    sep_image = ax_sep.imshow(sep_values, cmap="YlOrBr", norm=sep_norm, aspect="auto")
    ax_sep.set_xticks(np.arange(len(times)))
    ax_sep.set_xticklabels([f"{int(time)}" for time in times])
    ax_sep.set_yticks(np.arange(len(pair_items)))
    ax_sep.set_yticklabels([_pair_label(tuple(item["pair"])) for item in pair_items])
    ax_sep.set_xlabel("assumed span [yr]")
    ax_sep.set_title("local separated fraction")
    for row in range(sep_values.shape[0]):
        for col in range(sep_values.shape[1]):
            cell = float(sep_values[row, col])
            text_color = "white" if sep_norm(cell) > 0.68 else INK
            ax_sep.text(col, row, f"{cell:.2f}", ha="center", va="center", fontsize=6.5, color=text_color)
    for spine in ax_sep.spines.values():
        spine.set_visible(False)
    ax_sep.tick_params(length=0)
    cbar_sep = fig.colorbar(sep_image, ax=ax_sep, shrink=0.74, pad=0.025)
    cbar_sep.set_label(r"$f_{\rm sep}$")
    cbar_sep.ax.tick_params(labelsize=6.4, length=2.2)

    _panel_label(ax_width, "a")
    _panel_label(ax_sep, "b")
    return _save_figure(fig, output_dir, "figureA_fixed_summary_width_rescaling")


def generate_all(output_dir: Path = DEFAULT_OUTPUT_DIR) -> dict[str, Any]:
    _apply_style()
    output_dir.mkdir(parents=True, exist_ok=True)
    sources = {
        "figure2": PARAMETER_RESPONSE_PATH,
        "figure3": INFORMATION_GEOMETRY_PATH,
        "figure4": RECOVERY_PATH,
        "figure5": POSTERIOR_PATH,
        "figure6": SEPARATION_PATH,
        "figureA": TIME_SCALING_PATH,
    }
    generated = {
        "figure2": build_figure2_response(_load_json(PARAMETER_RESPONSE_PATH), output_dir),
        "figure3": build_figure3_basis(_load_json(INFORMATION_GEOMETRY_PATH), output_dir),
        "figure4": build_figure4_recovery(_load_json(RECOVERY_PATH), output_dir),
        "figure5": build_figure5_posteriors(_load_json(POSTERIOR_PATH), output_dir),
        "figure6": build_figure6_separation(_load_json(SEPARATION_PATH), _load_json(RECOVERY_PATH), output_dir),
        "figureA": build_appendix_width_rescaling(_load_json(TIME_SCALING_PATH), output_dir),
    }
    manifest = {
        "purpose": "Paper-facing redraw of manuscript figures from existing audited result JSON files.",
        "no_retraining": True,
        "target_set": ["beta", "phi_eff", "m_eff"],
        "source_files": {key: str(value) for key, value in sources.items()},
        "generated": generated,
    }
    manifest_path = output_dir / "figure_package_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the 0520 paper-facing manuscript figure package.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    manifest = generate_all(args.output_dir)
    print(json.dumps(manifest["generated"], indent=2))


if __name__ == "__main__":
    main()
