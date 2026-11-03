from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


INK = "#1A1A1A"
MUTED_INK = "#4B5563"
LIGHT_GRID = "#E5E7EB"
PANEL_LABEL = "#111827"

BLUE = "#0072B2"
SKY = "#56B4E9"
GREEN = "#009E73"
VERMILLION = "#D55E00"
ORANGE = "#E69F00"
PURPLE = "#7E57C2"
ROSE = "#CC79A7"
GRAY = "#6B7280"
LIGHT_GRAY = "#D1D5DB"

PALETTE: dict[str, str] = {
    "blue": BLUE,
    "sky": SKY,
    "green": GREEN,
    "vermillion": VERMILLION,
    "orange": ORANGE,
    "purple": PURPLE,
    "rose": ROSE,
    "gray": GRAY,
    "light_gray": LIGHT_GRAY,
}

TARGET_COLORS: dict[str, str] = {
    "beta": BLUE,
    "phi_eff": VERMILLION,
    "m_eff": GREEN,
    "raw": GRAY,
    "raw_4d": GRAY,
    "effective": BLUE,
    "effective_3d": BLUE,
    "benchmark": BLUE,
    "external": VERMILLION,
}

CLASS_COLORS: dict[str, str] = {
    "distinguishable": GREEN,
    "boundary": ORANGE,
    "mixed": LIGHT_GRAY,
}


def apply_paper_style() -> None:
    """Apply a compact, journal-facing Matplotlib style."""

    mpl.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "mathtext.fontset": "dejavusans",
            "mathtext.default": "it",
            "font.size": 8.2,
            "axes.titlesize": 9.4,
            "axes.labelsize": 8.4,
            "xtick.labelsize": 7.4,
            "ytick.labelsize": 7.4,
            "legend.fontsize": 7.6,
            "figure.titlesize": 9.4,
            "axes.titleweight": "regular",
            "axes.labelcolor": INK,
            "text.color": INK,
            "axes.edgecolor": MUTED_INK,
            "xtick.color": MUTED_INK,
            "ytick.color": MUTED_INK,
            "axes.linewidth": 0.7,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            "xtick.minor.size": 1.7,
            "ytick.minor.size": 1.7,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.minor.visible": True,
            "ytick.minor.visible": True,
            "grid.color": LIGHT_GRID,
            "grid.linewidth": 0.55,
            "grid.alpha": 1.0,
            "legend.frameon": False,
            "lines.linewidth": 1.55,
            "lines.markersize": 4.4,
            "patch.linewidth": 0.7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def color_for(name: str, fallback: str = BLUE) -> str:
    return TARGET_COLORS.get(name, PALETTE.get(name, fallback))


def style_axis(axis: plt.Axes, *, grid: bool = True, xgrid: bool = False, ygrid: bool = False) -> None:
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    for side in ("bottom", "left"):
        axis.spines[side].set_linewidth(0.7)
        axis.spines[side].set_color(MUTED_INK)
    axis.tick_params(axis="both", which="major", length=3.0, width=0.7, colors=MUTED_INK, direction="in")
    axis.tick_params(axis="both", which="minor", length=1.7, width=0.55, colors=MUTED_INK, direction="in")
    if grid:
        axis.grid(True, color=LIGHT_GRID, linewidth=0.55, alpha=1.0)
    elif xgrid:
        axis.grid(True, axis="x", color=LIGHT_GRID, linewidth=0.55, alpha=1.0)
    elif ygrid:
        axis.grid(True, axis="y", color=LIGHT_GRID, linewidth=0.55, alpha=1.0)
    axis.set_axisbelow(True)


def style_axes(axes: Any, *, grid: bool = True, xgrid: bool = False, ygrid: bool = False) -> None:
    for axis in np.asarray(axes, dtype=object).ravel():
        if hasattr(axis, "spines"):
            style_axis(axis, grid=grid, xgrid=xgrid, ygrid=ygrid)


def add_panel_labels(axes: Sequence[plt.Axes] | np.ndarray, labels: Sequence[str] | None = None) -> None:
    flat_axes = list(np.asarray(axes, dtype=object).ravel())
    panel_labels = labels or tuple(chr(ord("a") + index) for index in range(len(flat_axes)))
    for axis, label in zip(flat_axes, panel_labels, strict=False):
        axis.text(
            -0.12,
            1.06,
            label,
            transform=axis.transAxes,
            ha="left",
            va="bottom",
            fontsize=9.4,
            fontweight="bold",
            color=PANEL_LABEL,
        )


def add_metric_box(axis: plt.Axes, text: str, *, loc: tuple[float, float] = (0.03, 0.97), fontsize: float = 7.2) -> None:
    axis.text(
        loc[0],
        loc[1],
        text,
        transform=axis.transAxes,
        va="top",
        ha="left",
        fontsize=fontsize,
        linespacing=1.18,
        bbox={
            "boxstyle": "round,pad=0.24",
            "facecolor": "white",
            "alpha": 0.92,
            "edgecolor": LIGHT_GRAY,
            "linewidth": 0.55,
        },
    )


def identity_line(axis: plt.Axes, lo: float, hi: float) -> None:
    axis.plot([lo, hi], [lo, hi], color=MUTED_INK, ls=(0, (3.0, 2.0)), lw=0.9, zorder=1)


def crop_white_margin(image: np.ndarray, *, threshold: float = 0.992, pad: int = 10) -> np.ndarray:
    """Return an image with near-white outer margins removed.

    This is intended for composing Matplotlib-rendered subfigures. It preserves
    the scientific content while preventing nested figures from carrying a large
    amount of unused canvas into manuscript panels.
    """

    array = np.asarray(image)
    if array.ndim != 3 or array.shape[2] < 3:
        return array
    rgb = array[..., :3].astype(float)
    if rgb.max() > 1.0:
        rgb = rgb / 255.0
    content = np.any(rgb < threshold, axis=2)
    rows = np.flatnonzero(np.any(content, axis=1))
    cols = np.flatnonzero(np.any(content, axis=0))
    if rows.size == 0 or cols.size == 0:
        return array
    y0 = max(int(rows[0]) - pad, 0)
    y1 = min(int(rows[-1]) + pad + 1, array.shape[0])
    x0 = max(int(cols[0]) - pad, 0)
    x1 = min(int(cols[-1]) + pad + 1, array.shape[1])
    return array[y0:y1, x0:x1, ...]


def save_figure(fig: plt.Figure, output_path: Path, *, dpi: int = 360) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def set_shared_legend(fig: plt.Figure, axes: Iterable[plt.Axes], *, ncol: int = 3, y: float = 1.02) -> None:
    axes_list = list(axes)
    if not axes_list:
        return
    handles, labels = axes_list[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=ncol, frameon=False, bbox_to_anchor=(0.5, y))
