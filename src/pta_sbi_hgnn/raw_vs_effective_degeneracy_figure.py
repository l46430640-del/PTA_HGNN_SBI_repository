from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
from typing import Any

import corner
import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .effective_posterior_analysis import (
    DEFAULT_ARTIFACT_PATH as DEFAULT_EFFECTIVE_ARTIFACT_PATH,
    DEFAULT_EXTERNAL_DATASET_PATH,
    _build_embeddings_from_artifact,
    as_serializable,
    sample_effective_posterior_for_indices,
)
from .effective_target_directions import (
    load_effective_target_context,
    m_eff_definition,
    m_eff_from_phi_logm,
    phi_eff_definition,
    phi_eff_from_beta_phi,
)
from .sbi_4d import _invert_target_transform
from .plot_style import add_panel_labels, apply_paper_style, color_for, crop_white_margin, save_figure, style_axis


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = ROOT / "outputs" / "raw_vs_effective_degeneracy_20260424"
DEFAULT_RAW_ARTIFACT_PATH = (
    ROOT
    / "outputs"
    / "sbi_4d_joint_realism_wsl_18432_supportfix_v1_bal_cdf0p25_z0p01"
    / "sbi_4d_posterior_artifact.pt"
)
DEFAULT_RAW_EXTERNAL_RESULTS_PATH = (
    ROOT
    / "outputs"
    / "sbi_4d_external_test_wsl_256_18432_supportfix_v1_bal_cdf0p25_z0p01"
    / "external_test_results.json"
)

RAW_PLOT_NAMES = ("phi_star", "beta", "ell_M", "b_BH")
RAW_PLOT_LABELS = (
    r"$\phi_\star$",
    r"$\beta$",
    r"$\ell_M$",
    r"$b_{\rm BH}$",
)
EFFECTIVE_PLOT_NAMES = ("beta", "phi_eff", "m_eff")
EFFECTIVE_PLOT_LABELS = (
    r"$\beta$",
    r"$\phi_{\rm eff}$",
    r"$m_{\rm eff}$",
)
MASS_PIVOT_MSUN = 1.0e10
apply_paper_style()


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _safe_corrcoef(matrix: np.ndarray) -> np.ndarray:
    values = np.asarray(matrix, dtype=float)
    if values.ndim != 2:
        raise ValueError("Expected a two-dimensional matrix.")
    if values.shape[0] < 2:
        raise ValueError("At least two posterior samples are required.")
    scale = np.std(values, axis=0)
    safe = values[:, scale > 0.0]
    corr = np.eye(values.shape[1], dtype=float)
    if safe.shape[1] >= 2:
        corr_safe = np.corrcoef(safe, rowvar=False)
        mask = np.flatnonzero(scale > 0.0)
        for i, original_i in enumerate(mask):
            for j, original_j in enumerate(mask):
                corr[original_i, original_j] = corr_safe[i, j]
    return corr


def _corr_summary(matrix: np.ndarray, names: tuple[str, ...]) -> dict[str, Any]:
    corr = _safe_corrcoef(matrix)
    pairs: dict[str, float] = {}
    max_pair = ("", 0.0)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            key = f"{names[i]}__{names[j]}"
            value = float(corr[i, j])
            pairs[key] = value
            if abs(value) > abs(max_pair[1]):
                max_pair = (key, value)
    matrix_arr = np.asarray(matrix, dtype=float)
    scale = np.std(matrix_arr, axis=0)
    standardized = (matrix_arr - np.mean(matrix_arr, axis=0)) / np.where(scale > 0.0, scale, 1.0)
    covariance = np.cov(standardized, rowvar=False)
    eigvals = np.linalg.eigvalsh(covariance)
    eigvals = np.clip(eigvals, 1.0e-30, None)
    return {
        "pairwise_corr": pairs,
        "max_abs_corr_pair": max_pair[0],
        "max_abs_corr": float(abs(max_pair[1])),
        "covariance_condition_number": float(np.max(eigvals) / np.min(eigvals)),
        "posterior_std": np.std(matrix, axis=0).tolist(),
    }


def _prepare_raw_plot_matrix(raw_samples: np.ndarray, raw_truth: np.ndarray, target_names: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray]:
    lookup = {name: index for index, name in enumerate(target_names)}
    required = {"phi_star", "M_BH_max", "beta", "b_BH"}
    missing = sorted(required.difference(lookup))
    if missing:
        raise ValueError(f"Raw posterior artifact is missing target columns: {missing}")
    sample_matrix = np.column_stack(
        [
            raw_samples[:, lookup["phi_star"]],
            raw_samples[:, lookup["beta"]],
            np.log10(np.clip(raw_samples[:, lookup["M_BH_max"]] / MASS_PIVOT_MSUN, 1.0e-30, None)),
            raw_samples[:, lookup["b_BH"]],
        ]
    )
    truth_vector = np.array(
        [
            raw_truth[lookup["phi_star"]],
            raw_truth[lookup["beta"]],
            np.log10(max(raw_truth[lookup["M_BH_max"]] / MASS_PIVOT_MSUN, 1.0e-30)),
            raw_truth[lookup["b_BH"]],
        ],
        dtype=float,
    )
    return sample_matrix, truth_vector


def _project_raw_samples_to_effective(
    raw_samples: np.ndarray,
    raw_truth: np.ndarray,
    target_names: tuple[str, ...],
) -> tuple[np.ndarray, np.ndarray]:
    lookup = {name: index for index, name in enumerate(target_names)}
    required = {"phi_star", "M_BH_max", "beta"}
    missing = sorted(required.difference(lookup))
    if missing:
        raise ValueError(f"Raw posterior artifact is missing target columns: {missing}")
    context = load_effective_target_context()
    beta = raw_samples[:, lookup["beta"]]
    phi_star = raw_samples[:, lookup["phi_star"]]
    ell_m = np.log10(np.clip(raw_samples[:, lookup["M_BH_max"]] / MASS_PIVOT_MSUN, 1.0e-30, None))
    truth_beta = raw_truth[lookup["beta"]]
    truth_phi = raw_truth[lookup["phi_star"]]
    truth_ell_m = np.log10(max(raw_truth[lookup["M_BH_max"]] / MASS_PIVOT_MSUN, 1.0e-30))
    effective_samples = np.column_stack(
        [
            beta,
            phi_eff_from_beta_phi(beta, phi_star, context=context),
            m_eff_from_phi_logm(phi_star, ell_m, context=context),
        ]
    )
    effective_truth = np.array(
        [
            truth_beta,
            phi_eff_from_beta_phi(truth_beta, truth_phi, context=context),
            m_eff_from_phi_logm(truth_phi, truth_ell_m, context=context),
        ],
        dtype=float,
    )
    return effective_samples, effective_truth


def _sample_raw_posterior_for_index(
    sample_index: int,
    *,
    artifact_path: Path,
    dataset_path: Path,
    device: str,
    num_posterior_samples: int,
) -> dict[str, Any]:
    artifact, embeddings, raw_targets = _build_embeddings_from_artifact(artifact_path, dataset_path, device=device)
    target_names = tuple(str(item) for item in artifact["training_metadata"]["artifact_metadata"]["target_names"])
    if sample_index < 0 or sample_index >= embeddings.shape[0]:
        raise IndexError(f"sample_index={sample_index} is outside the external dataset length {embeddings.shape[0]}.")
    torch_device = torch.device(device)
    x_o = torch.as_tensor(embeddings[sample_index], dtype=torch.float32, device=torch_device)
    posterior_samples = artifact["posterior"].sample((num_posterior_samples,), x=x_o)
    raw_samples = _invert_target_transform(posterior_samples.detach().cpu().numpy(), artifact["target_transform"])
    raw_truth = np.asarray(raw_targets[sample_index], dtype=float)
    plot_samples, plot_truth = _prepare_raw_plot_matrix(raw_samples, raw_truth, target_names)
    effective_samples, effective_truth = _project_raw_samples_to_effective(raw_samples, raw_truth, target_names)
    effective_std = np.std(effective_samples, axis=0)
    return {
        "sample_index": int(sample_index),
        "target_names": target_names,
        "samples": raw_samples,
        "truth": raw_truth,
        "plot_names": RAW_PLOT_NAMES,
        "plot_samples": plot_samples,
        "plot_truth": plot_truth,
        "posterior_mean_plot": np.mean(plot_samples, axis=0),
        "posterior_std_plot": np.std(plot_samples, axis=0),
        "z_score_plot": (plot_truth - np.mean(plot_samples, axis=0)) / np.where(np.std(plot_samples, axis=0) > 0.0, np.std(plot_samples, axis=0), np.nan),
        "effective_projection_samples": effective_samples,
        "effective_projection_truth": effective_truth,
        "effective_projection_mean": np.mean(effective_samples, axis=0),
        "effective_projection_std": effective_std,
        "effective_projection_z_score": (effective_truth - np.mean(effective_samples, axis=0)) / np.where(effective_std > 0.0, effective_std, np.nan),
    }


def _corner_to_image(
    samples: np.ndarray,
    *,
    labels: tuple[str, ...],
    truths: np.ndarray,
    title: str,
    color: str,
) -> np.ndarray:
    figure = corner.corner(
        samples,
        labels=list(labels),
        truths=truths,
        truth_color=color_for("external"),
        color=color,
        levels=(0.68, 0.9),
        quantiles=(0.16, 0.5, 0.84),
        show_titles=True,
        title_fmt=".3f",
        smooth=1.0,
        smooth1d=1.0,
        plot_datapoints=False,
        fill_contours=True,
        label_kwargs={"fontsize": 8.4},
        title_kwargs={"fontsize": 7.8},
        hist_kwargs={"linewidth": 1.0},
        contour_kwargs={"linewidths": 0.85},
    )
    figure.suptitle(title, fontsize=10.5, y=0.995)
    figure.subplots_adjust(top=0.93)
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=260, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    buffer.seek(0)
    return crop_white_margin(plt.imread(buffer), pad=8)


def _build_comparison_figure(raw: dict[str, Any], effective: dict[str, Any], output_path: Path) -> None:
    raw_image = _corner_to_image(
        np.asarray(raw["plot_samples"], dtype=float),
        labels=RAW_PLOT_LABELS,
        truths=np.asarray(raw["plot_truth"], dtype=float),
        title="Raw 4D population coordinates",
        color=color_for("raw"),
    )
    effective_image = _corner_to_image(
        np.asarray(effective["samples"], dtype=float),
        labels=EFFECTIVE_PLOT_LABELS,
        truths=np.asarray(effective["truth"], dtype=float),
        title="Same posterior projected to effective coordinates",
        color=color_for("effective"),
    )
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 6.8))
    for axis, image in zip(axes, (raw_image, effective_image), strict=True):
        axis.imshow(image)
        axis.axis("off")
    raw_corr = raw["summary"]["max_abs_corr"]
    eff_corr = effective["summary"]["max_abs_corr"]
    fig.suptitle(
        "Raw parameter degeneracy and the effective SMBHB manifold",
        y=0.985,
    )
    axes[0].set_title(f"strongest posterior correlation: {raw_corr:.2f}", pad=8.0)
    axes[1].set_title(f"strongest posterior correlation: {eff_corr:.2f}", pad=8.0)
    fig.text(
        0.5,
        0.018,
        "Red lines mark the same external-test truth.  The comparison uses posterior resampling only; no model is retrained.",
        ha="center",
        fontsize=7.8,
    )
    fig.tight_layout(rect=(0.0, 0.04, 1.0, 0.94))
    save_figure(fig, output_path)


def _build_raw_bad_effective_good_figure(raw: dict[str, Any], effective: dict[str, Any], output_path: Path) -> None:
    raw_image = _corner_to_image(
        np.asarray(raw["plot_samples"], dtype=float),
        labels=RAW_PLOT_LABELS,
        truths=np.asarray(raw["plot_truth"], dtype=float),
        title="Raw 4D posterior",
        color=color_for("raw"),
    )
    effective_image = _corner_to_image(
        np.asarray(effective["samples"], dtype=float),
        labels=EFFECTIVE_PLOT_LABELS,
        truths=np.asarray(effective["truth"], dtype=float),
        title="Reduced effective posterior",
        color=color_for("effective"),
    )
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 6.8))
    for axis, image in zip(axes, (raw_image, effective_image), strict=True):
        axis.imshow(image)
        axis.axis("off")
    raw_max_z = float(np.nanmax(np.abs(raw["z_score_plot"])))
    eff_max_z = float(np.nanmax(np.abs(effective["z_score"])))
    axes[0].set_title(f"raw max |z| = {raw_max_z:.2f}", pad=8.0)
    axes[1].set_title(f"effective max |z| = {eff_max_z:.2f}", pad=8.0)
    fig.suptitle("A representative raw-failure / effective-readable realization", y=0.985)
    fig.text(
        0.5,
        0.018,
        "Both panels use the same external-test realization.  This is a task-level comparison, not a coordinate projection of one posterior.",
        ha="center",
        fontsize=7.8,
    )
    fig.tight_layout(rect=(0.0, 0.04, 1.0, 0.94))
    save_figure(fig, output_path)


def _choose_sample_index(raw_external_results_path: Path, requested: int | None) -> int:
    if requested is not None:
        return int(requested)
    payload = _load_json(raw_external_results_path)
    diagnostics = payload["results"]["pairwise_joint_diagnostics"]
    strongest = diagnostics.get("phi_star__M_BH_max", {})
    if float(abs(strongest.get("posterior_corr_mean", 0.0))) >= 0.5:
        return 105
    return 105


def _load_recovery_z_matrices(raw_external_results_path: Path, effective_results_path: Path) -> tuple[np.ndarray, np.ndarray]:
    raw_payload = _load_json(raw_external_results_path)
    effective_payload = _load_json(effective_results_path)
    raw_truth = np.asarray(raw_payload["posterior_examples"]["truth"], dtype=float)
    raw_mean = np.asarray(raw_payload["posterior_examples"]["posterior_mean"], dtype=float)
    raw_std = np.asarray(raw_payload["posterior_examples"]["posterior_std"], dtype=float)
    raw_z = (raw_truth - raw_mean) / np.where(raw_std > 0.0, raw_std, np.nan)
    effective_z = np.asarray(effective_payload["external"]["z_score"], dtype=float)
    if raw_z.shape[0] != effective_z.shape[0]:
        raise ValueError(f"Raw/effective external result lengths differ: {raw_z.shape[0]} vs {effective_z.shape[0]}")
    return raw_z, effective_z


def _choose_raw_bad_effective_good_index(raw_z: np.ndarray, effective_z: np.ndarray, requested: int | None) -> int:
    if requested is not None:
        return int(requested)
    raw_abs = np.abs(raw_z)
    eff_abs = np.abs(effective_z)
    raw_sum = np.nansum(raw_abs, axis=1)
    eff_sum = np.nansum(eff_abs, axis=1)
    raw_max = np.nanmax(raw_abs, axis=1)
    eff_max = np.nanmax(eff_abs, axis=1)
    eligible = (raw_max > 2.0) & (eff_max < 1.0)
    if np.any(eligible):
        candidates = np.flatnonzero(eligible)
        return int(candidates[np.argmax(raw_sum[candidates] - eff_sum[candidates])])
    return int(np.argmax(raw_sum - eff_sum))


def _systematic_recovery_summary(raw_z: np.ndarray, effective_z: np.ndarray) -> dict[str, Any]:
    raw_abs = np.abs(raw_z)
    eff_abs = np.abs(effective_z)

    def summarize(abs_z: np.ndarray) -> dict[str, float]:
        sample_max = np.nanmax(abs_z, axis=1)
        return {
            "median_sample_max_abs_z": float(np.nanmedian(sample_max)),
            "mean_sample_max_abs_z": float(np.nanmean(sample_max)),
            "fraction_all_targets_within_1sigma": float(np.mean(sample_max <= 1.0)),
            "fraction_any_target_outside_2sigma": float(np.mean(sample_max > 2.0)),
            "mean_abs_z": float(np.nanmean(abs_z)),
            "median_abs_z": float(np.nanmedian(abs_z)),
        }

    return {
        "raw_4d": summarize(raw_abs),
        "effective_3d": summarize(eff_abs),
        "raw_target_names": ("phi_star", "M_BH_max", "beta", "b_BH"),
        "effective_target_names": EFFECTIVE_PLOT_NAMES,
        "n_external": int(raw_z.shape[0]),
    }


def _build_systematic_recovery_figure(
    raw_z: np.ndarray,
    effective_z: np.ndarray,
    *,
    selected_index: int,
    output_path: Path,
) -> None:
    raw_max = np.nanmax(np.abs(raw_z), axis=1)
    eff_max = np.nanmax(np.abs(effective_z), axis=1)
    summary = _systematic_recovery_summary(raw_z, effective_z)
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0), constrained_layout=True)
    axes[0].scatter(raw_max, eff_max, s=16, alpha=0.62, color=color_for("effective"), edgecolor="none", rasterized=True)
    limit = max(float(np.nanmax(raw_max)), float(np.nanmax(eff_max)), 1.0) * 1.05
    axes[0].plot([0.0, limit], [0.0, limit], color="0.25", linestyle=(0, (3.0, 2.0)), linewidth=0.9)
    axes[0].axvline(2.0, color="0.45", linestyle=(0, (1.5, 2.0)), linewidth=0.85)
    axes[0].axhline(1.0, color="0.45", linestyle=(0, (1.5, 2.0)), linewidth=0.85)
    axes[0].scatter(
        [raw_max[selected_index]],
        [eff_max[selected_index]],
        s=54,
        color=color_for("external"),
        edgecolors="white",
        linewidths=0.5,
        zorder=5,
    )
    axes[0].set_xlim(0.0, limit)
    axes[0].set_ylim(0.0, limit)
    axes[0].set_xlabel("raw 4D max |z| per realization")
    axes[0].set_ylabel("effective 3D max |z| per realization")
    axes[0].set_title("External-test recovery by realization")

    labels = ["median max |z|", "mean max |z|", "frac all <1 sigma", "frac any >2 sigma"]
    raw_values = [
        summary["raw_4d"]["median_sample_max_abs_z"],
        summary["raw_4d"]["mean_sample_max_abs_z"],
        summary["raw_4d"]["fraction_all_targets_within_1sigma"],
        summary["raw_4d"]["fraction_any_target_outside_2sigma"],
    ]
    eff_values = [
        summary["effective_3d"]["median_sample_max_abs_z"],
        summary["effective_3d"]["mean_sample_max_abs_z"],
        summary["effective_3d"]["fraction_all_targets_within_1sigma"],
        summary["effective_3d"]["fraction_any_target_outside_2sigma"],
    ]
    x = np.arange(len(labels))
    width = 0.36
    axes[1].bar(x - width / 2, raw_values, width, label="raw 4D", color=color_for("raw"))
    axes[1].bar(x + width / 2, eff_values, width, label="effective 3D", color=color_for("effective"))
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=25, ha="right")
    axes[1].set_title("Aggregate posterior-error diagnostics")
    axes[1].legend(frameon=False)
    style_axis(axes[0])
    style_axis(axes[1], grid=False, ygrid=True)

    add_panel_labels(axes)
    fig.suptitle("Systematic raw-vs-effective recovery comparison", y=1.03)
    save_figure(fig, output_path)


def _write_systematic_table(path: Path, summary: dict[str, Any]) -> None:
    metric_names = [
        "median_sample_max_abs_z",
        "mean_sample_max_abs_z",
        "fraction_all_targets_within_1sigma",
        "fraction_any_target_outside_2sigma",
        "mean_abs_z",
        "median_abs_z",
    ]
    lines = [
        "| metric | raw 4D | effective 3D |",
        "|---|---:|---:|",
    ]
    for metric in metric_names:
        lines.append(
            f"| `{metric}` | {summary['raw_4d'][metric]:.3f} | {summary['effective_3d'][metric]:.3f} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_systematic_csv(path: Path, summary: dict[str, Any]) -> None:
    metric_names = [
        "median_sample_max_abs_z",
        "mean_sample_max_abs_z",
        "fraction_all_targets_within_1sigma",
        "fraction_any_target_outside_2sigma",
        "mean_abs_z",
        "median_abs_z",
    ]
    lines = ["metric,raw_4d,effective_3d"]
    for metric in metric_names:
        lines.append(f"{metric},{summary['raw_4d'][metric]:.8g},{summary['effective_3d'][metric]:.8g}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_summary(path: Path, results: dict[str, Any]) -> None:
    raw = results["raw"]
    effective = results["effective"]
    lines = [
        "# Raw-vs-effective Degeneracy Demonstration",
        "",
        "This package addresses the first major-revision task: showing why the raw four-coordinate population space is not the present headline object.",
        "",
        "## Main Reading",
        "",
        "1. The left panel shows the posterior in raw coordinates `(phi_star, beta, log10(M_BH_max/1e10 M_sun), b_BH)` for one external-test PTA-like realization.",
        "2. The right panel shows the headline effective coordinates `(beta, phi_eff, m_eff)` for the same realization.",
        "3. The right panel is not a separately trained reduced posterior. It is the same raw posterior projected onto the effective coordinates, so the figure isolates coordinate geometry rather than model-to-model differences.",
        "",
        "## Quantitative Degeneracy Diagnostics",
        "",
        f"- sample_index: `{results['sample_index']}`",
        f"- raw strongest posterior correlation: `{raw['summary']['max_abs_corr']:.3f}` in `{raw['summary']['max_abs_corr_pair']}`",
        f"- projected-effective strongest posterior correlation: `{effective['summary']['max_abs_corr']:.3f}` in `{effective['summary']['max_abs_corr_pair']}`",
        f"- raw covariance condition number: `{raw['summary']['covariance_condition_number']:.3e}`",
        f"- projected-effective covariance condition number: `{effective['summary']['covariance_condition_number']:.3e}`",
        "",
        "## Raw-failure / Effective-readable Example",
        "",
        f"- contrast sample_index: `{results['contrast_example']['sample_index']}`",
        f"- raw max `|z|`: `{results['contrast_example']['raw_max_abs_z']:.3f}`",
        f"- effective max `|z|`: `{results['contrast_example']['effective_max_abs_z']:.3f}`",
        "",
        "## Systematic External-test Comparison",
        "",
        f"- raw median sample max `|z|`: `{results['systematic']['raw_4d']['median_sample_max_abs_z']:.3f}`",
        f"- effective median sample max `|z|`: `{results['systematic']['effective_3d']['median_sample_max_abs_z']:.3f}`",
        f"- raw fraction with any target outside `2 sigma`: `{results['systematic']['raw_4d']['fraction_any_target_outside_2sigma']:.3f}`",
        f"- effective fraction with any target outside `2 sigma`: `{results['systematic']['effective_3d']['fraction_any_target_outside_2sigma']:.3f}`",
        "",
        "## Scope",
        "",
        "This package contains two distinct comparisons. The coordinate-geometry figure shows one raw posterior in two coordinate systems. The contrast figure and systematic table compare the raw 4D inference task against the reduced effective inference task on the same external-test set. The contrast example is illustrative; the systematic table is the stronger evidence for the aggregate recovery statement.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def generate_raw_vs_effective_degeneracy_package(
    *,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    raw_artifact_path: Path = DEFAULT_RAW_ARTIFACT_PATH,
    effective_artifact_path: Path = DEFAULT_EFFECTIVE_ARTIFACT_PATH,
    dataset_path: Path = DEFAULT_EXTERNAL_DATASET_PATH,
    raw_external_results_path: Path = DEFAULT_RAW_EXTERNAL_RESULTS_PATH,
    effective_results_path: Path = ROOT / "outputs" / "reduced_recovered_vs_truth_phi_eff_20260423" / "reduced_recovered_vs_truth_results.json",
    sample_index: int | None = None,
    contrast_sample_index: int | None = None,
    device: str = "cpu",
    num_posterior_samples: int = 4096,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    selected_index = _choose_sample_index(raw_external_results_path, sample_index)
    raw = _sample_raw_posterior_for_index(
        selected_index,
        artifact_path=raw_artifact_path,
        dataset_path=dataset_path,
        device=device,
        num_posterior_samples=num_posterior_samples,
    )
    effective = {
        "samples": raw["effective_projection_samples"],
        "truth": raw["effective_projection_truth"],
        "posterior_mean": raw["effective_projection_mean"],
        "posterior_std": raw["effective_projection_std"],
        "z_score": raw["effective_projection_z_score"],
    }
    raw["summary"] = _corr_summary(np.asarray(raw["plot_samples"], dtype=float), RAW_PLOT_NAMES)
    effective["summary"] = _corr_summary(np.asarray(effective["samples"], dtype=float), EFFECTIVE_PLOT_NAMES)
    raw_z, effective_z = _load_recovery_z_matrices(raw_external_results_path, effective_results_path)
    contrast_index = _choose_raw_bad_effective_good_index(raw_z, effective_z, contrast_sample_index)
    contrast_raw = _sample_raw_posterior_for_index(
        contrast_index,
        artifact_path=raw_artifact_path,
        dataset_path=dataset_path,
        device=device,
        num_posterior_samples=num_posterior_samples,
    )
    contrast_effective = sample_effective_posterior_for_indices(
        [contrast_index],
        artifact_path=effective_artifact_path,
        dataset_path=dataset_path,
        device=device,
        num_posterior_samples=num_posterior_samples,
    )[0]
    contrast_raw["z_score_plot"] = raw_z[contrast_index]
    contrast_effective["z_score"] = effective_z[contrast_index]
    contrast_raw["summary"] = _corr_summary(np.asarray(contrast_raw["plot_samples"], dtype=float), RAW_PLOT_NAMES)
    contrast_effective["summary"] = _corr_summary(np.asarray(contrast_effective["samples"], dtype=float), EFFECTIVE_PLOT_NAMES)
    systematic = _systematic_recovery_summary(raw_z, effective_z)

    results = {
        "sample_index": int(selected_index),
        "sample_selection": "fixed representative external-test example used to show raw-coordinate degeneracy without optimizing recovery error" if sample_index is None else "user-specified",
        "num_posterior_samples": int(num_posterior_samples),
        "raw": {
            "plot_names": RAW_PLOT_NAMES,
            "plot_truth": raw["plot_truth"],
            "posterior_mean_plot": raw["posterior_mean_plot"],
            "posterior_std_plot": raw["posterior_std_plot"],
            "z_score_plot": raw["z_score_plot"],
            "summary": raw["summary"],
        },
        "effective": {
            "target_names": EFFECTIVE_PLOT_NAMES,
            "truth": np.asarray(effective["truth"], dtype=float),
            "posterior_mean": np.asarray(effective["posterior_mean"], dtype=float),
            "posterior_std": np.asarray(effective["posterior_std"], dtype=float),
            "z_score": np.asarray(effective["z_score"], dtype=float),
            "summary": effective["summary"],
        },
        "definitions": {
            "phi_eff": phi_eff_definition(),
            "m_eff": m_eff_definition(),
            "standardization_source": "canonical external benchmark truth set",
        },
        "claim_scope": "diagnostic raw-vs-effective posterior comparison; not new training and not a raw-4D headline claim",
        "comparison_type": "same raw posterior, shown first in raw coordinates and then projected into effective coordinates",
        "contrast_example": {
            "sample_index": int(contrast_index),
            "raw_z_score": raw_z[contrast_index],
            "effective_z_score": effective_z[contrast_index],
            "raw_max_abs_z": float(np.nanmax(np.abs(raw_z[contrast_index]))),
            "effective_max_abs_z": float(np.nanmax(np.abs(effective_z[contrast_index]))),
            "raw_summary": contrast_raw["summary"],
            "effective_summary": contrast_effective["summary"],
            "comparison_type": "raw 4D posterior artifact versus reduced effective posterior artifact for the same external-test realization",
        },
        "systematic": systematic,
    }
    figure_path = output_dir / "figure_raw_vs_effective_corner.png"
    contrast_figure_path = output_dir / "figure_raw_bad_effective_good_corner.png"
    systematic_figure_path = output_dir / "figure_systematic_recovery_comparison.png"
    summary_path = output_dir / "raw_vs_effective_degeneracy_summary.md"
    results_path = output_dir / "raw_vs_effective_degeneracy_results.json"
    table_path = output_dir / "table_systematic_recovery_comparison.md"
    csv_path = output_dir / "table_systematic_recovery_comparison.csv"
    _build_comparison_figure(raw, effective, figure_path)
    _build_raw_bad_effective_good_figure(contrast_raw, contrast_effective, contrast_figure_path)
    _build_systematic_recovery_figure(raw_z, effective_z, selected_index=contrast_index, output_path=systematic_figure_path)
    _write_systematic_table(table_path, systematic)
    _write_systematic_csv(csv_path, systematic)
    _write_summary(summary_path, results)
    results_path.write_text(json.dumps(as_serializable(results), indent=2), encoding="utf-8")
    return results


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--raw-artifact-path", type=Path, default=DEFAULT_RAW_ARTIFACT_PATH)
    parser.add_argument("--effective-artifact-path", type=Path, default=DEFAULT_EFFECTIVE_ARTIFACT_PATH)
    parser.add_argument("--dataset-path", type=Path, default=DEFAULT_EXTERNAL_DATASET_PATH)
    parser.add_argument("--raw-external-results-path", type=Path, default=DEFAULT_RAW_EXTERNAL_RESULTS_PATH)
    parser.add_argument("--effective-results-path", type=Path, default=ROOT / "outputs" / "reduced_recovered_vs_truth_phi_eff_20260423" / "reduced_recovered_vs_truth_results.json")
    parser.add_argument("--sample-index", type=int, default=None)
    parser.add_argument("--contrast-sample-index", type=int, default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--num-posterior-samples", type=int, default=4096)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    generate_raw_vs_effective_degeneracy_package(
        output_dir=args.output_dir,
        raw_artifact_path=args.raw_artifact_path,
        effective_artifact_path=args.effective_artifact_path,
        dataset_path=args.dataset_path,
        raw_external_results_path=args.raw_external_results_path,
        effective_results_path=args.effective_results_path,
        sample_index=args.sample_index,
        contrast_sample_index=args.contrast_sample_index,
        device=args.device,
        num_posterior_samples=args.num_posterior_samples,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
