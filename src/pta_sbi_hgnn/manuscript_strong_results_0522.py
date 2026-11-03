from __future__ import annotations

import csv
import dataclasses
import json
import math
from pathlib import Path
from statistics import NormalDist
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import torch

from .effective_target_directions import (
    load_effective_target_context,
    transform_reduced_targets,
)
from .heavy_asset_recovery_0522 import (
    EXTERNAL_DATASET_PATH,
    EXTERNAL_POSTERIOR_DIR,
    HGNN_CHECKPOINT_PATH,
    POSTERIOR_ARTIFACT_PATH,
    ROOT,
    SBI_CONFIG_PATH,
    TRAIN_DATASET_PATH,
    audit_assets,
)
from .hgnn_data_adapter import adapt_residual_v1_formal_dataset
from .sbi_4d import (
    SBI4DConfig,
    _assemble_embedding_matrix,
    _build_embedding_blocks,
    _invert_target_transform,
    load_sbi_4d_config,
    load_sbi_4d_posterior_artifact,
    run_sbi_4d,
    save_sbi_4d_outputs,
)


OUTPUT_DIR = ROOT / "outputs" / "manuscript_strong_results_0522"
REPORT_IMAGE_DIR = ROOT / "reports" / "image"
RAW3D_OUTPUT_DIR = ROOT / "outputs" / "sbi_raw3d_comparison_0522"
RAW3D_ARTIFACT_PATH = RAW3D_OUTPUT_DIR / "sbi_raw3d_posterior_artifact.pt"
ADAPTED_EXTERNAL_PATH = EXTERNAL_POSTERIOR_DIR / "adapted_external_dataset" / "adapted_benchmark_dataset.npz"

MASS_PIVOT_MSUN = 1.0e10
TARGETS = ("beta", "phi_eff", "m_eff")
RAW3D_TARGETS = ("beta", "phi_star", "ell_M")
TARGET_LABELS = {
    "beta": r"$\beta$",
    "phi_eff": r"$\phi_{\rm eff}$",
    "m_eff": r"$m_{\rm eff}$",
    "phi_star": r"$\phi_\star$",
    "ell_M": r"$\ell_M$",
}
TARGET_COLORS = {"beta": "#0072B2", "phi_eff": "#D55E00", "m_eff": "#009E73"}
INK = "#151515"
MUTED = "#596170"
GRID = "#E8EBF0"


FEATURE_SETS: dict[str, tuple[str, ...]] = {
    "full": (
        "total_cross_power_pairs",
        "split_foreground_power_total",
        "split_background_power_total",
        "split_foreground_fourth_total",
        "anisotropy_contrast_per_frequency",
        "foreground_bridge_physical_summary",
        "angular_pair_features",
        "angular_mode_features",
        "angular_physics_features",
        "total_residual_rms_per_pulsar",
        "cadence_summary",
    ),
    "no spectral/frequency": (
        "total_cross_power_pairs",
        "foreground_bridge_physical_summary",
        "angular_pair_features",
        "angular_physics_features",
        "total_residual_rms_per_pulsar",
        "cadence_summary",
    ),
    "no bright-tail": (
        "total_cross_power_pairs",
        "split_foreground_power_total",
        "split_background_power_total",
        "anisotropy_contrast_per_frequency",
        "angular_pair_features",
        "angular_mode_features",
        "angular_physics_features",
        "total_residual_rms_per_pulsar",
        "cadence_summary",
    ),
    "no angular": (
        "split_foreground_power_total",
        "split_background_power_total",
        "split_foreground_fourth_total",
        "foreground_bridge_physical_summary",
        "total_residual_rms_per_pulsar",
        "cadence_summary",
    ),
    "amplitude only": (
        "split_foreground_power_total",
        "split_background_power_total",
        "total_residual_rms_per_pulsar",
    ),
}


def apply_style() -> None:
    mpl.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "mathtext.default": "it",
            "font.size": 7.4,
            "axes.titlesize": 8.0,
            "axes.labelsize": 7.4,
            "xtick.labelsize": 6.6,
            "ytick.labelsize": 6.6,
            "legend.fontsize": 6.5,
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
            "grid.color": GRID,
            "grid.linewidth": 0.45,
            "grid.alpha": 1.0,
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


def save_figure(fig: plt.Figure, stem: str) -> dict[str, str]:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    paths = {"pdf": OUTPUT_DIR / f"{stem}.pdf", "png": OUTPUT_DIR / f"{stem}.png"}
    fig.savefig(paths["pdf"], bbox_inches="tight", facecolor="white")
    fig.savefig(paths["png"], bbox_inches="tight", facecolor="white", dpi=600)
    plt.close(fig)
    for suffix, source in paths.items():
        (REPORT_IMAGE_DIR / f"{stem}.{suffix}").write_bytes(source.read_bytes())
    return {key: str(value) for key, value in paths.items()}


def standardize(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = np.mean(values, axis=0)
    scale = np.std(values, axis=0)
    scale = np.where(scale > 0.0, scale, 1.0)
    return (values - mean) / scale, mean, scale


def safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    if np.std(a) <= 0.0 or np.std(b) <= 0.0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def binomial_sigma(fraction: float, n: int) -> float:
    return float(math.sqrt(max(0.0, fraction * (1.0 - fraction)) / max(1, n)))


def load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as handle:
        return {key: handle[key] for key in handle.files}


def flatten_fields(arrays: dict[str, np.ndarray], fields: tuple[str, ...]) -> np.ndarray:
    n = int(arrays["core_parameters"].shape[0])
    blocks: list[np.ndarray] = []
    for field in fields:
        if field not in arrays:
            continue
        block = np.asarray(arrays[field], dtype=float)
        if block.shape[0] != n:
            continue
        blocks.append(block.reshape(n, -1))
    if not blocks:
        raise ValueError(f"No usable fields for {fields}")
    return np.concatenate(blocks, axis=1)


def core_lookup(arrays: dict[str, np.ndarray]) -> dict[str, int]:
    names = [str(item) for item in arrays["core_parameter_names"].tolist()]
    return {name: i for i, name in enumerate(names)}


def effective_truth_from_arrays(arrays: dict[str, np.ndarray]) -> np.ndarray:
    context = load_effective_target_context(EXTERNAL_DATASET_PATH)
    lookup = core_lookup(arrays)
    beta = np.asarray(arrays["core_parameters"], dtype=float)[:, lookup["beta"]]
    phi = np.asarray(arrays["core_parameters"], dtype=float)[:, lookup["phi_star"]]
    logm = np.log10(np.clip(np.asarray(arrays["core_parameters"], dtype=float)[:, lookup["M_BH_max"]] / MASS_PIVOT_MSUN, 1.0e-30, None))
    z_phi = (phi - context.phi_mean) / context.phi_std
    z_logm = (logm - context.logm_mean) / context.logm_std
    m_eff = 0.181 * z_phi + 0.983 * z_logm
    return transform_reduced_targets(np.column_stack([beta, phi, m_eff]), context=context)


def ensure_raw3d_posterior() -> dict[str, Any]:
    if RAW3D_ARTIFACT_PATH.exists():
        return {"status": "skipped_existing", "artifact_path": RAW3D_ARTIFACT_PATH}
    base = load_sbi_4d_config(SBI_CONFIG_PATH)
    config = dataclasses.replace(
        base,
        dataset_path=str(TRAIN_DATASET_PATH),
        encoder_checkpoint=str(HGNN_CHECKPOINT_PATH),
        output_dir=str(RAW3D_OUTPUT_DIR),
        target_names=("beta", "phi_star", "M_BH_max"),
        output_filename="sbi_raw3d_results.json",
        summary_filename="sbi_raw3d_summary.md",
        posterior_artifact_filename=RAW3D_ARTIFACT_PATH.name,
        max_test_evaluations=256,
    )
    result = run_sbi_4d(config)
    paths = save_sbi_4d_outputs(result, config)
    return {"status": "trained", "paths": paths, "artifact_path": RAW3D_ARTIFACT_PATH}


def build_embeddings_from_artifact(artifact_path: Path, dataset_path: Path) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    artifact = load_sbi_4d_posterior_artifact(artifact_path, device="cpu")
    metadata = artifact["training_metadata"]["artifact_metadata"]
    config = SBI4DConfig(
        dataset_path=str(dataset_path),
        encoder_checkpoint=str(metadata["encoder_checkpoint"]),
        output_dir="",
        target_names=tuple(str(item) for item in metadata["target_names"]),
        dataset_adapter_kind=str(metadata["dataset_adapter_kind"]) if metadata["dataset_adapter_kind"] is not None else None,
        global_feature_fields=tuple(str(item) for item in metadata["global_feature_fields"]),
        angular_conditioning_feature_fields=tuple(str(item) for item in metadata["angular_conditioning_feature_fields"]),
        systematics_feature_field=str(metadata["systematics_feature_field"]) if metadata["systematics_feature_field"] is not None else None,
        auxiliary_bridge_feature_field=str(metadata.get("auxiliary_bridge_feature_field")) if metadata.get("auxiliary_bridge_feature_field") is not None else None,
        bridge_summary_strategy=str(metadata["bridge_summary_strategy"]),
        embedding_strategy=str(metadata["embedding_strategy"]),
        seed=2026,
        device="cpu",
    )
    (
        base_embeddings,
        targets,
        component_groups,
        conditional_summary,
        systematics_summary,
        bridge_summary,
        auxiliary_bridge_summary,
        _,
    ) = _build_embedding_blocks(config)
    preprocessing = artifact["preprocessing"]
    embeddings = _assemble_embedding_matrix(
        base_embeddings,
        component_groups=component_groups,
        embedding_standardizer=preprocessing["embedding_standardizer"],
        bridge_summary_strategy=config.bridge_summary_strategy,
        conditional_summary=conditional_summary,
        conditional_standardizer=preprocessing.get("conditional_standardizer"),
        systematics_summary=systematics_summary,
        systematics_standardizer=preprocessing.get("systematics_standardizer"),
        bridge_summary=bridge_summary,
        bridge_standardizer=preprocessing.get("bridge_standardizer"),
        auxiliary_bridge_summary=auxiliary_bridge_summary,
        auxiliary_bridge_standardizer=preprocessing.get("auxiliary_bridge_standardizer"),
    )
    return artifact, embeddings, np.asarray(targets, dtype=float)


def summarize_samples(truth: np.ndarray, samples: np.ndarray, names: tuple[str, ...]) -> dict[str, Any]:
    means = np.mean(samples, axis=1)
    stds = np.std(samples, axis=1)
    lower = {level: np.quantile(samples, 0.5 * (1.0 - level), axis=1) for level in (0.5, 0.8, 0.9)}
    upper = {level: np.quantile(samples, 1.0 - 0.5 * (1.0 - level), axis=1) for level in (0.5, 0.8, 0.9)}
    z = (truth - means) / np.clip(stds, 1.0e-12, None)
    cdf = np.mean(samples <= truth[:, None, :], axis=1)
    residual = means - truth
    truth_std = np.std(truth, axis=0)
    truth_std = np.where(truth_std > 0.0, truth_std, 1.0)
    per_target: dict[str, Any] = {}
    coverage: dict[str, list[float]] = {}
    coverage_sigma: dict[str, list[float]] = {}
    for level in (0.5, 0.8, 0.9):
        key = f"{level:.1f}"
        hits = (truth >= lower[level]) & (truth <= upper[level])
        frac = np.mean(hits, axis=0)
        coverage[key] = frac.tolist()
        coverage_sigma[key] = [binomial_sigma(float(item), truth.shape[0]) for item in frac]
    for i, name in enumerate(names):
        mae = float(np.mean(np.abs(residual[:, i])))
        per_target[name] = {
            "pearson_r": safe_corr(truth[:, i], means[:, i]),
            "mae": mae,
            "rmse": float(np.sqrt(np.mean(residual[:, i] ** 2))),
            "nmae": float(mae / truth_std[i]),
            "posterior_std_mean": float(np.mean(stds[:, i])),
            "median_abs_z": float(np.median(np.abs(z[:, i]))),
            "coverage_90": coverage["0.9"][i],
            "coverage_90_sigma": coverage_sigma["0.9"][i],
            "cdf_mean": float(np.mean(cdf[:, i])),
            "cdf_ks_uniform": float(np.max(np.abs(np.sort(cdf[:, i]) - (np.arange(cdf.shape[0]) + 0.5) / cdf.shape[0]))),
        }
    abs_z = np.abs(z)
    corr = np.corrcoef(residual, rowvar=False)
    return {
        "target_names": names,
        "n": int(truth.shape[0]),
        "per_target": per_target,
        "coverage": coverage,
        "coverage_sigma": coverage_sigma,
        "median_sample_max_abs_z": float(np.median(np.max(abs_z, axis=1))),
        "any_target_gt_2sigma_fraction": float(np.mean(np.any(abs_z > 2.0, axis=1))),
        "any_target_gt_2sigma_sigma": binomial_sigma(float(np.mean(np.any(abs_z > 2.0, axis=1))), truth.shape[0]),
        "mean_posterior_width": float(np.mean(stds)),
        "max_abs_error_corr": float(np.max(np.abs(corr[np.triu_indices_from(corr, k=1)]))) if corr.shape[0] > 1 else 0.0,
        "truth": truth,
        "posterior_mean": means,
        "posterior_std": stds,
        "z_score": z,
        "cdf_at_truth": cdf,
    }


def posterior_samples_transformed(
    artifact_path: Path,
    dataset_path: Path,
    *,
    transform: str,
    num_samples: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    artifact, embeddings, raw_targets = build_embeddings_from_artifact(artifact_path, dataset_path)
    posterior = artifact["posterior"]
    target_transform = artifact["target_transform"]
    context = load_effective_target_context(EXTERNAL_DATASET_PATH)
    output_samples: list[np.ndarray] = []
    output_truth: np.ndarray
    if transform == "effective":
        output_truth = transform_reduced_targets(raw_targets, context=context)
    elif transform == "raw3d":
        output_truth = np.column_stack(
            [
                raw_targets[:, 0],
                raw_targets[:, 1],
                np.log10(np.clip(raw_targets[:, 2] / MASS_PIVOT_MSUN, 1.0e-30, None)),
            ]
        )
    else:
        raise ValueError(transform)

    for index in range(embeddings.shape[0]):
        x_o = torch.as_tensor(embeddings[index], dtype=torch.float32)
        raw = _invert_target_transform(posterior.sample((num_samples,), x=x_o).detach().cpu().numpy(), target_transform)
        if transform == "effective":
            transformed = transform_reduced_targets(raw, context=context)
        else:
            transformed = np.column_stack(
                [
                    raw[:, 0],
                    raw[:, 1],
                    np.log10(np.clip(raw[:, 2] / MASS_PIVOT_MSUN, 1.0e-30, None)),
                ]
            )
        output_samples.append(transformed)
    return output_truth, np.asarray(output_samples, dtype=float)


def posterior_level_comparison() -> dict[str, Any]:
    if not ADAPTED_EXTERNAL_PATH.exists():
        adapt_residual_v1_formal_dataset(EXTERNAL_DATASET_PATH, EXTERNAL_POSTERIOR_DIR / "adapted_external_dataset")
    effective_truth, effective_samples = posterior_samples_transformed(
        POSTERIOR_ARTIFACT_PATH,
        ADAPTED_EXTERNAL_PATH,
        transform="effective",
    )
    raw_truth, raw_samples = posterior_samples_transformed(
        RAW3D_ARTIFACT_PATH,
        ADAPTED_EXTERNAL_PATH,
        transform="raw3d",
    )
    return {
        "status": "posterior_level_complete",
        "n_external": int(effective_truth.shape[0]),
        "effective_3d": summarize_samples(effective_truth, effective_samples, TARGETS),
        "raw_3d_comparison": summarize_samples(raw_truth, raw_samples, RAW3D_TARGETS),
        "source_files": {
            "effective_artifact": POSTERIOR_ARTIFACT_PATH,
            "raw3d_artifact": RAW3D_ARTIFACT_PATH,
            "external_dataset": EXTERNAL_DATASET_PATH,
            "adapted_external_dataset": ADAPTED_EXTERNAL_PATH,
        },
        "interpretation_boundary": (
            "The raw-3D posterior is a comparison baseline only. It is not promoted to the manuscript target set."
        ),
    }


def linear_summary_ablation(arrays: dict[str, np.ndarray]) -> dict[str, Any]:
    y = effective_truth_from_arrays(arrays)
    n = y.shape[0]
    rng = np.random.default_rng(2026)
    order = rng.permutation(np.arange(n))
    train = np.sort(order[: int(0.7 * n)])
    test = np.sort(order[int(0.7 * n) :])
    rows: list[dict[str, Any]] = []
    full_nmae: dict[str, float] = {}
    for setting, fields in FEATURE_SETS.items():
        x = flatten_fields(arrays, fields)
        x_train, xm, xs = standardize(x[train])
        y_train, ym, ys = standardize(y[train])
        weights, *_ = np.linalg.lstsq(x_train, y_train, rcond=None)
        pred = ((x[test] - xm) / xs) @ weights * ys + ym
        residual = pred - y[test]
        truth_std = np.std(y[test], axis=0)
        truth_std = np.where(truth_std > 0.0, truth_std, 1.0)
        nmae = np.mean(np.abs(residual), axis=0) / truth_std
        if setting == "full":
            full_nmae = {target: float(nmae[i]) for i, target in enumerate(TARGETS)}
        for i, target in enumerate(TARGETS):
            rows.append(
                {
                    "setting": setting,
                    "target": target,
                    "nmae": float(nmae[i]),
                    "delta_nmae_vs_full": float(nmae[i] - full_nmae.get(target, nmae[i])),
                    "pearson_r": safe_corr(y[test, i], pred[:, i]),
                    "feature_count": int(x.shape[1]),
                }
            )
    return {
        "status": "linear_summary_projection_ablation_on_recovered_external_set",
        "n_total": int(n),
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        "rows": rows,
        "source_file": ADAPTED_EXTERNAL_PATH,
    }


def finite_source_attribution(arrays: dict[str, np.ndarray]) -> dict[str, Any]:
    truth = effective_truth_from_arrays(arrays)
    meff = truth[:, 2]
    labels = np.asarray(["low", "mid", "high"], dtype=object)
    bins = np.digitize(meff, np.quantile(meff, [1 / 3, 2 / 3]))
    fg2 = np.asarray(arrays["split_foreground_power_total"], dtype=float)
    fg4 = np.asarray(arrays["split_foreground_fourth_total"], dtype=float)
    participation = np.square(np.sum(fg2, axis=1)) / np.clip(np.sum(fg4, axis=1), 1.0e-300, None)
    rows = []
    for i, label in enumerate(labels):
        mask = bins == i
        rows.append(
            {
                "m_eff_bin": str(label),
                "n": int(np.sum(mask)),
                "median_second_moment": float(np.median(np.sum(fg2[mask], axis=1))),
                "median_fourth_moment": float(np.median(np.sum(fg4[mask], axis=1))),
                "median_participation": float(np.median(participation[mask])),
                "median_m_eff": float(np.median(meff[mask])),
            }
        )
    return {
        "status": "complete",
        "rows": rows,
        "interpretation": "High m_eff selects the high-mass-loading and finite-source/bright-tail response in the recovered external set.",
    }


def hd_and_angular_frontier(arrays: dict[str, np.ndarray]) -> dict[str, Any]:
    lookup = core_lookup(arrays)
    bbh = np.asarray(arrays["core_parameters"], dtype=float)[:, lookup["b_BH"]]
    angular = np.asarray(arrays["angular_physics_features"], dtype=float)
    labels = [
        "monopole_ratio_mean",
        "dipole_ratio_mean",
        "quadrupole_ratio_mean",
        "octupole_ratio_mean",
        "cleaned_corr_mean",
        "cleaned_corr_std",
        "anisotropy_rms",
        "anisotropy_mean",
        "anisotropy_delta",
    ]
    correlations = {
        label: safe_corr(bbh, angular[:, i])
        for i, label in enumerate(labels[: angular.shape[1]])
    }
    hd = np.asarray(arrays["hd_template_pairs"], dtype=float)
    sep = np.asarray(arrays["edge_separation_deg"], dtype=float)
    return {
        "hd_response_check": {
            "status": "convention_check_only",
            "n_pairs": int(hd.size),
            "hd_min": float(np.min(hd)),
            "hd_max": float(np.max(hd)),
            "separation_min_deg": float(np.min(sep)),
            "separation_max_deg": float(np.max(sep)),
        },
        "angular_frontier_bbh": {
            "status": "forward_summary_diagnostic",
            "correlations": correlations,
            "max_abs_correlation": float(max(abs(value) for value in correlations.values())),
        },
    }


def write_csv_outputs(comparison: dict[str, Any], ablation: dict[str, Any]) -> None:
    with (OUTPUT_DIR / "posterior_raw3d_vs_effective3d_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["basis", "target", "pearson_r", "nmae", "posterior_std_mean", "coverage_90", "coverage_90_sigma", "median_abs_z"])
        for basis_key, basis_label in (("raw_3d_comparison", "raw_3d"), ("effective_3d", "effective_3d")):
            for target, payload in comparison[basis_key]["per_target"].items():
                writer.writerow(
                    [
                        basis_label,
                        target,
                        payload["pearson_r"],
                        payload["nmae"],
                        payload["posterior_std_mean"],
                        payload["coverage_90"],
                        payload["coverage_90_sigma"],
                        payload["median_abs_z"],
                    ]
                )
    with (OUTPUT_DIR / "summary_ablation_results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["setting", "target", "nmae", "delta_nmae_vs_full", "pearson_r", "feature_count"])
        writer.writeheader()
        for row in ablation["rows"]:
            writer.writerow(row)


def plot_strong_summary(comparison: dict[str, Any], ablation: dict[str, Any], finite: dict[str, Any]) -> dict[str, str]:
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.25), constrained_layout=True)

    ax = axes[0]
    basis_labels = ["raw 3D", "effective 3D"]
    med = [
        comparison["raw_3d_comparison"]["median_sample_max_abs_z"],
        comparison["effective_3d"]["median_sample_max_abs_z"],
    ]
    frac = [
        comparison["raw_3d_comparison"]["any_target_gt_2sigma_fraction"],
        comparison["effective_3d"]["any_target_gt_2sigma_fraction"],
    ]
    x = np.arange(2)
    ax.bar(x - 0.16, med, width=0.32, color="#6C7789", label=r"median max $|z|$")
    ax.bar(x + 0.16, frac, width=0.32, color="#A23B72", label=r"any $|z|>2$")
    ax.set_xticks(x, basis_labels)
    ax.set_ylabel("posterior diagnostic")
    ax.set_title("equal dimension")
    ax.grid(axis="y")
    ax.legend(loc="upper right")

    ax = axes[1]
    settings = [row for row in FEATURE_SETS if row != "full"]
    matrix = np.zeros((len(TARGETS), len(settings)))
    for i, target in enumerate(TARGETS):
        for j, setting in enumerate(settings):
            match = [row for row in ablation["rows"] if row["target"] == target and row["setting"] == setting][0]
            matrix[i, j] = match["delta_nmae_vs_full"]
    im = ax.imshow(matrix, cmap="magma_r", aspect="auto")
    ax.set_yticks(np.arange(len(TARGETS)), [TARGET_LABELS[t] for t in TARGETS])
    ax.set_xticks(np.arange(len(settings)), settings, rotation=35, ha="right")
    ax.set_title("summary ablation")
    cbar = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02)
    cbar.set_label(r"$\Delta$NMAE")

    ax = axes[2]
    rows = finite["rows"]
    labels = [row["m_eff_bin"] for row in rows]
    part = [row["median_participation"] for row in rows]
    fourth = [row["median_fourth_moment"] for row in rows]
    ax.plot(labels, part, marker="o", color=TARGET_COLORS["m_eff"], lw=1.1, label="participation")
    ax.set_yscale("log")
    ax.set_ylabel("participation")
    ax2 = ax.twinx()
    ax2.plot(labels, fourth, marker="s", color="#D55E00", lw=1.1, label=r"$H^{(4)}$")
    ax2.set_yscale("log")
    ax2.set_ylabel(r"$H^{(4)}$")
    ax.set_title(r"$m_{\rm eff}$ attribution")
    ax.grid(axis="y")
    return save_figure(fig, "figureS_strong_results_0522")


def plot_calibration(comparison: dict[str, Any]) -> dict[str, str]:
    normal = NormalDist()
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.45), constrained_layout=True)
    ax = axes[0]
    nominal = np.asarray([0.5, 0.8, 0.9])
    for target in TARGETS:
        idx = TARGETS.index(target)
        empirical = np.asarray([comparison["effective_3d"]["coverage"][f"{level:.1f}"][idx] for level in nominal])
        ax.plot(nominal, empirical, marker="o", lw=1.1, color=TARGET_COLORS[target], label=TARGET_LABELS[target])
    ax.plot([0.45, 0.95], [0.45, 0.95], color=MUTED, lw=0.8, ls=":")
    ax.set_xlabel("nominal credible level")
    ax.set_ylabel("empirical coverage")
    ax.set_title("effective posterior calibration")
    ax.grid(True)
    ax.legend(loc="lower right")

    ax = axes[1]
    bins = np.linspace(0, 1, 11)
    cdf = np.asarray(comparison["effective_3d"]["cdf_at_truth"], dtype=float)
    for target in TARGETS:
        idx = TARGETS.index(target)
        ax.hist(cdf[:, idx], bins=bins, histtype="step", lw=1.1, color=TARGET_COLORS[target], label=TARGET_LABELS[target])
    ax.axhline(cdf.shape[0] / 10, color=MUTED, lw=0.8, ls=":")
    ax.set_xlabel("posterior CDF at truth")
    ax.set_ylabel("count")
    ax.set_title("PIT diagnostic")
    ax.legend(loc="upper right")
    return save_figure(fig, "figureS_posterior_calibration_0522")


def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    apply_style()
    asset_status = audit_assets(hash_files=False)
    if not asset_status["ready"]:
        raise RuntimeError("Heavy assets are not ready; run heavy_asset_recovery_0522 first.")
    raw3d_status = ensure_raw3d_posterior()
    adapted_arrays = load_npz(ADAPTED_EXTERNAL_PATH)
    comparison = posterior_level_comparison()
    ablation = linear_summary_ablation(adapted_arrays)
    finite = finite_source_attribution(adapted_arrays)
    angular = hd_and_angular_frontier(adapted_arrays)
    outputs = {
        "asset_status": asset_status,
        "raw3d_training": raw3d_status,
        "posterior_comparison": comparison,
        "summary_ablation": ablation,
        "finite_source_meff_attribution": finite,
        "hd_and_angular_frontier": angular,
    }
    write_json(OUTPUT_DIR / "strong_results_0522.json", outputs)
    write_json(OUTPUT_DIR / "posterior_raw3d_vs_effective3d_results.json", comparison)
    write_json(OUTPUT_DIR / "summary_ablation_results.json", ablation)
    write_json(OUTPUT_DIR / "finite_source_meff_attribution_results.json", finite)
    write_json(OUTPUT_DIR / "hd_angular_frontier_results.json", angular)
    write_csv_outputs(comparison, ablation)
    figures = {
        "strong_summary": plot_strong_summary(comparison, ablation, finite),
        "calibration": plot_calibration(comparison),
    }
    write_json(OUTPUT_DIR / "figure_manifest.json", figures)
    print(json.dumps(to_jsonable({"output_dir": OUTPUT_DIR, "figures": figures}), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
