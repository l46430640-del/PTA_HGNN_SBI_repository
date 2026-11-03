from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .effective_posterior_analysis import DEFAULT_EXTERNAL_DATASET_PATH, _build_embeddings_from_artifact, as_serializable
from .effective_target_directions import (
    PHI_EFF_BETA_WEIGHT,
    PHI_EFF_PHI_WEIGHT,
    load_effective_target_context,
    m_eff_definition,
    phi_eff_definition,
)
from .parameter_response_figure import M_EFF_LOGM_WEIGHT, M_EFF_PHI_WEIGHT
from .raw_vs_effective_degeneracy_figure import DEFAULT_RAW_ARTIFACT_PATH, DEFAULT_RAW_EXTERNAL_RESULTS_PATH
from .sbi_4d import _invert_target_transform
from .plot_style import add_panel_labels, apply_paper_style, color_for, save_figure, style_axis


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = ROOT / "outputs" / "effective_basis_information_geometry_20260424"
MASS_PIVOT_MSUN = 1.0e10
apply_paper_style()


def _unit(vector: np.ndarray) -> np.ndarray:
    values = np.asarray(vector, dtype=float)
    norm = float(np.linalg.norm(values))
    if norm <= 0.0:
        raise ValueError("Cannot normalize a zero vector.")
    return values / norm


def _canonicalize_sign(vector: np.ndarray, reference: np.ndarray) -> np.ndarray:
    vec = _unit(vector)
    ref = _unit(reference)
    return vec if float(np.dot(vec, ref)) >= 0.0 else -vec


def alignment(vector: np.ndarray, reference: np.ndarray) -> float:
    return float(abs(np.dot(_unit(vector), _unit(reference))))


def _eigvecs_from_covariance(samples: np.ndarray) -> dict[str, np.ndarray | float]:
    values = np.asarray(samples, dtype=float)
    covariance = np.cov(values, rowvar=False)
    covariance = np.asarray(covariance, dtype=float)
    evals, evecs = np.linalg.eigh(covariance)
    order = np.argsort(evals)
    evals = evals[order]
    evecs = evecs[:, order]
    return {
        "covariance": covariance,
        "small_variance_eigenvalue": float(evals[0]),
        "large_variance_eigenvalue": float(evals[-1]),
        "precision_major_eigenvector": evecs[:, 0],
        "covariance_major_eigenvector": evecs[:, -1],
        "condition_number": float(max(evals[-1], 1.0e-30) / max(evals[0], 1.0e-30)),
    }


def _select_indices(raw_external_results_path: Path, *, max_samples: int) -> np.ndarray:
    payload = json.loads(raw_external_results_path.read_text(encoding="utf-8"))
    truth = np.asarray(payload["posterior_examples"]["truth"], dtype=float)
    posterior_mean = np.asarray(payload["posterior_examples"]["posterior_mean"], dtype=float)
    posterior_std = np.asarray(payload["posterior_examples"]["posterior_std"], dtype=float)
    z = (truth - posterior_mean) / np.where(posterior_std > 0.0, posterior_std, np.nan)
    max_abs_z = np.nanmax(np.abs(z), axis=1)
    finite = np.flatnonzero(np.isfinite(max_abs_z))
    if finite.size <= max_samples:
        return finite.astype(int)
    quantiles = np.linspace(0.05, 0.95, max_samples)
    targets = np.quantile(max_abs_z[finite], quantiles)
    selected: list[int] = []
    used: set[int] = set()
    for target in targets:
        order = finite[np.argsort(np.abs(max_abs_z[finite] - target))]
        for idx in order:
            idx_int = int(idx)
            if idx_int not in used:
                selected.append(idx_int)
                used.add(idx_int)
                break
    return np.asarray(selected, dtype=int)


def _standardized_planes(raw_samples: np.ndarray, target_names: tuple[str, ...]) -> dict[str, np.ndarray]:
    lookup = {name: idx for idx, name in enumerate(target_names)}
    missing = {"phi_star", "M_BH_max", "beta"}.difference(lookup)
    if missing:
        raise ValueError(f"Raw target names are missing required coordinates: {sorted(missing)}")
    context = load_effective_target_context()
    phi = raw_samples[:, lookup["phi_star"]]
    beta = raw_samples[:, lookup["beta"]]
    ell_m = np.log10(np.clip(raw_samples[:, lookup["M_BH_max"]] / MASS_PIVOT_MSUN, 1.0e-30, None))
    z_phi = (phi - context.phi_mean) / context.phi_std
    z_beta = (beta - context.beta_mean) / context.beta_std
    z_logm = (ell_m - context.logm_mean) / context.logm_std
    return {
        "phi_beta": np.column_stack([z_phi, z_beta]),
        "phi_logm": np.column_stack([z_phi, z_logm]),
    }


def _sample_raw_posterior_planes(
    *,
    artifact_path: Path,
    dataset_path: Path,
    raw_external_results_path: Path,
    device: str,
    num_posterior_samples: int,
    max_realizations: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    artifact, embeddings, _ = _build_embeddings_from_artifact(artifact_path, dataset_path, device=device)
    posterior = artifact["posterior"]
    target_transform = artifact["target_transform"]
    target_names = tuple(str(item) for item in artifact["training_metadata"]["artifact_metadata"]["target_names"])
    indices = _select_indices(raw_external_results_path, max_samples=max_realizations)
    torch_device = torch.device(device)
    phi_reference = np.array([PHI_EFF_PHI_WEIGHT, PHI_EFF_BETA_WEIGHT], dtype=float)
    mass_reference = np.array([M_EFF_PHI_WEIGHT, M_EFF_LOGM_WEIGHT], dtype=float)
    records: list[dict[str, Any]] = []
    phi_precision_vectors: list[np.ndarray] = []
    mass_precision_vectors: list[np.ndarray] = []

    for idx in indices:
        x_o = torch.as_tensor(embeddings[int(idx)], dtype=torch.float32, device=torch_device)
        posterior_samples = posterior.sample((num_posterior_samples,), x=x_o)
        raw_samples = _invert_target_transform(posterior_samples.detach().cpu().numpy(), target_transform)
        planes = _standardized_planes(raw_samples, target_names)
        phi_eigs = _eigvecs_from_covariance(planes["phi_beta"])
        mass_eigs = _eigvecs_from_covariance(planes["phi_logm"])
        phi_precision = _canonicalize_sign(np.asarray(phi_eigs["precision_major_eigenvector"], dtype=float), phi_reference)
        mass_precision = _canonicalize_sign(np.asarray(mass_eigs["precision_major_eigenvector"], dtype=float), mass_reference)
        phi_cov_major = _canonicalize_sign(np.asarray(phi_eigs["covariance_major_eigenvector"], dtype=float), phi_reference)
        mass_cov_major = _canonicalize_sign(np.asarray(mass_eigs["covariance_major_eigenvector"], dtype=float), mass_reference)
        phi_precision_vectors.append(phi_precision)
        mass_precision_vectors.append(mass_precision)
        records.append(
            {
                "sample_index": int(idx),
                "phi_eff_alignment_with_precision_axis": alignment(phi_precision, phi_reference),
                "phi_eff_alignment_with_covariance_major_axis": alignment(phi_cov_major, phi_reference),
                "m_eff_alignment_with_precision_axis": alignment(mass_precision, mass_reference),
                "m_eff_alignment_with_covariance_major_axis": alignment(mass_cov_major, mass_reference),
                "phi_beta_condition_number": phi_eigs["condition_number"],
                "phi_logm_condition_number": mass_eigs["condition_number"],
                "phi_precision_axis": phi_precision,
                "mass_precision_axis": mass_precision,
            }
        )
    vectors = {
        "phi_precision_axes": np.asarray(phi_precision_vectors, dtype=float),
        "mass_precision_axes": np.asarray(mass_precision_vectors, dtype=float),
        "phi_reference": phi_reference,
        "mass_reference": mass_reference,
        "indices": indices,
    }
    return records, vectors


def _summarize_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    def values(key: str) -> np.ndarray:
        return np.asarray([record[key] for record in records], dtype=float)

    keys = (
        "phi_eff_alignment_with_precision_axis",
        "phi_eff_alignment_with_covariance_major_axis",
        "m_eff_alignment_with_precision_axis",
        "m_eff_alignment_with_covariance_major_axis",
        "phi_beta_condition_number",
        "phi_logm_condition_number",
    )
    summary: dict[str, Any] = {"n_realizations": len(records)}
    for key in keys:
        arr = values(key)
        summary[key] = {
            "median": float(np.median(arr)),
            "mean": float(np.mean(arr)),
            "p16": float(np.quantile(arr, 0.16)),
            "p84": float(np.quantile(arr, 0.84)),
        }
    summary["interpretation"] = (
        "The information-geometry check is supportive if alignments are high, "
        "and partial if they are moderate. It should not be used to claim a unique Fisher-derived basis unless the alignment is near unity."
    )
    return summary


def _plot_unit_circle_axes(axis: plt.Axes, vectors: np.ndarray, reference: np.ndarray, title: str, labels: tuple[str, str]) -> None:
    theta = np.linspace(0.0, 2.0 * np.pi, 256)
    axis.plot(np.cos(theta), np.sin(theta), color="#D1D5DB", linewidth=0.8)
    for vector in vectors:
        vec = _canonicalize_sign(vector, reference)
        axis.plot([0.0, vec[0]], [0.0, vec[1]], color="#9CA3AF", alpha=0.30, linewidth=0.75)
    median_vec = _unit(np.median(vectors, axis=0))
    median_vec = _canonicalize_sign(median_vec, reference)
    ref = _unit(reference)
    axis.arrow(0.0, 0.0, median_vec[0], median_vec[1], color=color_for("effective"), width=0.010, length_includes_head=True, label="median precision axis")
    axis.arrow(0.0, 0.0, ref[0], ref[1], color=color_for("external"), width=0.010, length_includes_head=True, label="adopted effective direction")
    axis.set_aspect("equal", adjustable="box")
    axis.set_xlim(-1.08, 1.08)
    axis.set_ylim(-1.08, 1.08)
    axis.axhline(0.0, color="#E5E7EB", linewidth=0.7)
    axis.axvline(0.0, color="#E5E7EB", linewidth=0.7)
    axis.set_xlabel(labels[0])
    axis.set_ylabel(labels[1])
    axis.set_title(title)


def _build_figure(output_path: Path, vectors: dict[str, Any], summary: dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.9), constrained_layout=True)
    _plot_unit_circle_axes(
        axes[0],
        np.asarray(vectors["phi_precision_axes"], dtype=float),
        np.asarray(vectors["phi_reference"], dtype=float),
        r"$\phi_\star-\beta$ precision axes",
        (r"$z(\phi_\star)$", r"$z(\beta)$"),
    )
    _plot_unit_circle_axes(
        axes[1],
        np.asarray(vectors["mass_precision_axes"], dtype=float),
        np.asarray(vectors["mass_reference"], dtype=float),
        r"$\phi_\star-\log M$ precision axes",
        (r"$z(\phi_\star)$", r"$z(\ell_M)$"),
    )
    metrics = [
        ("phi precision", summary["phi_eff_alignment_with_precision_axis"]["median"]),
        ("phi cov-major", summary["phi_eff_alignment_with_covariance_major_axis"]["median"]),
        ("mass precision", summary["m_eff_alignment_with_precision_axis"]["median"]),
        ("mass cov-major", summary["m_eff_alignment_with_covariance_major_axis"]["median"]),
    ]
    axes[2].barh(
        [m[0] for m in metrics],
        [m[1] for m in metrics],
        color=[color_for("phi_eff"), "#F0A36F", color_for("m_eff"), "#75C2A5"],
    )
    axes[2].set_xlim(0.0, 1.0)
    axes[2].set_xlabel("median |cos(angle)|")
    axes[2].set_title("Alignment with adopted directions")
    style_axis(axes[2], grid=False, xgrid=True)
    axes[0].legend(frameon=False, fontsize=8, loc="lower left")
    add_panel_labels(axes)
    fig.suptitle("Posterior information geometry of effective directions", y=1.04)
    save_figure(fig, output_path)


def _write_summary(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# Effective-basis Information-geometry Summary",
        "",
        "This package checks whether the adopted effective directions are supported by posterior covariance / precision geometry in standardized raw-coordinate planes.",
        "",
        "## Main Diagnostics",
        "",
        f"- realizations sampled: `{summary['n_realizations']}`",
        f"- median alignment of `phi_eff` with the precision axis in the `(z(phi_star), z(beta))` plane: `{summary['phi_eff_alignment_with_precision_axis']['median']:.3f}`",
        f"- median alignment of `phi_eff` with the covariance-major axis in the same plane: `{summary['phi_eff_alignment_with_covariance_major_axis']['median']:.3f}`",
        f"- median alignment of `m_eff` with the precision axis in the `(z(phi_star), z(logM))` plane: `{summary['m_eff_alignment_with_precision_axis']['median']:.3f}`",
        f"- median alignment of `m_eff` with the covariance-major axis in the same plane: `{summary['m_eff_alignment_with_covariance_major_axis']['median']:.3f}`",
        "",
        "## Reading",
        "",
        "High alignment with a precision axis would support an eigen-direction interpretation. Moderate alignment should be written as partial posterior-geometry support, not as a derivation of a unique Fisher basis.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def generate_effective_basis_information_geometry_package(
    *,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    artifact_path: Path = DEFAULT_RAW_ARTIFACT_PATH,
    dataset_path: Path = DEFAULT_EXTERNAL_DATASET_PATH,
    raw_external_results_path: Path = DEFAULT_RAW_EXTERNAL_RESULTS_PATH,
    device: str = "cpu",
    num_posterior_samples: int = 2048,
    max_realizations: int = 32,
) -> dict[str, Any]:
    records, vectors = _sample_raw_posterior_planes(
        artifact_path=artifact_path,
        dataset_path=dataset_path,
        raw_external_results_path=raw_external_results_path,
        device=device,
        num_posterior_samples=num_posterior_samples,
        max_realizations=max_realizations,
    )
    summary = _summarize_records(records)
    results = {
        "summary": summary,
        "records": records,
        "definitions": {
            "phi_eff": phi_eff_definition(),
            "m_eff": m_eff_definition(),
            "phi_eff_vector_in_phi_beta_plane": vectors["phi_reference"],
            "m_eff_vector_in_phi_logm_plane": vectors["mass_reference"],
        },
        "claim_scope": "posterior covariance / precision geometry diagnostic; no retraining and no unique Fisher-basis claim",
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    _build_figure(output_dir / "figure_effective_basis_eigenvectors.png", vectors, summary)
    _write_summary(output_dir / "effective_basis_information_geometry_summary.md", summary)
    (output_dir / "effective_basis_information_geometry_results.json").write_text(
        json.dumps(as_serializable(results), indent=2),
        encoding="utf-8",
    )
    return results


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--artifact-path", type=Path, default=DEFAULT_RAW_ARTIFACT_PATH)
    parser.add_argument("--dataset-path", type=Path, default=DEFAULT_EXTERNAL_DATASET_PATH)
    parser.add_argument("--raw-external-results-path", type=Path, default=DEFAULT_RAW_EXTERNAL_RESULTS_PATH)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--num-posterior-samples", type=int, default=2048)
    parser.add_argument("--max-realizations", type=int, default=32)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    generate_effective_basis_information_geometry_package(
        output_dir=args.output_dir,
        artifact_path=args.artifact_path,
        dataset_path=args.dataset_path,
        raw_external_results_path=args.raw_external_results_path,
        device=args.device,
        num_posterior_samples=args.num_posterior_samples,
        max_realizations=args.max_realizations,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
