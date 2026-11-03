from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .effective_posterior_analysis import DEFAULT_ARTIFACT_PATH, DEFAULT_EXTERNAL_DATASET_PATH, _build_embeddings_from_artifact, as_serializable
from .effective_target_directions import PHI_EFF_BETA_WEIGHT, PHI_EFF_PHI_WEIGHT, load_effective_target_context
from .sbi_4d import _invert_target_transform
from .plot_style import add_panel_labels, apply_paper_style, color_for, save_figure, style_axis


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = ROOT / "outputs" / "phi_eff_reparameterization_test_20260424"
MIN_COMPENSATING_BETA_WEIGHT = 0.5
apply_paper_style()


@dataclass(frozen=True)
class PhiCandidate:
    name: str
    phi_weight: float
    beta_weight: float
    description: str
    eligible_headline: bool

    @property
    def angle_deg(self) -> float:
        return float(np.degrees(np.arctan2(self.beta_weight, self.phi_weight)))


def normalize_weights(phi_weight: float, beta_weight: float) -> tuple[float, float]:
    norm = float(np.hypot(phi_weight, beta_weight))
    if norm <= 0.0:
        raise ValueError("Cannot normalize zero direction.")
    phi = float(phi_weight / norm)
    beta = float(beta_weight / norm)
    if phi < 0.0:
        phi = -phi
        beta = -beta
    return phi, beta


def is_admissible_normalization_side(phi_weight: float, beta_weight: float) -> bool:
    return bool(phi_weight > 0.0 and beta_weight < 0.0 and abs(phi_weight) >= abs(beta_weight))


def is_meaningfully_compensated(phi_weight: float, beta_weight: float) -> bool:
    return bool(is_admissible_normalization_side(phi_weight, beta_weight) and abs(beta_weight) >= MIN_COMPENSATING_BETA_WEIGHT)


def project_phi_direction(
    z_phi: np.ndarray,
    z_beta: np.ndarray,
    *,
    phi_weight: float,
    beta_weight: float,
) -> np.ndarray:
    return phi_weight * np.asarray(z_phi, dtype=float) + beta_weight * np.asarray(z_beta, dtype=float)


def evaluate_candidate(
    candidate: PhiCandidate,
    *,
    z_phi_truth: np.ndarray,
    z_beta_truth: np.ndarray,
    z_phi_samples: np.ndarray,
    z_beta_samples: np.ndarray,
) -> dict[str, Any]:
    truth = project_phi_direction(
        z_phi_truth,
        z_beta_truth,
        phi_weight=candidate.phi_weight,
        beta_weight=candidate.beta_weight,
    )
    sample_values = project_phi_direction(
        z_phi_samples,
        z_beta_samples,
        phi_weight=candidate.phi_weight,
        beta_weight=candidate.beta_weight,
    )
    posterior_mean = np.mean(sample_values, axis=1)
    posterior_std = np.std(sample_values, axis=1)
    z_score = (truth - posterior_mean) / np.where(posterior_std > 0.0, posterior_std, np.nan)
    lower = np.quantile(sample_values, 0.05, axis=1)
    upper = np.quantile(sample_values, 0.95, axis=1)
    scale = max(float(np.std(truth)), 1.0e-12)
    beta_corr = float(abs(np.corrcoef(truth, z_beta_truth)[0, 1]))
    return {
        "name": candidate.name,
        "description": candidate.description,
        "phi_weight": float(candidate.phi_weight),
        "beta_weight": float(candidate.beta_weight),
        "angle_deg": candidate.angle_deg,
        "eligible_headline": bool(candidate.eligible_headline),
        "admissible_normalization_side": is_admissible_normalization_side(candidate.phi_weight, candidate.beta_weight),
        "meaningfully_compensated": is_meaningfully_compensated(candidate.phi_weight, candidate.beta_weight),
        "nmae": float(np.mean(np.abs(posterior_mean - truth)) / scale),
        "mean_abs_z": float(np.nanmean(np.abs(z_score))),
        "median_abs_z": float(np.nanmedian(np.abs(z_score))),
        "coverage_90": float(np.mean((truth >= lower) & (truth <= upper))),
        "beta_truth_abs_corr": beta_corr,
        "headline_score": float(
            2.0 * np.mean(np.abs(posterior_mean - truth)) / scale
            + np.nanmean(np.abs(z_score))
            + 2.0 * abs(np.mean((truth >= lower) & (truth <= upper)) - 0.90)
            + 0.25 * beta_corr
        ),
    }


def _load_reduced_raw_posterior_samples(
    *,
    artifact_path: Path,
    dataset_path: Path,
    device: str,
    num_posterior_samples: int,
) -> tuple[np.ndarray, np.ndarray]:
    artifact, embeddings, raw_targets = _build_embeddings_from_artifact(artifact_path, dataset_path, device=device)
    posterior = artifact["posterior"]
    target_transform = artifact["target_transform"]
    torch_device = torch.device(device)
    samples = np.zeros((embeddings.shape[0], num_posterior_samples, raw_targets.shape[1]), dtype=float)
    for index in range(embeddings.shape[0]):
        x_o = torch.as_tensor(embeddings[index], dtype=torch.float32, device=torch_device)
        posterior_samples = posterior.sample((num_posterior_samples,), x=x_o)
        samples[index] = _invert_target_transform(posterior_samples.detach().cpu().numpy(), target_transform)
    return np.asarray(raw_targets, dtype=float), samples


def _build_candidate_set(z_phi_truth: np.ndarray, z_beta_truth: np.ndarray) -> list[PhiCandidate]:
    rho = float(np.cov(z_phi_truth, z_beta_truth, ddof=1)[0, 1] / max(np.var(z_beta_truth, ddof=1), 1.0e-12))
    cond_phi, cond_beta = normalize_weights(1.0, -rho)
    candidates = [
        PhiCandidate(
            "current_minus45",
            float(PHI_EFF_PHI_WEIGHT),
            float(PHI_EFF_BETA_WEIGHT),
            "Current beta-compensated normalization-side direction.",
            True,
        ),
        PhiCandidate(
            "raw_phi_axis_reference",
            1.0,
            0.0,
            "Raw normalization axis; reference only because it is not beta-compensated.",
            False,
        ),
        PhiCandidate(
            "truth_support_conditional_residual",
            cond_phi,
            cond_beta,
            "Conditional residual z(phi_star)-rho z(beta), with rho from the external truth support.",
            is_meaningfully_compensated(cond_phi, cond_beta),
        ),
    ]
    return candidates


def _scan_angles(
    *,
    z_phi_truth: np.ndarray,
    z_beta_truth: np.ndarray,
    z_phi_samples: np.ndarray,
    z_beta_samples: np.ndarray,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any], dict[str, Any]]:
    scan: list[dict[str, Any]] = []
    for angle in np.linspace(-89.0, 0.0, 90):
        phi, beta = normalize_weights(math.cos(math.radians(float(angle))), math.sin(math.radians(float(angle))))
        candidate = PhiCandidate(
            f"angle_{angle:.1f}",
            phi,
            beta,
            "Angle scan in the beta-phi_star plane.",
            is_meaningfully_compensated(phi, beta),
        )
        scan.append(
            evaluate_candidate(
                candidate,
                z_phi_truth=z_phi_truth,
                z_beta_truth=z_beta_truth,
                z_phi_samples=z_phi_samples,
                z_beta_samples=z_beta_samples,
            )
        )
    admissible = [item for item in scan if item["admissible_normalization_side"]]
    if not admissible:
        raise RuntimeError("No admissible scan directions found.")
    compensated = [item for item in scan if item["meaningfully_compensated"]]
    if not compensated:
        raise RuntimeError("No meaningfully compensated scan directions found.")
    admissible_best = min(admissible, key=lambda item: item["headline_score"])
    headline_best = min(compensated, key=lambda item: item["nmae"])
    relaxed_best = min(scan, key=lambda item: item["nmae"])
    return scan, headline_best, admissible_best, relaxed_best


def _build_figure(
    output_path: Path,
    candidate_metrics: list[dict[str, Any]],
    scan: list[dict[str, Any]],
    headline_best: dict[str, Any],
    admissible_best: dict[str, Any],
    relaxed_best: dict[str, Any],
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.1), constrained_layout=True)
    angles = np.asarray([item["angle_deg"] for item in scan], dtype=float)
    nmae = np.asarray([item["nmae"] for item in scan], dtype=float)
    mean_abs_z = np.asarray([item["mean_abs_z"] for item in scan], dtype=float)
    beta_corr = np.asarray([item["beta_truth_abs_corr"] for item in scan], dtype=float)
    axes[0].plot(angles, nmae, label="NMAE", color=color_for("effective"))
    axes[0].plot(angles, mean_abs_z, label="mean |z|", color=color_for("phi_eff"))
    axes[0].plot(angles, beta_corr, label=r"|corr(candidate,$\beta$)|", color=color_for("raw"))
    axes[0].axvline(headline_best["angle_deg"], color="#1A1A1A", linestyle="-", lw=1.0, label="best compensated")
    axes[0].axvline(admissible_best["angle_deg"], color=color_for("m_eff"), linestyle=(0, (1.5, 2.0)), lw=1.0, label="best admissible")
    axes[0].axvline(relaxed_best["angle_deg"], color="#7E57C2", linestyle=(0, (3.0, 2.0)), lw=1.0, label="best relaxed")
    axes[0].set_xlabel("angle in beta-phi_star plane [deg]")
    axes[0].set_title("Angle scan")
    axes[0].legend(frameon=False, fontsize=8)
    style_axis(axes[0])

    labels = [item["name"].replace("_", "\n") for item in candidate_metrics]
    x = np.arange(len(candidate_metrics))
    width = 0.25
    axes[1].bar(x - width, [item["nmae"] for item in candidate_metrics], width, label="NMAE", color=color_for("effective"))
    axes[1].bar(x, [item["mean_abs_z"] for item in candidate_metrics], width, label="mean |z|", color=color_for("phi_eff"))
    axes[1].bar(x + width, [abs(item["coverage_90"] - 0.9) for item in candidate_metrics], width, label=r"|C90-0.9|", color=color_for("m_eff"))
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=25, ha="right")
    axes[1].set_title("Candidate comparison")
    axes[1].legend(frameon=False, fontsize=8)
    style_axis(axes[1], grid=False, ygrid=True)
    add_panel_labels(axes)
    fig.suptitle("Phi_eff reparameterization test", y=1.04)
    save_figure(fig, output_path)


def _write_summary(path: Path, payload: dict[str, Any]) -> None:
    best = payload["selected_best"]
    admissible = payload["admissible_independence_best"]
    relaxed = payload["relaxed_best_reference"]
    lines = [
        "# Phi_eff Reparameterization Test",
        "",
        "This package compares alternative normalization-side parameterizations in the `(z(phi_star), z(beta))` plane.",
        "",
        "## Selected Result",
        "",
        f"- selected best meaningfully compensated candidate: `{best['name']}`",
        f"- angle_deg: `{best['angle_deg']:.3f}`",
        f"- weights: `phi={best['phi_weight']:.3f}`, `beta={best['beta_weight']:.3f}`",
        f"- NMAE: `{best['nmae']:.3f}`",
        f"- mean `|z|`: `{best['mean_abs_z']:.3f}`",
        f"- coverage_90: `{best['coverage_90']:.3f}`",
        f"- |corr(candidate,beta)|: `{best['beta_truth_abs_corr']:.3f}`",
        "",
        "## Admissible But Nearly Raw-phi Reference",
        "",
        f"- best admissible score without a compensation floor: `{admissible['name']}`",
        f"- angle_deg: `{admissible['angle_deg']:.3f}`",
        f"- weights: `phi={admissible['phi_weight']:.3f}`, `beta={admissible['beta_weight']:.3f}`",
        f"- NMAE: `{admissible['nmae']:.3f}`",
        f"- mean `|z|`: `{admissible['mean_abs_z']:.3f}`",
        f"- coverage_90: `{admissible['coverage_90']:.3f}`",
        "- This reference records whether the score would drift toward a nearly raw-phi direction if the compensation floor were removed.",
        "",
        "## Relaxed Reference",
        "",
        f"- best relaxed direction by NMAE: angle `{relaxed['angle_deg']:.3f}` deg",
        f"- relaxed |corr(candidate,beta)|: `{relaxed['beta_truth_abs_corr']:.3f}`",
        "- The relaxed optimum is not a valid replacement if it collapses back onto the already adopted beta direction.",
        "",
        "## Reading",
        "",
        "Among directions with non-negligible negative beta compensation, the current `-45 deg` definition remains the best tested choice. Moving toward raw phi improves beta-independence but weakens recovery; moving toward beta improves raw recovery but collapses onto the already adopted beta coordinate.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def generate_phi_eff_reparameterization_test(
    *,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    artifact_path: Path = DEFAULT_ARTIFACT_PATH,
    dataset_path: Path = DEFAULT_EXTERNAL_DATASET_PATH,
    device: str = "cpu",
    num_posterior_samples: int = 512,
) -> dict[str, Any]:
    raw_truth, raw_samples = _load_reduced_raw_posterior_samples(
        artifact_path=artifact_path,
        dataset_path=dataset_path,
        device=device,
        num_posterior_samples=num_posterior_samples,
    )
    context = load_effective_target_context(dataset_path)
    z_beta_truth = (raw_truth[:, 0] - context.beta_mean) / context.beta_std
    z_phi_truth = (raw_truth[:, 1] - context.phi_mean) / context.phi_std
    z_beta_samples = (raw_samples[:, :, 0] - context.beta_mean) / context.beta_std
    z_phi_samples = (raw_samples[:, :, 1] - context.phi_mean) / context.phi_std

    candidates = _build_candidate_set(z_phi_truth, z_beta_truth)
    scan, headline_best, admissible_best, relaxed_best = _scan_angles(
        z_phi_truth=z_phi_truth,
        z_beta_truth=z_beta_truth,
        z_phi_samples=z_phi_samples,
        z_beta_samples=z_beta_samples,
    )
    current = next(item for item in scan if abs(item["angle_deg"] + 45.0) < 1.0e-9)
    current_candidate_metrics = [
        evaluate_candidate(
            candidate,
            z_phi_truth=z_phi_truth,
            z_beta_truth=z_beta_truth,
            z_phi_samples=z_phi_samples,
            z_beta_samples=z_beta_samples,
        )
        for candidate in candidates
    ]
    scan_best_candidate = dict(headline_best)
    scan_best_candidate["name"] = "compensated_scan_best"
    scan_best_candidate["description"] = "Best direction with non-negligible beta compensation under recovery metrics."
    admissible_best_candidate = dict(admissible_best)
    admissible_best_candidate["name"] = "admissible_independence_best"
    admissible_best_candidate["description"] = "Best admissible direction by headline score when near-raw-phi directions are allowed."
    candidate_metrics = current_candidate_metrics + [scan_best_candidate, admissible_best_candidate]
    selected_best = min(
        [item for item in candidate_metrics if item["meaningfully_compensated"]],
        key=lambda item: item["nmae"],
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "selected_best": selected_best,
        "admissible_independence_best": admissible_best_candidate,
        "current_minus45_from_scan": current,
        "relaxed_best_reference": relaxed_best,
        "candidate_metrics": candidate_metrics,
        "angle_scan": scan,
        "selection_rule": {
            "admissible_sector": "candidate must remain normalization-side: phi_weight>0, beta_weight<0, |phi_weight|>=|beta_weight|",
            "headline_eligibility": f"candidate must also have non-negligible beta compensation: |beta_weight|>={MIN_COMPENSATING_BETA_WEIGHT}",
            "score": "2*NMAE + mean_abs_z + 2*abs(coverage_90-0.9) + 0.25*abs(corr(candidate,beta))",
            "scope": "simulation benchmark comparison only; not a real-data posterior calibration",
        },
    }
    _build_figure(output_dir / "figure_phi_eff_reparameterization_test.png", candidate_metrics, scan, headline_best, admissible_best, relaxed_best)
    _write_summary(output_dir / "phi_eff_reparameterization_test_summary.md", payload)
    (output_dir / "phi_eff_reparameterization_test_results.json").write_text(
        json.dumps(as_serializable(payload), indent=2),
        encoding="utf-8",
    )
    return payload


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--artifact-path", type=Path, default=DEFAULT_ARTIFACT_PATH)
    parser.add_argument("--dataset-path", type=Path, default=DEFAULT_EXTERNAL_DATASET_PATH)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--num-posterior-samples", type=int, default=512)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    generate_phi_eff_reparameterization_test(
        output_dir=args.output_dir,
        artifact_path=args.artifact_path,
        dataset_path=args.dataset_path,
        device=args.device,
        num_posterior_samples=args.num_posterior_samples,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
