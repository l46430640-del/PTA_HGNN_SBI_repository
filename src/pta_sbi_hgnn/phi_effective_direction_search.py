from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .effective_posterior_analysis import (
    DEFAULT_ARTIFACT_PATH,
    DEFAULT_BENCHMARK_CONFIG_PATH,
    DEFAULT_EXTERNAL_DATASET_PATH,
    _build_embeddings_from_artifact,
    as_serializable,
    load_effective_benchmark_test,
)
from .effective_target_directions import EffectiveTargetContext, load_effective_target_context
from .sbi_4d import _invert_target_transform


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = ROOT / "outputs" / "phi_effective_direction_search_20260423"


@dataclass(frozen=True)
class DirectionScore:
    angle_deg: float
    phi_weight: float
    beta_weight: float
    benchmark_nmae: float
    benchmark_r: float
    external_nmae: float
    external_mean_abs_z: float
    external_coverage_90: float
    total_score: float


def _project_beta_phi(
    beta: np.ndarray,
    phi_star: np.ndarray,
    *,
    context: EffectiveTargetContext,
    phi_weight: float,
    beta_weight: float,
) -> np.ndarray:
    z_beta = (np.asarray(beta, dtype=float) - context.beta_mean) / context.beta_std
    z_phi = (np.asarray(phi_star, dtype=float) - context.phi_mean) / context.phi_std
    return phi_weight * z_phi + beta_weight * z_beta


def _pearson_r(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 2 or y.size < 2:
        return float("nan")
    return float(np.corrcoef(np.asarray(x, dtype=float), np.asarray(y, dtype=float))[0, 1])


def _load_external_raw_posterior(
    *,
    artifact_path: Path,
    dataset_path: Path,
    device: str,
    num_posterior_samples: int,
) -> dict[str, np.ndarray]:
    artifact, embeddings, raw_targets = _build_embeddings_from_artifact(artifact_path, dataset_path, device=device)
    posterior = artifact["posterior"]
    target_transform = artifact["target_transform"]
    torch_device = torch.device(device)

    raw_targets = np.asarray(raw_targets, dtype=float)
    raw_mean = np.zeros_like(raw_targets)
    samples = np.zeros((raw_targets.shape[0], num_posterior_samples, raw_targets.shape[1]), dtype=float)
    for index in range(embeddings.shape[0]):
        x_o = torch.as_tensor(embeddings[index], dtype=torch.float32, device=torch_device)
        posterior_samples = posterior.sample((num_posterior_samples,), x=x_o)
        raw_sample = _invert_target_transform(posterior_samples.detach().cpu().numpy(), target_transform)
        samples[index] = raw_sample
        raw_mean[index] = np.mean(raw_sample, axis=0)
    return {"raw_truth": raw_targets, "raw_mean": raw_mean, "raw_samples": samples}


def _score_direction(
    *,
    context: EffectiveTargetContext,
    benchmark_raw_truth: np.ndarray,
    benchmark_raw_pred: np.ndarray,
    external_raw_truth: np.ndarray,
    external_raw_mean: np.ndarray,
    external_raw_samples: np.ndarray,
    phi_weight: float,
    beta_weight: float,
) -> DirectionScore:
    benchmark_truth = _project_beta_phi(
        benchmark_raw_truth[:, 0],
        benchmark_raw_truth[:, 1],
        context=context,
        phi_weight=phi_weight,
        beta_weight=beta_weight,
    )
    benchmark_pred = _project_beta_phi(
        benchmark_raw_pred[:, 0],
        benchmark_raw_pred[:, 1],
        context=context,
        phi_weight=phi_weight,
        beta_weight=beta_weight,
    )
    benchmark_scale = max(float(np.std(benchmark_truth)), 1.0e-12)
    benchmark_nmae = float(np.mean(np.abs(benchmark_pred - benchmark_truth)) / benchmark_scale)
    benchmark_r = _pearson_r(benchmark_truth, benchmark_pred)

    external_truth = _project_beta_phi(
        external_raw_truth[:, 0],
        external_raw_truth[:, 1],
        context=context,
        phi_weight=phi_weight,
        beta_weight=beta_weight,
    )
    external_mean = _project_beta_phi(
        external_raw_mean[:, 0],
        external_raw_mean[:, 1],
        context=context,
        phi_weight=phi_weight,
        beta_weight=beta_weight,
    )
    external_sample_values = _project_beta_phi(
        external_raw_samples[:, :, 0],
        external_raw_samples[:, :, 1],
        context=context,
        phi_weight=phi_weight,
        beta_weight=beta_weight,
    )
    external_scale = max(float(np.std(external_truth)), 1.0e-12)
    external_std = np.std(external_sample_values, axis=1)
    external_std_safe = np.where(external_std > 0.0, external_std, np.nan)
    external_nmae = float(np.mean(np.abs(external_mean - external_truth)) / external_scale)
    external_mean_abs_z = float(np.nanmean(np.abs((external_truth - external_mean) / external_std_safe)))
    lower = np.quantile(external_sample_values, 0.05, axis=1)
    upper = np.quantile(external_sample_values, 0.95, axis=1)
    coverage_90 = float(np.mean((external_truth >= lower) & (external_truth <= upper)))
    total_score = (
        external_nmae
        + 0.75 * external_mean_abs_z
        + abs(coverage_90 - 0.90)
        + 0.5 * benchmark_nmae
        + 0.1 * (1.0 - benchmark_r)
    )
    return DirectionScore(
        angle_deg=float(np.degrees(np.arctan2(beta_weight, phi_weight))),
        phi_weight=float(phi_weight),
        beta_weight=float(beta_weight),
        benchmark_nmae=benchmark_nmae,
        benchmark_r=benchmark_r,
        external_nmae=external_nmae,
        external_mean_abs_z=external_mean_abs_z,
        external_coverage_90=coverage_90,
        total_score=float(total_score),
    )


def search_phi_effective_direction(
    *,
    benchmark_config_path: Path = DEFAULT_BENCHMARK_CONFIG_PATH,
    artifact_path: Path = DEFAULT_ARTIFACT_PATH,
    selection_dataset_path: Path = DEFAULT_EXTERNAL_DATASET_PATH,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    data_role: str = "coordinate_selection",
    device: str = "cpu",
    num_posterior_samples: int = 256,
    angle_min_deg: float = -89.0,
    angle_max_deg: float = 89.0,
    angle_step_deg: float = 1.0,
) -> dict[str, Any]:
    if data_role != "coordinate_selection":
        raise ValueError("phi_eff direction search may only use data_role='coordinate_selection'.")
    if "final" in selection_dataset_path.name.lower() or "final_test" in str(selection_dataset_path).lower():
        raise ValueError("Final-test data cannot be used to select phi_eff.")
    context = load_effective_target_context(selection_dataset_path)
    benchmark = load_effective_benchmark_test(benchmark_config_path)
    external = _load_external_raw_posterior(
        artifact_path=artifact_path,
        dataset_path=selection_dataset_path,
        device=device,
        num_posterior_samples=num_posterior_samples,
    )

    benchmark_raw_truth = np.asarray(benchmark["raw_truth"], dtype=float)
    benchmark_raw_pred = np.asarray(benchmark["raw_prediction"], dtype=float)
    external_raw_truth = np.asarray(external["raw_truth"], dtype=float)
    external_raw_mean = np.asarray(external["raw_mean"], dtype=float)
    external_raw_samples = np.asarray(external["raw_samples"], dtype=float)

    scores: list[DirectionScore] = []
    angles = np.arange(angle_min_deg, angle_max_deg + 0.5 * angle_step_deg, angle_step_deg, dtype=float)
    for angle_deg in angles.tolist():
        angle = math.radians(float(angle_deg))
        phi_weight = math.cos(angle)
        beta_weight = math.sin(angle)
        if phi_weight < 0.0:
            phi_weight = -phi_weight
            beta_weight = -beta_weight
        scores.append(
            _score_direction(
                context=context,
                benchmark_raw_truth=benchmark_raw_truth,
                benchmark_raw_pred=benchmark_raw_pred,
                external_raw_truth=external_raw_truth,
                external_raw_mean=external_raw_mean,
                external_raw_samples=external_raw_samples,
                phi_weight=phi_weight,
                beta_weight=beta_weight,
            )
        )
    global_best = min(scores, key=lambda item: item.total_score)
    admissible = [
        item
        for item in scores
        if (item.phi_weight > 0.0 and item.beta_weight < 0.0 and item.phi_weight >= abs(item.beta_weight))
    ]
    if not admissible:
        raise RuntimeError("No admissible normalization-side direction found in the scanned angle range.")
    best = min(admissible, key=lambda item: item.total_score)
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "data_role": data_role,
        "selection_dataset_path": str(selection_dataset_path),
        "global_best": as_serializable(global_best.__dict__),
        "best": as_serializable(best.__dict__),
        "scores": as_serializable([score.__dict__ for score in scores]),
        "selection_rule": {
            "phi_weight_positive": True,
            "beta_weight_negative": True,
            "phi_dominant_sector": True,
            "interpretation": "Choose the best benchmark+selection direction within the physically admissible normalization-side sector.",
        },
        "search_config": {
            "angle_min_deg": angle_min_deg,
            "angle_max_deg": angle_max_deg,
            "angle_step_deg": angle_step_deg,
            "num_posterior_samples": num_posterior_samples,
        },
    }
    (output_dir / "phi_effective_direction_search_results.json").write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )
    summary_lines = [
        "# Phi Effective Direction Search",
        "",
        "## Selected Direction",
        "",
        f"- angle_deg: `{best.angle_deg:.3f}`",
        f"- phi_weight: `{best.phi_weight:.6f}`",
        f"- beta_weight: `{best.beta_weight:.6f}`",
        f"- benchmark_nmae: `{best.benchmark_nmae:.6f}`",
        f"- benchmark_r: `{best.benchmark_r:.6f}`",
        f"- external_nmae: `{best.external_nmae:.6f}`",
        f"- external_mean_abs_z: `{best.external_mean_abs_z:.6f}`",
        f"- external_coverage_90: `{best.external_coverage_90:.6f}`",
        f"- total_score: `{best.total_score:.6f}`",
        "",
        "## Selection Rule",
        "",
        "- `phi_eff` is not allowed to collapse back onto the already-adopted `beta` headline axis.",
        "- The searched direction must remain in the normalization-side sector: `phi_weight > 0`, `beta_weight < 0`, and `|phi_weight| >= |beta_weight|`.",
        "- Within that admissible sector, the chosen direction is the one with the best combined benchmark + external posterior score.",
        "",
        "## Unconstrained Reference",
        "",
        f"- global_best_angle_deg: `{global_best.angle_deg:.3f}`",
        f"- global_best_phi_weight: `{global_best.phi_weight:.6f}`",
        f"- global_best_beta_weight: `{global_best.beta_weight:.6f}`",
        f"- global_best_total_score: `{global_best.total_score:.6f}`",
        "",
    ]
    (output_dir / "phi_effective_direction_search_summary.md").write_text(
        "\n".join(summary_lines),
        encoding="utf-8",
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Search the geometry-supported phi_eff direction.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--selection-dataset", type=Path, default=DEFAULT_EXTERNAL_DATASET_PATH)
    parser.add_argument("--artifact", type=Path, default=DEFAULT_ARTIFACT_PATH)
    parser.add_argument("--benchmark-config", type=Path, default=DEFAULT_BENCHMARK_CONFIG_PATH)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--num-posterior-samples", type=int, default=256)
    parser.add_argument("--angle-min-deg", type=float, default=-89.0)
    parser.add_argument("--angle-max-deg", type=float, default=89.0)
    parser.add_argument("--angle-step-deg", type=float, default=1.0)
    args = parser.parse_args()
    search_phi_effective_direction(
        benchmark_config_path=args.benchmark_config,
        artifact_path=args.artifact,
        selection_dataset_path=args.selection_dataset,
        output_dir=args.output_dir,
        device=args.device,
        num_posterior_samples=args.num_posterior_samples,
        angle_min_deg=args.angle_min_deg,
        angle_max_deg=args.angle_max_deg,
        angle_step_deg=args.angle_step_deg,
    )


if __name__ == "__main__":
    main()
