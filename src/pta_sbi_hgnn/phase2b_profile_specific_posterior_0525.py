from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import shutil
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import yaml

from .config import load_config
from .hgnn_data_adapter import adapt_residual_v1_formal_dataset
from .phase2_realistic_pta_stress_0525 import (
    PROFILE_CONFIG_DIR as PHASE2A_PROFILE_CONFIG_DIR,
    OUTPUT_DIR as PHASE2A_OUTPUT_DIR,
    REPORT_IMAGE_DIR,
    TARGET_COLORS,
    TARGET_LABELS,
    TARGETS,
    apply_style,
    enrich_adapted_dataset,
    profile_config,
    profile_specs,
    to_jsonable,
    write_csv,
    write_json,
)
from .residual_dataset import generate_residual_v1_pilot_dataset


ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = ROOT / "outputs" / "phase2b_profile_specific_posterior_0525"
CONFIG_DIR = OUTPUT_DIR / "profile_configs"
TRAIN_DATASET_DIR = OUTPUT_DIR / "profile_training_datasets"
ADAPTED_DIR = OUTPUT_DIR / "adapted"
POSTERIOR_DIR = OUTPUT_DIR / "profile_specific_posteriors"
SBI_CONFIG_PATH = ROOT / "configs" / "sbi_reduced_astrophysical_mainline.yaml"
HGNN_CHECKPOINT_PATH = ROOT / "outputs" / "hgnn_train_residual_realism_wsl_16384_formal" / "hgnn_encoder_checkpoint.pt"


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_profile_training_configs() -> dict[str, Any]:
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    records: dict[str, Any] = {}
    for index, spec in enumerate(profile_specs()):
        config = profile_config(spec, four_node=True, seed_offset=200_000 + 1000 * index)
        path = CONFIG_DIR / f"{spec.name}_four_node_train.yaml"
        path.write_text(yaml.safe_dump(to_jsonable(dataclasses.asdict(config)), sort_keys=False), encoding="utf-8")
        records[spec.name] = {
            "profile": spec.name,
            "training_config": str(path),
            "n_pulsars": len(config.pulsars),
            "seed": int(config.seed),
            "external_dataset": str(PHASE2A_OUTPUT_DIR / "posterior_transfer_datasets" / spec.name / "residual_v1_pilot_dataset.npz"),
            "phase2a_profile_config": str(PHASE2A_PROFILE_CONFIG_DIR / f"{spec.name}_four_node.yaml"),
        }
    payload = {
        "status": "complete",
        "route": "profile_specific_four_node_posterior_retraining",
        "scientific_question": "whether profile-matched posterior training repairs the Phase 2A posterior-transfer calibration failure",
        "target_set": list(TARGETS),
        "records": records,
    }
    write_json(OUTPUT_DIR / "phase2b_profile_config_manifest.json", payload)
    return payload


def npz_n_samples(path: Path) -> int | None:
    if not path.exists():
        return None
    try:
        with np.load(path, allow_pickle=False) as handle:
            if "core_parameters" in handle.files:
                return int(handle["core_parameters"].shape[0])
    except Exception:
        return None
    return None


def generate_training_datasets(n_samples: int) -> dict[str, Any]:
    manifest = write_profile_training_configs()
    records: dict[str, Any] = {}
    for spec in profile_specs():
        out_dir = TRAIN_DATASET_DIR / spec.name
        dataset_path = out_dir / "residual_v1_pilot_dataset.npz"
        existing_n = npz_n_samples(dataset_path)
        if existing_n == int(n_samples):
            records[spec.name] = {"status": "skipped_existing", "dataset_path": str(dataset_path), "n_samples": existing_n}
            continue
        config_path = Path(manifest["records"][spec.name]["training_config"])
        t0 = time.time()
        result = generate_residual_v1_pilot_dataset(
            config_path,
            out_dir,
            n_samples=int(n_samples),
            validate=False,
            persist_run_outputs=False,
        )
        records[spec.name] = {
            "status": "generated",
            "elapsed_seconds": time.time() - t0,
            **to_jsonable(result),
        }
        write_json(OUTPUT_DIR / "phase2b_training_dataset_progress.json", records)
    write_json(OUTPUT_DIR / "phase2b_training_dataset_manifest.json", records)
    return records


def adapt_and_enrich_datasets() -> dict[str, Any]:
    records: dict[str, Any] = {}
    for spec in profile_specs():
        train_raw = TRAIN_DATASET_DIR / spec.name / "residual_v1_pilot_dataset.npz"
        external_raw = PHASE2A_OUTPUT_DIR / "posterior_transfer_datasets" / spec.name / "residual_v1_pilot_dataset.npz"
        profile_record: dict[str, Any] = {}
        for split, raw in (("train", train_raw), ("external", external_raw)):
            if not raw.exists():
                profile_record[split] = {"status": "missing_raw", "raw_dataset": str(raw)}
                continue
            adapted_source_dir = ADAPTED_DIR / spec.name / split / "adapted_source"
            adapted_source = Path(adapt_residual_v1_formal_dataset(raw, adapted_source_dir)["dataset_path"])
            enriched_path = ADAPTED_DIR / spec.name / split / "adapted_benchmark_dataset.npz"
            enrich_adapted_dataset(adapted_source, enriched_path)
            profile_record[split] = {
                "status": "ready",
                "raw_dataset": str(raw),
                "adapted_source": str(adapted_source),
                "enriched_dataset": str(enriched_path),
                "n_samples": npz_n_samples(enriched_path),
            }
        records[spec.name] = profile_record
    write_json(OUTPUT_DIR / "phase2b_adapted_dataset_manifest.json", records)
    return records


def train_profile_specific_posteriors(
    *,
    device: str,
    epochs: int,
    posterior_samples: int,
    selection_seeds: int,
    max_test_evaluations: int,
) -> dict[str, Any]:
    from .sbi_4d import load_sbi_4d_config, run_sbi_4d, save_sbi_4d_outputs

    base = load_sbi_4d_config(SBI_CONFIG_PATH)
    records: dict[str, Any] = {}
    for index, spec in enumerate(profile_specs()):
        train_dataset = ADAPTED_DIR / spec.name / "train" / "adapted_benchmark_dataset.npz"
        out_dir = POSTERIOR_DIR / spec.name
        artifact_path = out_dir / f"{spec.name}_effective3d_profile_posterior_artifact.pt"
        result_path = out_dir / f"{spec.name}_effective3d_profile_posterior_results.json"
        if artifact_path.exists() and result_path.exists():
            records[spec.name] = {"status": "skipped_existing", "artifact_path": str(artifact_path), "result_path": str(result_path)}
            continue
        if not train_dataset.exists():
            records[spec.name] = {"status": "missing_train_dataset", "dataset_path": str(train_dataset)}
            continue
        config = replace(
            base,
            dataset_path=str(train_dataset),
            encoder_checkpoint=str(HGNN_CHECKPOINT_PATH),
            output_dir=str(out_dir),
            target_names=TARGETS,
            output_filename=result_path.name,
            summary_filename=f"{spec.name}_effective3d_profile_posterior_summary.md",
            posterior_artifact_filename=artifact_path.name,
            seed=2026 + 17 * index,
            max_num_epochs=int(epochs),
            training_batch_size=256,
            posterior_hidden_features=96,
            posterior_num_transforms=4,
            selection_num_seeds=int(selection_seeds),
            selection_max_evaluations=96,
            max_test_evaluations=int(max_test_evaluations),
            num_posterior_samples=int(posterior_samples),
            device=device,
        )
        t0 = time.time()
        result = run_sbi_4d(config)
        paths = save_sbi_4d_outputs(result, config)
        records[spec.name] = {
            "status": "trained",
            "elapsed_seconds": time.time() - t0,
            "artifact_path": str(artifact_path),
            "result_path": str(result_path),
            "paths": {key: str(value) for key, value in paths.items()},
        }
        write_json(OUTPUT_DIR / "phase2b_training_progress.json", records)
    write_json(OUTPUT_DIR / "phase2b_training_manifest.json", records)
    return records


def evaluate_profile_specific_posteriors(*, posterior_samples: int, max_evaluations: int) -> dict[str, Any]:
    from .sbi_4d import evaluate_saved_sbi_4d_posterior

    rows: list[dict[str, Any]] = []
    examples: dict[str, Any] = {}
    for spec in profile_specs():
        artifact_path = POSTERIOR_DIR / spec.name / f"{spec.name}_effective3d_profile_posterior_artifact.pt"
        external_dataset = ADAPTED_DIR / spec.name / "external" / "adapted_benchmark_dataset.npz"
        if not artifact_path.exists() or not external_dataset.exists():
            rows.append({"profile": spec.name, "status": "missing_artifact_or_external"})
            continue
        result = evaluate_saved_sbi_4d_posterior(
            artifact_path,
            dataset_path=str(external_dataset),
            device="cuda" if device_cuda_available() else "cpu",
            num_posterior_samples=int(posterior_samples),
            max_evaluations=int(max_evaluations),
            seed=3030,
        )
        posterior = result["posterior_examples"]
        truth = np.asarray(posterior["truth"], dtype=float)
        mean = np.asarray(posterior["posterior_mean"], dtype=float)
        std = np.asarray(posterior["posterior_std"], dtype=float)
        cdf = np.asarray(posterior["posterior_cdf_at_truth"], dtype=float)
        z = (truth - mean) / np.maximum(std, 1.0e-30)
        any_gt2 = float(np.mean(np.any(np.abs(z) > 2.0, axis=1)))
        profile_rows = []
        for target_index, target in enumerate(result["target_names"]):
            c90 = float(np.mean((cdf[:, target_index] >= 0.05) & (cdf[:, target_index] <= 0.95)))
            row = {
                "profile": spec.name,
                "status": "evaluated",
                "target": target,
                "n_evaluated": int(result["n_evaluated"]),
                "C90": c90,
                "z_std": float(np.std(z[:, target_index])),
                "posterior_std_mean": float(np.mean(std[:, target_index])),
                "posterior_mean_mae": float(np.mean(np.abs(mean[:, target_index] - truth[:, target_index]))),
                "any_target_abs_z_gt2": any_gt2,
            }
            profile_rows.append(row)
            rows.append(row)
        examples[spec.name] = {
            "target_names": result["target_names"],
            "n_evaluated": int(result["n_evaluated"]),
            "truth": posterior["truth"],
            "posterior_mean": posterior["posterior_mean"],
            "posterior_std": posterior["posterior_std"],
            "posterior_cdf_at_truth": posterior["posterior_cdf_at_truth"],
        }
    compatible = []
    evaluated = sorted({row["profile"] for row in rows if row.get("status") == "evaluated"})
    for profile in evaluated:
        profile_rows = [row for row in rows if row.get("profile") == profile and row.get("status") == "evaluated"]
        any_gt2 = max(float(row.get("any_target_abs_z_gt2", 1.0)) for row in profile_rows)
        min_c90 = min(float(row.get("C90", 0.0)) for row in profile_rows)
        max_zstd = max(float(row.get("z_std", 999.0)) for row in profile_rows)
        if any_gt2 <= 0.50 and min_c90 >= 0.50 and max_zstd <= 2.0:
            compatible.append(profile)
    status = "pass" if len(compatible) >= 4 else ("qualified" if len(compatible) >= 2 else "fail")
    result = {
        "status": status,
        "status_rule": "pass if at least four profile-specific posteriors are calibration-compatible on their external transfer sets",
        "evaluated_profiles": evaluated,
        "calibration_compatible_profiles": compatible,
        "rows": rows,
        "examples_by_profile": examples,
        "posterior_samples": int(posterior_samples),
        "max_evaluations": int(max_evaluations),
    }
    write_json(OUTPUT_DIR / "phase2b_profile_specific_eval_results.json", result)
    write_csv(OUTPUT_DIR / "phase2b_profile_specific_eval_results.csv", rows)
    return result


def device_cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def validation_table() -> dict[str, Any]:
    eval_path = OUTPUT_DIR / "phase2b_profile_specific_eval_results.json"
    if not eval_path.exists():
        result = {"status": "missing", "rows": []}
    else:
        payload = load_json(eval_path)
        rows = [
            {
                "component": "profile_specific_posterior_retraining",
                "status": payload["status"],
                "key_result": f"{len(payload.get('calibration_compatible_profiles', []))}/5 profile-specific posteriors calibration-compatible",
                "manuscript_reading": "profile-specific posterior training repairs profile transfer if status is pass; otherwise variable-node/profile-specific encoder retraining remains required",
            }
        ]
        result = {"status": payload["status"], "rows": rows}
    write_json(OUTPUT_DIR / "phase2b_validation_table.json", result)
    write_csv(OUTPUT_DIR / "phase2b_validation_table.csv", result["rows"])
    return result


def plot_profile_specific_eval() -> dict[str, str] | None:
    eval_path = OUTPUT_DIR / "phase2b_profile_specific_eval_results.json"
    phase2a_path = PHASE2A_OUTPUT_DIR / "phase2_posterior_transfer_results.json"
    if not eval_path.exists() or not phase2a_path.exists():
        return None
    phase2b_rows = [row for row in load_json(eval_path)["rows"] if row.get("status") == "evaluated"]
    phase2a_rows = [row for row in load_json(phase2a_path)["rows"] if row.get("status") == "evaluated"]
    profiles = [spec.name for spec in profile_specs()]
    x = np.arange(len(profiles))
    width = 0.24
    fig, axes = plt.subplots(1, 2, figsize=(7.05, 2.8), constrained_layout=True)
    for i, target in enumerate(TARGETS):
        a = {(row["profile"], row["target"]): row for row in phase2a_rows}
        b = {(row["profile"], row["target"]): row for row in phase2b_rows}
        axes[0].bar(
            x + (i - 1) * width,
            [b.get((profile, target), {}).get("C90", np.nan) for profile in profiles],
            width=width,
            color=TARGET_COLORS[target],
            label=TARGET_LABELS[target],
        )
        axes[1].plot(
            x,
            [
                b.get((profile, target), {}).get("z_std", np.nan)
                / max(float(a.get((profile, target), {}).get("z_std", np.nan)), 1.0e-30)
                for profile in profiles
            ],
            marker="o",
            linewidth=1.0,
            color=TARGET_COLORS[target],
            label=TARGET_LABELS[target],
        )
    axes[0].axhline(0.90, color="#999999", linestyle="--", linewidth=0.8)
    axes[0].set_ylabel(r"$C_{90}$")
    axes[0].set_title("profile-specific coverage")
    axes[1].axhline(1.0, color="#999999", linestyle="--", linewidth=0.8)
    axes[1].set_ylabel("z-width ratio to transfer")
    axes[1].set_title("calibration-width change")
    for label, ax in zip(("a", "b"), axes, strict=True):
        ax.text(-0.10, 1.06, label, transform=ax.transAxes, fontweight="bold", fontsize=8.4)
        ax.set_xticks(x, [item.replace("_like", "").replace("_", "\n") for item in profiles])
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", alpha=0.6)
    axes[0].legend(loc="upper center", bbox_to_anchor=(1.08, 1.28), ncol=3)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    out_pdf = OUTPUT_DIR / "figure_phase2b_profile_specific_posterior.pdf"
    out_png = OUTPUT_DIR / "figure_phase2b_profile_specific_posterior.png"
    fig.savefig(out_pdf, bbox_inches="tight", facecolor="white")
    fig.savefig(out_png, bbox_inches="tight", facecolor="white", dpi=600)
    plt.close(fig)
    report_pdf = REPORT_IMAGE_DIR / out_pdf.name
    report_png = REPORT_IMAGE_DIR / out_png.name
    shutil.copyfile(out_pdf, report_pdf)
    shutil.copyfile(out_png, report_png)
    manifest = {
        "output_pdf": str(out_pdf),
        "output_png": str(out_png),
        "report_pdf": str(report_pdf),
        "report_png": str(report_png),
    }
    write_json(OUTPUT_DIR / "phase2b_figure_manifest.json", manifest)
    return manifest


def write_figures() -> dict[str, Any]:
    apply_style()
    figure = plot_profile_specific_eval()
    result = {"profile_specific_posterior": figure}
    write_json(OUTPUT_DIR / "phase2b_figure_manifest.json", result)
    return result


def phase2b_readiness_audit() -> dict[str, Any]:
    profile_manifest = write_profile_training_configs()
    audit = {
        "status": "ready",
        "route": "profile-specific posterior retraining first; variable-node architecture deferred",
        "reasoning": [
            "The existing SBI embedding and standardization are fixed-shape around the encoder checkpoint.",
            "Phase 2A showed transfer failure for several profiles, so the first scientific test is whether profile-matched posterior training repairs calibration.",
            "This keeps the target set fixed to beta, phi_eff, m_eff and avoids reopening raw 4D inference.",
        ],
        "inputs": {
            "sbi_config": str(SBI_CONFIG_PATH),
            "hgnn_checkpoint": str(HGNN_CHECKPOINT_PATH),
            "phase2a_output": str(PHASE2A_OUTPUT_DIR),
        },
        "profile_manifest": profile_manifest,
    }
    write_json(OUTPUT_DIR / "phase2b_readiness_audit.json", audit)
    return audit


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 2B profile-specific posterior retraining pilot.")
    parser.add_argument(
        "--stage",
        choices=("audit", "train-datasets", "adapt", "train", "eval", "table", "figures", "all"),
        default="audit",
    )
    parser.add_argument("--train-samples", type=int, default=1024)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--posterior-samples", type=int, default=128)
    parser.add_argument("--selection-seeds", type=int, default=1)
    parser.add_argument("--max-test-evaluations", type=int, default=128)
    parser.add_argument("--max-external-evaluations", type=int, default=128)
    parser.add_argument("--device", default="cuda" if device_cuda_available() else "cpu")
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.stage in ("audit", "all"):
        phase2b_readiness_audit()
    if args.stage in ("train-datasets", "all"):
        generate_training_datasets(int(args.train_samples))
    if args.stage in ("adapt", "all"):
        adapt_and_enrich_datasets()
    if args.stage in ("train", "all"):
        train_profile_specific_posteriors(
            device=str(args.device),
            epochs=int(args.epochs),
            posterior_samples=int(args.posterior_samples),
            selection_seeds=int(args.selection_seeds),
            max_test_evaluations=int(args.max_test_evaluations),
        )
    if args.stage in ("eval", "all"):
        evaluate_profile_specific_posteriors(
            posterior_samples=int(args.posterior_samples),
            max_evaluations=int(args.max_external_evaluations),
        )
    if args.stage in ("table", "all"):
        validation_table()
    if args.stage in ("figures", "all"):
        write_figures()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
