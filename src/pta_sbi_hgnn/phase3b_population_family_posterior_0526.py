from __future__ import annotations

import argparse
import csv
import dataclasses
import hashlib
import json
import math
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
from .dataset import _as_config
from .hgnn_data_adapter import adapt_residual_v1_formal_dataset
from .phase3_population_family_breadth_0526 import (
    FamilyVariant,
    TARGET_COLORS,
    TARGET_LABELS,
    TARGETS,
    apply_style,
    family_variants,
)
from .residual_dataset import (
    ResidualSampleSpec,
    _build_residual_v1_pilot_sample_specs,
    _generate_residual_dataset,
)


ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = ROOT / "outputs" / "phase3b_population_family_posterior_0526"
CONFIG_DIR = OUTPUT_DIR / "variant_configs"
RAW_DATASET_DIR = OUTPUT_DIR / "raw_datasets"
ADAPTED_DIR = OUTPUT_DIR / "adapted"
TARGET_CONTEXT_DIR = OUTPUT_DIR / "target_contexts"
POSTERIOR_DIR = OUTPUT_DIR / "posteriors"
REPORT_IMAGE_DIR = ROOT / "reports" / "image"
BASE_CONFIG_PATH = ROOT / "configs" / "prototype_realism_minimal.yaml"
SBI_CONFIG_PATH = ROOT / "configs" / "sbi_reduced_astrophysical_mainline.yaml"
HGNN_CHECKPOINT_PATH = ROOT / "outputs" / "hgnn_train_residual_realism_wsl_16384_formal" / "hgnn_encoder_checkpoint.pt"
PHASE3A_SELECTION_PATH = ROOT / "outputs" / "phase3_population_family_breadth_0526" / "phase3b_selection_manifest.json"
GLOBAL_CONTEXT_PATH = ROOT / "outputs" / "direction_and_basis_audit_0522" / "target_context.json"

SELECTED_VARIANT_NAMES = ("mass_tail_soft", "chirp_mass_fraction_high", "residence_hard")
MASS_PIVOT_MSUN = 1.0e10
PHI_EFF_PHI_WEIGHT = 1.0 / math.sqrt(2.0)
PHI_EFF_BETA_WEIGHT = -1.0 / math.sqrt(2.0)
M_EFF_PHI_WEIGHT = 0.181
M_EFF_LOGM_WEIGHT = 0.983
NOMINAL_COVERAGE_LEVELS = (0.50, 0.68, 0.80, 0.90, 0.95)


def to_jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if dataclasses.is_dataclass(value):
        return to_jsonable(dataclasses.asdict(value))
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


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def file_manifest(path: Path) -> dict[str, Any]:
    record: dict[str, Any] = {"path": str(path), "exists": path.exists()}
    if not path.exists() or not path.is_file():
        return record
    stat = path.stat()
    record.update({"size_bytes": int(stat.st_size), "mtime_ns": int(stat.st_mtime_ns)})
    h = hashlib.sha256()
    if stat.st_size <= 128 * 1024 * 1024:
        h.update(path.read_bytes())
        record["hash_mode"] = "full_sha256"
    else:
        with path.open("rb") as handle:
            head = handle.read(8 * 1024 * 1024)
            handle.seek(max(stat.st_size - 8 * 1024 * 1024, 0))
            tail = handle.read(8 * 1024 * 1024)
        h.update(head)
        h.update(tail)
        record["hash_mode"] = "head_tail_8MiB_sha256"
    record["sha256"] = h.hexdigest()
    return record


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


def selected_variants() -> list[FamilyVariant]:
    by_name = {variant.name: variant for variant in family_variants()}
    return [by_name[name] for name in SELECTED_VARIANT_NAMES]


def core_lookup(arrays: dict[str, np.ndarray]) -> dict[str, int]:
    names = [str(item) for item in arrays["core_parameter_names"].tolist()]
    return {name: index for index, name in enumerate(names)}


def load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as handle:
        return {key: handle[key] for key in handle.files}


def clipped(value: float, lower: float | None = None, upper: float | None = None) -> tuple[float, bool]:
    result = float(value)
    changed = False
    if lower is not None and result < lower:
        result = float(lower)
        changed = True
    if upper is not None and result > upper:
        result = float(upper)
        changed = True
    return result, changed


def variant_population_overrides(
    base_config: Any,
    variant: FamilyVariant,
    overrides: dict[str, float],
) -> tuple[dict[str, float], dict[str, Any]]:
    population = base_config.population
    mass_min = float(base_config.mass.min_msun)
    before = {key: float(value) for key, value in overrides.items()}
    updated = dict(before)
    clipped_fields: list[str] = []

    if variant.beta_offset != 0.0:
        value, did_clip = clipped(float(updated.get("beta", population.beta)) + variant.beta_offset, lower=1.0e-6)
        updated["beta"] = value
        if did_clip:
            clipped_fields.append("beta")
    if variant.mbhmax_scale != 1.0:
        value, did_clip = clipped(float(updated.get("M_BH_max", population.M_BH_max)) * variant.mbhmax_scale, lower=mass_min)
        updated["M_BH_max"] = value
        if did_clip:
            clipped_fields.append("M_BH_max")
    if variant.gamma_scale != 1.0:
        value, did_clip = clipped(float(updated.get("gamma", population.gamma)) * variant.gamma_scale, lower=1.0e-6)
        updated["gamma"] = value
        if did_clip:
            clipped_fields.append("gamma")
    if variant.b_bh_scale != 1.0:
        value, did_clip = clipped(float(updated.get("b_BH", population.b_BH)) * variant.b_bh_scale, lower=0.0)
        updated["b_BH"] = value
        if did_clip:
            clipped_fields.append("b_BH")

    if variant.turnover_scale != 1.0:
        value, did_clip = clipped(float(population.merger_rate_turnover_z) * variant.turnover_scale, lower=1.0e-6)
        updated["merger_rate_turnover_z"] = value
        if did_clip:
            clipped_fields.append("merger_rate_turnover_z")
    if variant.epsilon0_scale != 1.0:
        value, did_clip = clipped(float(population.epsilon0) * variant.epsilon0_scale, lower=0.0)
        updated["epsilon0"] = value
        if did_clip:
            clipped_fields.append("epsilon0")
    if variant.chirp_mass_fraction_scale != 1.0:
        value, did_clip = clipped(float(population.chirp_mass_fraction) * variant.chirp_mass_fraction_scale, lower=1.0e-6, upper=1.0)
        updated["chirp_mass_fraction"] = value
        if did_clip:
            clipped_fields.append("chirp_mass_fraction")

    transform = {
        "variant": variant.name,
        "before_population_overrides": before,
        "after_population_overrides": updated,
        "clipped_fields": clipped_fields,
    }
    return updated, transform


def variant_sample_specs(
    base_config: Any,
    variant: FamilyVariant,
    *,
    n_samples: int,
) -> tuple[list[ResidualSampleSpec], dict[str, Any], dict[str, dict[str, Any]], dict[str, Any]]:
    specs, sampling_design, sample_metadata_by_id = _build_residual_v1_pilot_sample_specs(base_config, n_samples=n_samples)
    transformed_specs: list[ResidualSampleSpec] = []
    clipping_counts: dict[str, int] = {}
    transform_records: dict[str, Any] = {}
    for spec in specs:
        updated_overrides, transform = variant_population_overrides(base_config, variant, spec.population_overrides)
        for field in transform["clipped_fields"]:
            clipping_counts[field] = clipping_counts.get(field, 0) + 1
        transformed_specs.append(
            replace(
                spec,
                population_overrides=updated_overrides,
                note=f"{spec.note} Phase 3B population-family variant: {variant.name}.",
            )
        )
        record = dict(sample_metadata_by_id.get(spec.sample_id, {}))
        record["family_variant_transform"] = transform
        sample_metadata_by_id[spec.sample_id] = record
        transform_records[spec.sample_id] = transform
    transform_summary = {
        "variant": dataclasses.asdict(variant),
        "policy": "apply population-family transform after residual pilot sample overrides",
        "n_samples": int(n_samples),
        "clipping_counts": clipping_counts,
        "sample_transform_records": transform_records,
    }
    sampling_design = dict(sampling_design)
    sampling_design["phase3b_family_variant"] = {
        "name": variant.name,
        "label": variant.label,
        "post_sample_transform": True,
        "clipping_counts": clipping_counts,
    }
    return transformed_specs, sampling_design, sample_metadata_by_id, transform_summary


def write_variant_config_snapshots() -> dict[str, Any]:
    base_config = load_config(BASE_CONFIG_PATH)
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    records: dict[str, Any] = {}
    for variant in selected_variants():
        path = CONFIG_DIR / f"{variant.name}_base_snapshot.yaml"
        payload = {
            "base_config": str(BASE_CONFIG_PATH),
            "variant": dataclasses.asdict(variant),
            "note": "Residual pilot sampling still controls the sampled raw parameters; Phase 3B applies the family transform after sample-level overrides.",
            "config_snapshot": dataclasses.asdict(base_config),
        }
        path.write_text(yaml.safe_dump(to_jsonable(payload), sort_keys=False), encoding="utf-8")
        records[variant.name] = {"variant_config_snapshot": str(path), "variant": dataclasses.asdict(variant)}
    write_json(OUTPUT_DIR / "phase3b_variant_config_manifest.json", {"status": "complete", "records": records})
    return records


def asset_manifest() -> dict[str, Any]:
    payload = {
        "status": "ready",
        "scientific_question": "whether population-family response ordering remains calibrated at posterior level for fixed beta + phi_eff + m_eff coordinates",
        "target_set": list(TARGETS),
        "inputs": {
            "base_config": file_manifest(BASE_CONFIG_PATH),
            "sbi_config": file_manifest(SBI_CONFIG_PATH),
            "hgnn_checkpoint": file_manifest(HGNN_CHECKPOINT_PATH),
            "phase3a_selection_manifest": file_manifest(PHASE3A_SELECTION_PATH),
            "global_reference_target_context": file_manifest(GLOBAL_CONTEXT_PATH),
        },
        "selected_variants": [dataclasses.asdict(variant) for variant in selected_variants()],
        "routes": {
            "forward_generation": "WSL with healpy",
            "posterior_training": "Windows CUDA preferred; CPU fallback only for smoke/sanity",
        },
    }
    write_json(OUTPUT_DIR / "phase3b_asset_manifest.json", payload)
    write_variant_config_snapshots()
    return payload


def generate_variant_dataset(variant: FamilyVariant, split: str, *, n_samples: int, seed_offset: int) -> dict[str, Any]:
    base_config = load_config(BASE_CONFIG_PATH)
    base_config = replace(base_config, seed=int(base_config.seed) + int(seed_offset))
    output_dir = RAW_DATASET_DIR / variant.name / split
    dataset_path = output_dir / "residual_v1_pilot_dataset.npz"
    existing_n = npz_n_samples(dataset_path)
    if existing_n == int(n_samples):
        return {"status": "skipped_existing", "variant": variant.name, "split": split, "dataset_path": str(dataset_path), "n_samples": existing_n}

    specs, sampling_design, sample_metadata, transform_summary = variant_sample_specs(base_config, variant, n_samples=int(n_samples))
    t0 = time.time()
    result = _generate_residual_dataset(
        base_config,
        output_dir,
        dataset_version="residual_v1_pilot_phase3b_population_family",
        dataset_filename="residual_v1_pilot_dataset.npz",
        sample_specs=specs,
        validate=False,
        validate_fn=None,
        sample_metadata_by_id=sample_metadata,
        extra_index_payload={
            "sampling_design": sampling_design,
            "phase3b_family_transform_summary": transform_summary,
        },
        persist_run_outputs=False,
    )
    record = {
        "status": "generated",
        "variant": variant.name,
        "split": split,
        "elapsed_seconds": time.time() - t0,
        "n_samples": int(n_samples),
        "seed_offset": int(seed_offset),
        "transform_summary": transform_summary,
        **to_jsonable(result),
    }
    return record


def generate_datasets(*, train_samples: int, external_samples: int) -> dict[str, Any]:
    records: dict[str, Any] = {}
    for index, variant in enumerate(selected_variants()):
        variant_records = {
            "train": generate_variant_dataset(variant, "train", n_samples=int(train_samples), seed_offset=310_000 + 10_000 * index),
            "external": generate_variant_dataset(variant, "external", n_samples=int(external_samples), seed_offset=410_000 + 10_000 * index),
        }
        records[variant.name] = variant_records
        write_json(OUTPUT_DIR / "phase3b_dataset_progress.json", records)
    payload = {
        "status": "complete",
        "train_samples_requested": int(train_samples),
        "external_samples_requested": int(external_samples),
        "records": records,
    }
    write_json(OUTPUT_DIR / "phase3b_dataset_manifest.json", payload)
    return payload


def compute_target_context(arrays: dict[str, np.ndarray], *, source: Path, variant: str) -> dict[str, Any]:
    lookup = core_lookup(arrays)
    params = np.asarray(arrays["core_parameters"], dtype=float)
    beta = params[:, lookup["beta"]]
    phi = params[:, lookup["phi_star"]]
    ell_m = np.log10(np.clip(params[:, lookup["M_BH_max"]] / MASS_PIVOT_MSUN, 1.0e-30, None))
    context: dict[str, Any] = {
        "source": str(source),
        "variant": variant,
        "n_context": int(params.shape[0]),
        "mass_pivot_msun": MASS_PIVOT_MSUN,
        "beta_mean": float(np.mean(beta)),
        "beta_std": max(float(np.std(beta)), 1.0e-12),
        "phi_star_mean": float(np.mean(phi)),
        "phi_star_std": max(float(np.std(phi)), 1.0e-12),
        "ell_M_mean": float(np.mean(ell_m)),
        "ell_M_std": max(float(np.std(ell_m)), 1.0e-12),
        "phi_eff_weights": {"phi_star": PHI_EFF_PHI_WEIGHT, "beta": PHI_EFF_BETA_WEIGHT},
        "m_eff_weights": {"phi_star": M_EFF_PHI_WEIGHT, "ell_M": M_EFF_LOGM_WEIGHT},
        "definition_policy": "fixed coefficients; per-variant standardization context fitted on the variant training set",
    }
    if GLOBAL_CONTEXT_PATH.exists():
        global_context = load_json(GLOBAL_CONTEXT_PATH)
        context["global_context_shift"] = {
            "beta_mean_delta": float(context["beta_mean"] - float(global_context["beta_mean"])),
            "phi_star_mean_delta": float(context["phi_star_mean"] - float(global_context["phi_star_mean"])),
            "ell_M_mean_delta": float(context["ell_M_mean"] - float(global_context["ell_M_mean"])),
            "beta_std_ratio": float(context["beta_std"] / max(float(global_context["beta_std"]), 1.0e-30)),
            "phi_star_std_ratio": float(context["phi_star_std"] / max(float(global_context["phi_star_std"]), 1.0e-30)),
            "ell_M_std_ratio": float(context["ell_M_std"] / max(float(global_context["ell_M_std"]), 1.0e-30)),
        }
    return context


def derived_targets(arrays: dict[str, np.ndarray], context: dict[str, Any]) -> dict[str, np.ndarray]:
    lookup = core_lookup(arrays)
    params = np.asarray(arrays["core_parameters"], dtype=float)
    beta = params[:, lookup["beta"]]
    phi = params[:, lookup["phi_star"]]
    ell_m = np.log10(np.clip(params[:, lookup["M_BH_max"]] / MASS_PIVOT_MSUN, 1.0e-30, None))
    z_beta = (beta - float(context["beta_mean"])) / float(context["beta_std"])
    z_phi = (phi - float(context["phi_star_mean"])) / float(context["phi_star_std"])
    z_ell = (ell_m - float(context["ell_M_mean"])) / float(context["ell_M_std"])
    return {
        "ell_M": ell_m,
        "phi_eff": PHI_EFF_PHI_WEIGHT * z_phi + PHI_EFF_BETA_WEIGHT * z_beta,
        "m_eff": M_EFF_PHI_WEIGHT * z_phi + M_EFF_LOGM_WEIGHT * z_ell,
    }


def write_enriched_dataset(source: Path, destination: Path, context: dict[str, Any]) -> None:
    arrays = load_npz(source)
    names = [str(item) for item in arrays["core_parameter_names"].tolist()]
    params = np.asarray(arrays["core_parameters"], dtype=float)
    additions = derived_targets(arrays, context)
    for name, values in additions.items():
        if name in names:
            params[:, names.index(name)] = values
        else:
            names.append(name)
            params = np.column_stack([params, values])
    arrays["core_parameter_names"] = np.asarray(names, dtype=str)
    arrays["core_parameters"] = params
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destination, **arrays)
    index_source = source.with_name("adapted_benchmark_dataset_index.json")
    if index_source.exists():
        shutil.copyfile(index_source, destination.with_name("adapted_benchmark_dataset_index.json"))


def adapt_and_enrich_datasets() -> dict[str, Any]:
    records: dict[str, Any] = {}
    context_records: dict[str, Any] = {}
    for variant in selected_variants():
        train_raw = RAW_DATASET_DIR / variant.name / "train" / "residual_v1_pilot_dataset.npz"
        external_raw = RAW_DATASET_DIR / variant.name / "external" / "residual_v1_pilot_dataset.npz"
        variant_record: dict[str, Any] = {}
        train_adapted_source: Path | None = None
        context: dict[str, Any] | None = None
        for split, raw in (("train", train_raw), ("external", external_raw)):
            if not raw.exists():
                variant_record[split] = {"status": "missing_raw_dataset", "raw_dataset": str(raw)}
                continue
            source_dir = ADAPTED_DIR / variant.name / split / "adapted_source"
            adapted_source = Path(adapt_residual_v1_formal_dataset(raw, source_dir)["dataset_path"])
            if split == "train":
                train_adapted_source = adapted_source
                context = compute_target_context(load_npz(adapted_source), source=adapted_source, variant=variant.name)
                context_path = TARGET_CONTEXT_DIR / f"{variant.name}_target_context.json"
                write_json(context_path, context)
                context_records[variant.name] = context
            else:
                if context is None and train_adapted_source is not None:
                    context_path = TARGET_CONTEXT_DIR / f"{variant.name}_target_context.json"
                    context = load_json(context_path)
            if context is None:
                context_path = TARGET_CONTEXT_DIR / f"{variant.name}_target_context.json"
                if context_path.exists():
                    context = load_json(context_path)
                else:
                    variant_record[split] = {"status": "missing_target_context", "raw_dataset": str(raw)}
                    continue
            enriched_path = ADAPTED_DIR / variant.name / split / "adapted_benchmark_dataset.npz"
            write_enriched_dataset(adapted_source, enriched_path, context)
            with np.load(enriched_path, allow_pickle=False) as handle:
                target_names = [str(item) for item in handle["core_parameter_names"].tolist()]
            variant_record[split] = {
                "status": "ready",
                "raw_dataset": str(raw),
                "adapted_source": str(adapted_source),
                "enriched_dataset": str(enriched_path),
                "n_samples": npz_n_samples(enriched_path),
                "contains_targets": {target: target in target_names for target in TARGETS},
            }
        records[variant.name] = variant_record
        write_json(OUTPUT_DIR / "phase3b_adapted_dataset_progress.json", records)
    payload = {"status": "complete", "records": records}
    write_json(OUTPUT_DIR / "phase3b_adapted_dataset_manifest.json", payload)
    write_json(OUTPUT_DIR / "phase3b_target_context_manifest.json", {"status": "complete", "records": context_records})
    return payload


def device_cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def train_posteriors(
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
    for index, variant in enumerate(selected_variants()):
        dataset_path = ADAPTED_DIR / variant.name / "train" / "adapted_benchmark_dataset.npz"
        out_dir = POSTERIOR_DIR / variant.name
        artifact_path = out_dir / f"{variant.name}_effective3d_population_family_posterior_artifact.pt"
        result_path = out_dir / f"{variant.name}_effective3d_population_family_posterior_results.json"
        if artifact_path.exists() and result_path.exists():
            records[variant.name] = {"status": "skipped_existing", "artifact_path": str(artifact_path), "result_path": str(result_path)}
            continue
        if not dataset_path.exists():
            records[variant.name] = {"status": "missing_train_dataset", "dataset_path": str(dataset_path)}
            continue
        config = replace(
            base,
            dataset_path=str(dataset_path),
            encoder_checkpoint=str(HGNN_CHECKPOINT_PATH),
            output_dir=str(out_dir),
            target_names=TARGETS,
            output_filename=result_path.name,
            summary_filename=f"{variant.name}_effective3d_population_family_posterior_summary.md",
            posterior_artifact_filename=artifact_path.name,
            seed=20260526 + 101 * index,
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
        records[variant.name] = {
            "status": "trained",
            "elapsed_seconds": time.time() - t0,
            "artifact_path": str(artifact_path),
            "result_path": str(result_path),
            "target_names": list(TARGETS),
            "paths": {key: str(value) for key, value in paths.items()},
        }
        write_json(OUTPUT_DIR / "phase3b_training_progress.json", records)
    payload = {"status": "complete", "records": records}
    write_json(OUTPUT_DIR / "phase3b_training_manifest.json", payload)
    return payload


def condition_number_from_stds(std: np.ndarray) -> float:
    median_std = np.nanmedian(np.asarray(std, dtype=float), axis=0)
    return float(np.nanmax(median_std) / max(float(np.nanmin(median_std)), 1.0e-30))


def evaluate_posteriors(*, device: str, posterior_samples: int, max_evaluations: int | None) -> dict[str, Any]:
    from .sbi_4d import evaluate_saved_sbi_4d_posterior

    rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    examples: dict[str, Any] = {}
    for variant in selected_variants():
        artifact_path = POSTERIOR_DIR / variant.name / f"{variant.name}_effective3d_population_family_posterior_artifact.pt"
        external_path = ADAPTED_DIR / variant.name / "external" / "adapted_benchmark_dataset.npz"
        if not artifact_path.exists() or not external_path.exists():
            rows.append({"variant": variant.name, "status": "missing_artifact_or_external"})
            continue
        result = evaluate_saved_sbi_4d_posterior(
            artifact_path,
            dataset_path=str(external_path),
            device=device,
            num_posterior_samples=int(posterior_samples),
            max_evaluations=max_evaluations,
            seed=20260526,
        )
        target_names = [str(item) for item in result["target_names"]]
        posterior = result["posterior_examples"]
        truth = np.asarray(posterior["truth"], dtype=float)
        mean = np.asarray(posterior["posterior_mean"], dtype=float)
        std = np.asarray(posterior["posterior_std"], dtype=float)
        cdf = np.asarray(posterior["posterior_cdf_at_truth"], dtype=float)
        z = (truth - mean) / np.maximum(std, 1.0e-30)
        any_gt2 = float(np.mean(np.any(np.abs(z) > 2.0, axis=1)))
        max_abs_posterior_corr = np.nan
        pairwise = result["results"].get("pairwise_joint_diagnostics", {})
        if pairwise:
            max_abs_posterior_corr = float(max(abs(float(item.get("posterior_corr_mean", 0.0))) for item in pairwise.values()))
        cond = condition_number_from_stds(std)
        for target_index, target in enumerate(target_names):
            target_rows: dict[str, Any] = {
                "variant": variant.name,
                "status": "evaluated",
                "target": target,
                "n_evaluated": int(result["n_evaluated"]),
                "posterior_samples": int(posterior_samples),
                "posterior_mean_mae": float(np.mean(np.abs(mean[:, target_index] - truth[:, target_index]))),
                "posterior_std_mean": float(np.mean(std[:, target_index])),
                "z_mean": float(np.mean(z[:, target_index])),
                "z_std": float(np.std(z[:, target_index])),
                "cdf_mean": float(np.mean(cdf[:, target_index])),
                "cdf_std": float(np.std(cdf[:, target_index])),
                "any_target_abs_z_gt2": any_gt2,
                "max_abs_posterior_corr": max_abs_posterior_corr,
                "std_condition_proxy": cond,
            }
            for level in NOMINAL_COVERAGE_LEVELS:
                alpha = 0.5 * (1.0 - level)
                hit = (cdf[:, target_index] >= alpha) & (cdf[:, target_index] <= 1.0 - alpha)
                cov = float(np.mean(hit))
                target_rows[f"C{int(round(level * 100)):02d}"] = cov
                target_rows[f"C{int(round(level * 100)):02d}_binomial_sigma"] = float(math.sqrt(max(cov * (1.0 - cov), 0.0) / max(int(result["n_evaluated"]), 1)))
            rows.append(target_rows)
        summary_rows.append(
            {
                "variant": variant.name,
                "status": "evaluated",
                "n_evaluated": int(result["n_evaluated"]),
                "any_target_abs_z_gt2": any_gt2,
                "max_abs_posterior_corr": max_abs_posterior_corr,
                "std_condition_proxy": cond,
                "min_C90": float(min(row["C90"] for row in rows if row.get("variant") == variant.name and row.get("status") == "evaluated")),
                "max_z_std": float(max(row["z_std"] for row in rows if row.get("variant") == variant.name and row.get("status") == "evaluated")),
            }
        )
        examples[variant.name] = {
            "target_names": target_names,
            "n_evaluated": int(result["n_evaluated"]),
            "truth": truth,
            "posterior_mean": mean,
            "posterior_std": std,
            "posterior_cdf_at_truth": cdf,
        }

    validation = classify_validation(rows, summary_rows)
    payload = {
        "status": validation["status"],
        "target_set": list(TARGETS),
        "posterior_samples": int(posterior_samples),
        "max_evaluations": None if max_evaluations is None else int(max_evaluations),
        "rows": rows,
        "summary_rows": summary_rows,
        "validation": validation,
        "examples_by_variant": examples,
    }
    write_json(OUTPUT_DIR / "phase3b_eval_results.json", payload)
    write_csv(OUTPUT_DIR / "phase3b_eval_results.csv", rows)
    write_csv(OUTPUT_DIR / "phase3b_eval_summary.csv", summary_rows)
    write_json(OUTPUT_DIR / "phase3b_validation_table.json", validation)
    write_csv(OUTPUT_DIR / "phase3b_validation_table.csv", validation["rows"])
    return payload


def classify_validation(rows: list[dict[str, Any]], summary_rows: list[dict[str, Any]]) -> dict[str, Any]:
    evaluated = sorted({str(row["variant"]) for row in rows if row.get("status") == "evaluated"})
    row_lookup = {(str(row["variant"]), str(row["target"])): row for row in rows if row.get("status") == "evaluated"}
    compatible: list[str] = []
    beta_meff_compatible: list[str] = []
    messages: list[str] = []
    for variant in evaluated:
        target_rows = [row_lookup[(variant, target)] for target in TARGETS if (variant, target) in row_lookup]
        if len(target_rows) != len(TARGETS):
            messages.append(f"{variant}: incomplete target rows")
            continue
        any_gt2 = max(float(row.get("any_target_abs_z_gt2", 1.0)) for row in target_rows)
        min_c90 = min(float(row.get("C90", 0.0)) for row in target_rows)
        max_zstd = max(float(row.get("z_std", 999.0)) for row in target_rows)
        beta_meff_min_c90 = min(float(row_lookup[(variant, target)].get("C90", 0.0)) for target in ("beta", "m_eff"))
        beta_meff_max_zstd = max(float(row_lookup[(variant, target)].get("z_std", 999.0)) for target in ("beta", "m_eff"))
        if any_gt2 <= 0.15 and min_c90 >= 0.80 and max_zstd <= 1.60:
            compatible.append(variant)
        if any_gt2 <= 0.18 and beta_meff_min_c90 >= 0.80 and beta_meff_max_zstd <= 1.60:
            beta_meff_compatible.append(variant)
        messages.append(
            f"{variant}: min_C90={min_c90:.3f}, beta_m_eff_min_C90={beta_meff_min_c90:.3f}, "
            f"max_z_std={max_zstd:.3f}, any>|z|2={any_gt2:.3f}"
        )
    if len(compatible) == 3:
        status = "strong_pass"
        manuscript_reading = "population-family posterior breadth supports the fixed effective-coordinate ordering"
    elif len(beta_meff_compatible) >= 2:
        status = "qualified_pass"
        manuscript_reading = "beta and m_eff remain posterior-readable across selected family variants; phi_eff should remain secondary"
    elif len(evaluated) >= 1:
        status = "fail_or_downgrade"
        manuscript_reading = "do not use Phase 3B as posterior-level family-breadth support"
    else:
        status = "missing"
        manuscript_reading = "posterior-level family-breadth check has not been executed"
    validation_rows = [
        {
            "component": "phase3b_population_family_posterior",
            "status": status,
            "key_result": f"{len(compatible)}/3 all-target compatible; {len(beta_meff_compatible)}/3 beta+m_eff compatible",
            "manuscript_reading": manuscript_reading,
        }
    ]
    return {
        "status": status,
        "evaluated_variants": evaluated,
        "all_target_compatible_variants": compatible,
        "beta_meff_compatible_variants": beta_meff_compatible,
        "decision_messages": messages,
        "rows": validation_rows,
    }


def plot_phase3b_eval() -> dict[str, Any] | None:
    eval_path = OUTPUT_DIR / "phase3b_eval_results.json"
    if not eval_path.exists():
        return None
    payload = load_json(eval_path)
    rows = [row for row in payload.get("rows", []) if row.get("status") == "evaluated"]
    if not rows:
        return None
    apply_style()
    variants = [variant.name for variant in selected_variants()]
    x = np.arange(len(variants), dtype=float)
    width = 0.24
    row_lookup = {(row["variant"], row["target"]): row for row in rows}
    fig, axes = plt.subplots(1, 3, figsize=(7.05, 2.55), constrained_layout=True)
    for target_index, target in enumerate(TARGETS):
        c90 = [row_lookup.get((variant, target), {}).get("C90", np.nan) for variant in variants]
        zstd = [row_lookup.get((variant, target), {}).get("z_std", np.nan) for variant in variants]
        mae = [row_lookup.get((variant, target), {}).get("posterior_mean_mae", np.nan) for variant in variants]
        axes[0].bar(x + (target_index - 1) * width, c90, width=width, color=TARGET_COLORS[target], label=TARGET_LABELS[target])
        axes[1].bar(x + (target_index - 1) * width, zstd, width=width, color=TARGET_COLORS[target])
        axes[2].bar(x + (target_index - 1) * width, mae, width=width, color=TARGET_COLORS[target])
    axes[0].axhline(0.90, color="#777777", linestyle="--", linewidth=0.75)
    axes[0].axhspan(0.80, 1.0, color="#4D9221", alpha=0.08, linewidth=0)
    axes[0].set_ylabel(r"$C_{90}$")
    axes[0].set_title("external coverage")
    axes[1].axhline(1.0, color="#777777", linestyle="--", linewidth=0.75)
    axes[1].set_ylabel(r"$z$ score width")
    axes[1].set_title("calibration scale")
    axes[2].set_ylabel("posterior mean MAE")
    axes[2].set_title("point recovery")
    for label, ax in zip(("a", "b", "c"), axes, strict=True):
        ax.text(-0.10, 1.06, label, transform=ax.transAxes, fontweight="bold", fontsize=8.2)
        ax.set_xticks(x, [variant.replace("_", "\n") for variant in variants])
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", alpha=0.6)
    axes[0].legend(loc="upper center", bbox_to_anchor=(1.70, 1.30), ncol=3)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    pdf = OUTPUT_DIR / "figure_phase3b_population_family_posterior.pdf"
    png = OUTPUT_DIR / "figure_phase3b_population_family_posterior.png"
    fig.savefig(pdf, bbox_inches="tight", facecolor="white")
    fig.savefig(png, bbox_inches="tight", facecolor="white", dpi=600)
    plt.close(fig)
    report_pdf = REPORT_IMAGE_DIR / pdf.name
    report_png = REPORT_IMAGE_DIR / png.name
    shutil.copyfile(pdf, report_pdf)
    shutil.copyfile(png, report_png)
    manifest = {"pdf": str(pdf), "png": str(png), "report_pdf": str(report_pdf), "report_png": str(report_png)}
    write_json(OUTPUT_DIR / "phase3b_figure_manifest.json", manifest)
    return manifest


def write_summary_markdown() -> dict[str, Any]:
    eval_path = OUTPUT_DIR / "phase3b_eval_results.json"
    validation_path = OUTPUT_DIR / "phase3b_validation_table.json"
    lines = ["# Phase 3B population-family posterior summary", ""]
    if validation_path.exists():
        validation = load_json(validation_path)
        lines.append(f"- status: {validation.get('status', 'missing')}")
        for message in validation.get("decision_messages", []):
            lines.append(f"- {message}")
    if eval_path.exists():
        payload = load_json(eval_path)
        lines.append(f"- posterior samples per object: {payload.get('posterior_samples')}")
        lines.append(f"- max evaluations: {payload.get('max_evaluations')}")
    lines.append("- target set: beta, phi_eff, m_eff")
    lines.append("- coordinate policy: fixed phi_eff/m_eff directions; no direction re-search.")
    path = OUTPUT_DIR / "phase3b_population_family_posterior_summary.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"summary_path": str(path)}


def update_manuscript_and_wip() -> dict[str, Any]:
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 3B population-family matched posterior retraining.")
    parser.add_argument(
        "--stage",
        choices=("audit", "smoke-data", "full-data", "adapt", "train", "eval", "table", "figures", "summary", "manuscript", "all"),
        default="audit",
    )
    parser.add_argument("--train-samples", type=int, default=2048)
    parser.add_argument("--external-samples", type=int, default=256)
    parser.add_argument("--smoke-train-samples", type=int, default=64)
    parser.add_argument("--smoke-external-samples", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--posterior-samples", type=int, default=256)
    parser.add_argument("--selection-seeds", type=int, default=1)
    parser.add_argument("--max-test-evaluations", type=int, default=256)
    parser.add_argument("--max-external-evaluations", type=int, default=256)
    parser.add_argument("--device", default="cuda" if device_cuda_available() else "cpu")
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.stage in ("audit", "all"):
        asset_manifest()
    if args.stage == "smoke-data":
        variant = selected_variants()[0]
        records = {
            variant.name: {
                "train": generate_variant_dataset(variant, "smoke_train", n_samples=int(args.smoke_train_samples), seed_offset=510_000),
                "external": generate_variant_dataset(variant, "smoke_external", n_samples=int(args.smoke_external_samples), seed_offset=520_000),
            }
        }
        write_json(OUTPUT_DIR / "phase3b_smoke_dataset_manifest.json", {"status": "complete", "records": records})
    if args.stage in ("full-data", "all"):
        generate_datasets(train_samples=int(args.train_samples), external_samples=int(args.external_samples))
    if args.stage in ("adapt", "all"):
        adapt_and_enrich_datasets()
    if args.stage in ("train", "all"):
        train_posteriors(
            device=str(args.device),
            epochs=int(args.epochs),
            posterior_samples=int(args.posterior_samples),
            selection_seeds=int(args.selection_seeds),
            max_test_evaluations=int(args.max_test_evaluations),
        )
    if args.stage in ("eval", "all"):
        evaluate_posteriors(
            device=str(args.device),
            posterior_samples=int(args.posterior_samples),
            max_evaluations=int(args.max_external_evaluations),
        )
    if args.stage in ("figures", "all"):
        plot_phase3b_eval()
    if args.stage in ("summary", "all"):
        write_summary_markdown()
    if args.stage in ("manuscript", "all"):
        update_manuscript_and_wip()
    if args.stage == "table":
        if (OUTPUT_DIR / "phase3b_eval_results.json").exists():
            payload = load_json(OUTPUT_DIR / "phase3b_eval_results.json")
            validation = classify_validation(payload.get("rows", []), payload.get("summary_rows", []))
            write_json(OUTPUT_DIR / "phase3b_validation_table.json", validation)
            write_csv(OUTPUT_DIR / "phase3b_validation_table.csv", validation["rows"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
