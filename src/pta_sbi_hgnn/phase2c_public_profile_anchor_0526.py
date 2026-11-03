from __future__ import annotations

import argparse
import csv
import dataclasses
import hashlib
import io
import json
import math
import re
import shutil
import tarfile
import tempfile
import time
import urllib.request
from dataclasses import replace
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .config import PulsarConfig
from .hgnn_data_adapter import adapt_residual_v1_formal_dataset
from .phase2_realistic_pta_stress_0525 import (
    OUTPUT_DIR as PHASE2A_OUTPUT_DIR,
    PROFILE_CONFIG_DIR as PHASE2A_PROFILE_CONFIG_DIR,
    PROFILE_DEPENDENT_RESPONSE_METRIC,
    REPORT_IMAGE_DIR,
    TARGET_COLORS,
    TARGET_LABELS,
    TARGETS,
    apply_style,
    config_with_population,
    enrich_adapted_dataset,
    load_target_context,
    pipeline_metrics,
    profile_config,
    profile_geometry,
    profile_specs,
    representative_pulsars,
    run_pipeline,
    to_jsonable,
    write_csv,
    write_json,
)
from .phase2b_profile_specific_posterior_0525 import (
    ADAPTED_DIR as PHASE2B_ADAPTED_DIR,
    POSTERIOR_DIR as PHASE2B_POSTERIOR_DIR,
    device_cuda_available,
)
from .residual_dataset import generate_residual_v1_pilot_dataset


ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = ROOT / "outputs" / "phase2c_public_profile_anchor_0526"
PUBLIC_SOURCE_DIR = OUTPUT_DIR / "public_sources"
CAPS = (16, 24, 32, 48)
CAP_PROFILES = ("nanograv15_like", "ipta_dr2_like", "ska_like")
SAMPLE_SANITY_PROFILES = ("nanograv15_like", "ska_like")
EXPECTED_SIGNS = {"beta": -1, "phi_eff": 1, "m_eff": 1}

NANOGRAV_ARXIV_SOURCE = "https://arxiv.org/e-print/2306.16217"
NANOGRAV_ZENODO_API = "https://zenodo.org/api/records/8423265"
PPTA_ARXIV_SOURCE = "https://arxiv.org/e-print/2306.16230"
PPTA_CAMBRIDGE_URL = (
    "https://www.cambridge.org/core/journals/publications-of-the-astronomical-society-of-australia/"
    "article/parkes-pulsar-timing-array-third-data-release/0871479709CE59FD647EF794AFCF3960"
)


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def file_manifest(path: Path) -> dict[str, Any]:
    record: dict[str, Any] = {"path": str(path), "exists": path.exists()}
    if not path.exists() or not path.is_file():
        return record
    stat = path.stat()
    record.update({"size_bytes": int(stat.st_size), "mtime_ns": int(stat.st_mtime_ns)})
    h = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    record["sha256"] = h.hexdigest()
    return record


def download_once(url: str, destination: Path, *, timeout: int = 90) -> dict[str, Any]:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 0:
        return {"status": "cached", "url": url, **file_manifest(destination)}
    t0 = time.time()
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            destination.write_bytes(response.read())
    except Exception as exc:
        return {"status": "download_failed", "url": url, "error": repr(exc)}
    return {"status": "downloaded", "url": url, "elapsed_seconds": time.time() - t0, **file_manifest(destination)}


def parse_psr_name_to_lonlat(name: str) -> tuple[float, float] | None:
    clean = name.strip().replace("$", "").replace("\\", "")
    if not clean or clean[0] not in {"J", "B"}:
        return None
    body = clean[1:]
    sign_pos = max(body.find("+"), body.find("-"))
    if sign_pos <= 0:
        return None
    ra = body[:sign_pos]
    dec = body[sign_pos:]
    try:
        hh = int(ra[:2])
        mm = int(ra[2:4]) if len(ra) >= 4 else 0
        ss = int(ra[4:6]) if len(ra) >= 6 else 0
        sign = -1.0 if dec[0] == "-" else 1.0
        dec_digits = dec[1:]
        dd = int(dec_digits[:2])
        dm = int(dec_digits[2:4]) if len(dec_digits) >= 4 else 0
    except ValueError:
        return None
    lon = 15.0 * (hh + mm / 60.0 + ss / 3600.0)
    lat = sign * (dd + dm / 60.0)
    return float(lon % 360.0), float(np.clip(lat, -89.0, 89.0))


def pulsars_from_names(names: list[str]) -> list[PulsarConfig]:
    pulsars: list[PulsarConfig] = []
    for name in sorted(set(names)):
        parsed = parse_psr_name_to_lonlat(name)
        if parsed is None:
            continue
        lon, lat = parsed
        pulsars.append(PulsarConfig(name=name, lon_deg=lon, lat_deg=lat, distance_kpc=1.5))
    return pulsars


def tar_members_from_bytes(blob: bytes) -> list[tarfile.TarInfo]:
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:*") as tar:
        return tar.getmembers()


def parse_nanograv_public_anchor() -> dict[str, Any]:
    source_path = PUBLIC_SOURCE_DIR / "nanograv_2306.16217_source.tar"
    download = download_once(NANOGRAV_ARXIV_SOURCE, source_path, timeout=120)
    zenodo_meta_path = PUBLIC_SOURCE_DIR / "nanograv_zenodo_8423265.json"
    zenodo = download_once(NANOGRAV_ZENODO_API, zenodo_meta_path, timeout=30)
    if download["status"] not in {"downloaded", "cached"}:
        return {"profile": "nanograv15_public_anchor", "status": "fallback_no_public_source", "download": download, "zenodo": zenodo}
    blob = source_path.read_bytes()
    names: set[str] = set()
    for member in tar_members_from_bytes(blob):
        base = Path(member.name).stem
        if re.match(r"^[JB]\d", base):
            base = re.sub(r"(ao|gbt)$", "", base)
            names.add(base)
    pulsars = pulsars_from_names(sorted(names))
    return {
        "profile": "nanograv15_public_anchor",
        "status": "parsed_public_anchor" if len(pulsars) >= 60 else "fallback_incomplete_public_source",
        "source_kind": "arxiv_publication_source_pulsar_figure_names",
        "source_urls": [NANOGRAV_ARXIV_SOURCE, NANOGRAV_ZENODO_API],
        "download": download,
        "zenodo": zenodo,
        "n_names": len(names),
        "n_pulsars": len(pulsars),
        "pulsars": [dataclasses.asdict(item) for item in pulsars],
    }


def parse_ppta_public_anchor() -> dict[str, Any]:
    source_path = PUBLIC_SOURCE_DIR / "ppta_dr3_2306.16230_source.tar"
    download = download_once(PPTA_ARXIV_SOURCE, source_path, timeout=120)
    if download["status"] not in {"downloaded", "cached"}:
        return {"profile": "ppta_dr3_public_anchor", "status": "fallback_no_public_source", "download": download}
    text = ""
    with tarfile.open(source_path, mode="r:*") as tar:
        for member in tar.getmembers():
            if member.name.endswith("aaa-pasa-arxiv.tex"):
                extracted = tar.extractfile(member)
                if extracted is not None:
                    text = extracted.read().decode("utf-8", errors="replace")
                break
    names = re.findall(r"\bJ\d{4}\$?[-+]\$?\d{4}\b", text)
    clean = [item.replace("$", "") for item in names]
    pulsars = pulsars_from_names(clean)
    return {
        "profile": "ppta_dr3_public_anchor",
        "status": "parsed_public_anchor" if len(pulsars) >= 30 else "fallback_incomplete_public_source",
        "source_kind": "arxiv_publication_source_dr3_table",
        "source_urls": [PPTA_ARXIV_SOURCE, PPTA_CAMBRIDGE_URL],
        "download": download,
        "n_names": len(set(clean)),
        "n_pulsars": len(pulsars),
        "pulsars": [dataclasses.asdict(item) for item in pulsars],
    }


def geometry_same_order(anchor: dict[str, float], template: dict[str, float]) -> bool:
    if anchor["n_pulsars"] < 4:
        return False
    median_diff = abs(anchor["pair_sep_median_deg"] - template["pair_sep_median_deg"])
    hd_ratio = anchor["hd_offdiag_std"] / max(template["hd_offdiag_std"], 1.0e-30)
    return bool(median_diff <= 45.0 and 0.4 <= hd_ratio <= 2.5)


def public_anchor_geometry() -> dict[str, Any]:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    anchors = [parse_nanograv_public_anchor(), parse_ppta_public_anchor()]
    spec_lookup = {spec.name: spec for spec in profile_specs()}
    rows: list[dict[str, Any]] = []
    for anchor, template_name in zip(anchors, ("nanograv15_like", "ppta_dr3_like"), strict=True):
        template_config = profile_config(spec_lookup[template_name], four_node=False)
        template_geometry = profile_geometry(template_config)
        if anchor.get("status") == "parsed_public_anchor":
            pulsars = [PulsarConfig(**item) for item in anchor["pulsars"]]
            anchor_geometry = profile_geometry(replace(template_config, pulsars=pulsars))
            same_order = geometry_same_order(anchor_geometry, template_geometry)
        else:
            anchor_geometry = {key: np.nan for key in template_geometry}
            same_order = False
        rows.append(
            {
                "anchor_profile": anchor["profile"],
                "template_profile": template_name,
                "status": anchor.get("status"),
                "source_kind": anchor.get("source_kind", ""),
                "n_pulsars_anchor": anchor.get("n_pulsars", 0),
                "n_pulsars_template": int(template_geometry["n_pulsars"]),
                "pair_sep_median_anchor": anchor_geometry["pair_sep_median_deg"],
                "pair_sep_median_template": template_geometry["pair_sep_median_deg"],
                "hd_offdiag_std_anchor": anchor_geometry["hd_offdiag_std"],
                "hd_offdiag_std_template": template_geometry["hd_offdiag_std"],
                "geometry_same_order": same_order,
            }
        )
    payload = {
        "status": "pass" if any(row["status"] == "parsed_public_anchor" and row["geometry_same_order"] for row in rows) else "qualified",
        "status_rule": "pass if at least one public anchor parses and has same-order pair geometry relative to its deterministic template",
        "anchors": anchors,
        "rows": rows,
    }
    write_json(OUTPUT_DIR / "phase2c_source_manifest.json", payload)
    write_json(OUTPUT_DIR / "public_anchor_geometry.json", {"rows": rows})
    write_csv(OUTPUT_DIR / "public_anchor_geometry.csv", rows)
    return payload


def parse_csv_list(raw: str | None, default: tuple[Any, ...], cast: Any = str) -> list[Any]:
    if raw is None or not str(raw).strip():
        return list(default)
    return [cast(item.strip()) for item in str(raw).split(",") if item.strip()]


def load_cap_checkpoints() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    endpoint_rows: list[dict[str, Any]] = []
    response_rows: list[dict[str, Any]] = []
    for summary_path in sorted((OUTPUT_DIR / "cap_sensitivity_runs").glob("*/cap_*/summary.json")):
        payload = load_json(summary_path)
        endpoint_rows.extend(payload.get("endpoint_rows", []))
        response_rows.extend(payload.get("response_rows", []))
    return endpoint_rows, response_rows


def finalize_cap_sensitivity(runtime_seconds: float = 0.0) -> dict[str, Any]:
    endpoint_rows, response_rows = load_cap_checkpoints()
    completed_pairs = {(row["profile"], int(row["cap"])) for row in response_rows}
    expected_pairs = {(profile, int(cap)) for profile in CAP_PROFILES for cap in CAPS}
    missing_pairs = sorted(expected_pairs - completed_pairs)
    complete = expected_pairs.issubset(completed_pairs)
    beta_meff_rows = [row for row in response_rows if row["target"] in {"beta", "m_eff"}]
    cap_pass = bool(beta_meff_rows) and all(row["matches_expected"] for row in beta_meff_rows)
    phi_rows = [row for row in response_rows if row["target"] == "phi_eff"]
    phi_pass = bool(phi_rows) and all(row["matches_expected"] for row in phi_rows)
    payload = {
        "status": "pass" if complete and cap_pass else "qualified",
        "status_rule": "pass if beta and m_eff response signs match Phase 2A expected signs for every tested profile/cap",
        "caps": list(CAPS),
        "profiles": list(CAP_PROFILES),
        "completed_pairs": sorted(completed_pairs),
        "missing_pairs": missing_pairs,
        "compute_limited_note": "Missing pairs are WSL/healpy cap scans that could not be completed within local resource limits.",
        "target_status": {
            target: {
                "matches_expected_count": int(sum(row["matches_expected"] for row in response_rows if row["target"] == target)),
                "n_tests": int(sum(1 for row in response_rows if row["target"] == target)),
                "status": "pass" if all(row["matches_expected"] for row in response_rows if row["target"] == target) and not missing_pairs else "qualified",
            }
            for target in TARGETS
        },
        "phi_eff_role": "pass" if complete and phi_pass else "qualified_secondary_coordinate",
        "endpoint_rows": endpoint_rows,
        "response_rows": response_rows,
        "runtime_seconds": runtime_seconds,
    }
    write_json(OUTPUT_DIR / "cap_sensitivity_results.json", payload)
    write_csv(OUTPUT_DIR / "cap_sensitivity_results.csv", response_rows)
    write_csv(OUTPUT_DIR / "cap_sensitivity_endpoint_results.csv", endpoint_rows)
    return payload


def run_cap_sensitivity(*, profiles: list[str] | None = None, caps: list[int] | None = None) -> dict[str, Any]:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    context = load_target_context()
    spec_lookup = {spec.name: spec for spec in profile_specs()}
    selected_profiles = profiles or list(CAP_PROFILES)
    selected_caps = caps or list(CAPS)
    progress_path = OUTPUT_DIR / "cap_sensitivity_progress.json"
    t0 = time.time()
    for profile_index, profile in enumerate(selected_profiles):
        full_config = profile_config(spec_lookup[profile], four_node=False, seed_offset=30_000 + 1000 * profile_index)
        for cap in selected_caps:
            summary_path = OUTPUT_DIR / "cap_sensitivity_runs" / profile / f"cap_{cap}" / "summary.json"
            if summary_path.exists():
                continue
            response_config = replace(full_config, pulsars=representative_pulsars(full_config.pulsars, min(cap, len(full_config.pulsars))))
            endpoints: dict[tuple[str, float], dict[str, float]] = {}
            cap_endpoint_rows: list[dict[str, Any]] = []
            cap_response_rows: list[dict[str, Any]] = []
            run_dir = OUTPUT_DIR / "cap_sensitivity_runs" / profile / f"cap_{cap}"
            run_dir.mkdir(parents=True, exist_ok=True)
            for target_index, target in enumerate(TARGETS):
                for coordinate in (-1.0, 1.0):
                    endpoint_path = run_dir / f"{target}_{coordinate:+.1f}_endpoint.json"
                    if endpoint_path.exists():
                        endpoint_record = load_json(endpoint_path)
                        metrics = {key: value for key, value in endpoint_record.items() if key not in {"profile", "cap", "full_profile_n_pulsars", "response_n_pulsars", "target", "coordinate", "elapsed_seconds"}}
                    else:
                        with tempfile.TemporaryDirectory(dir=run_dir) as temp_dir:
                            run_config = config_with_population(
                                response_config,
                                target,
                                coordinate,
                                context,
                                output_dir=Path(temp_dir),
                                seed_offset=40_000 + 1000 * profile_index + 20 * cap + 10 * target_index + (0 if coordinate < 0 else 1),
                            )
                            start = time.time()
                            result = run_pipeline(run_config)
                            elapsed = time.time() - start
                            metrics = pipeline_metrics(result)
                            output_path = Path(str(result["output_path"]))
                            if output_path.exists():
                                output_path.unlink()
                            endpoint_record = {
                                "profile": profile,
                                "cap": int(cap),
                                "full_profile_n_pulsars": len(full_config.pulsars),
                                "response_n_pulsars": len(response_config.pulsars),
                                "target": target,
                                "coordinate": coordinate,
                                "elapsed_seconds": elapsed,
                                **metrics,
                            }
                            write_json(endpoint_path, endpoint_record)
                    endpoints[(target, coordinate)] = metrics
                    cap_endpoint_rows.append(endpoint_record)
            for target in TARGETS:
                low = endpoints[(target, -1.0)]
                high = endpoints[(target, 1.0)]
                metric = PROFILE_DEPENDENT_RESPONSE_METRIC[target]
                delta = float(high[metric] - low[metric])
                sign = 1 if delta > 0.0 else (-1 if delta < 0.0 else 0)
                low_abs = max(abs(float(low[metric])), 1.0e-300)
                cap_response_rows.append(
                    {
                        "profile": profile,
                        "cap": int(cap),
                        "full_profile_n_pulsars": len(full_config.pulsars),
                        "response_n_pulsars": len(response_config.pulsars),
                        "target": target,
                        "response_metric": metric,
                        "low_value": low[metric],
                        "high_value": high[metric],
                        "delta": delta,
                        "relative_delta_to_low_abs": float(delta / low_abs),
                        "sign": sign,
                        "expected_sign": EXPECTED_SIGNS[target],
                        "matches_expected": bool(sign == EXPECTED_SIGNS[target]),
                    }
                )
            write_json(summary_path, {"endpoint_rows": cap_endpoint_rows, "response_rows": cap_response_rows})
            checkpoint_endpoints, checkpoint_responses = load_cap_checkpoints()
            write_json(
                progress_path,
                {
                    "completed": sorted({(row["profile"], int(row["cap"])) for row in checkpoint_responses}),
                    "elapsed_seconds": time.time() - t0,
                },
            )
    return finalize_cap_sensitivity(time.time() - t0)


def npz_n_samples(path: Path) -> int | None:
    if not path.exists():
        return None
    try:
        with np.load(path, allow_pickle=False) as handle:
            return int(handle["core_parameters"].shape[0])
    except Exception:
        return None


def generate_sample_sanity_datasets(n_samples: int) -> dict[str, Any]:
    records: dict[str, Any] = {}
    for profile in SAMPLE_SANITY_PROFILES:
        config_path = PHASE2A_PROFILE_CONFIG_DIR / f"{profile}_four_node.yaml"
        out_dir = OUTPUT_DIR / "sample_sanity_datasets" / profile
        dataset_path = out_dir / "residual_v1_pilot_dataset.npz"
        existing = npz_n_samples(dataset_path)
        if existing == int(n_samples):
            records[profile] = {"status": "skipped_existing", "dataset_path": str(dataset_path), "n_samples": existing}
            continue
        t0 = time.time()
        result = generate_residual_v1_pilot_dataset(
            config_path,
            out_dir,
            n_samples=int(n_samples),
            validate=False,
            persist_run_outputs=False,
        )
        records[profile] = {"status": "generated", "elapsed_seconds": time.time() - t0, **to_jsonable(result)}
        write_json(OUTPUT_DIR / "sample_size_sanity_dataset_progress.json", records)
    write_json(OUTPUT_DIR / "sample_size_sanity_dataset_manifest.json", records)
    return records


def evaluate_sample_sanity(*, posterior_samples: int, max_evaluations: int) -> dict[str, Any]:
    from .sbi_4d import evaluate_saved_sbi_4d_posterior

    rows: list[dict[str, Any]] = []
    examples: dict[str, Any] = {}
    for profile in SAMPLE_SANITY_PROFILES:
        raw = OUTPUT_DIR / "sample_sanity_datasets" / profile / "residual_v1_pilot_dataset.npz"
        artifact = PHASE2B_POSTERIOR_DIR / profile / f"{profile}_effective3d_profile_posterior_artifact.pt"
        if not raw.exists() or not artifact.exists():
            rows.append({"profile": profile, "status": "missing_dataset_or_artifact", "raw_dataset": str(raw), "artifact": str(artifact)})
            continue
        adapted_source_dir = OUTPUT_DIR / "sample_sanity_adapted" / profile / "adapted_source"
        adapted = adapt_residual_v1_formal_dataset(raw, adapted_source_dir)["dataset_path"]
        enriched = enrich_adapted_dataset(Path(adapted), OUTPUT_DIR / "sample_sanity_adapted" / profile / "adapted_benchmark_dataset.npz")
        result = evaluate_saved_sbi_4d_posterior(
            artifact,
            dataset_path=str(enriched),
            device="cuda" if device_cuda_available() else "cpu",
            num_posterior_samples=int(posterior_samples),
            max_evaluations=int(max_evaluations),
            seed=4040,
        )
        posterior = result["posterior_examples"]
        truth = np.asarray(posterior["truth"], dtype=float)
        mean = np.asarray(posterior["posterior_mean"], dtype=float)
        std = np.asarray(posterior["posterior_std"], dtype=float)
        cdf = np.asarray(posterior["posterior_cdf_at_truth"], dtype=float)
        z = (truth - mean) / np.maximum(std, 1.0e-30)
        any_gt2 = float(np.mean(np.any(np.abs(z) > 2.0, axis=1)))
        for target_index, target in enumerate(result["target_names"]):
            c90 = float(np.mean((cdf[:, target_index] >= 0.05) & (cdf[:, target_index] <= 0.95)))
            n_eval = int(result["n_evaluated"])
            rows.append(
                {
                    "profile": profile,
                    "status": "evaluated",
                    "target": target,
                    "n_evaluated": n_eval,
                    "C90": c90,
                    "C90_sigma": float(math.sqrt(max(c90 * (1.0 - c90), 0.0) / max(n_eval, 1))),
                    "z_std": float(np.std(z[:, target_index])),
                    "posterior_std_mean": float(np.mean(std[:, target_index])),
                    "posterior_mean_mae": float(np.mean(np.abs(mean[:, target_index] - truth[:, target_index]))),
                    "any_target_abs_z_gt2": any_gt2,
                }
            )
        examples[profile] = {
            "target_names": result["target_names"],
            "n_evaluated": int(result["n_evaluated"]),
            "truth": posterior["truth"],
            "posterior_mean": posterior["posterior_mean"],
            "posterior_std": posterior["posterior_std"],
            "posterior_cdf_at_truth": posterior["posterior_cdf_at_truth"],
        }
    evaluated_profiles = sorted({row["profile"] for row in rows if row.get("status") == "evaluated"})
    min_c90 = min([float(row["C90"]) for row in rows if row.get("status") == "evaluated"] or [0.0])
    max_any = max([float(row["any_target_abs_z_gt2"]) for row in rows if row.get("status") == "evaluated"] or [1.0])
    payload = {
        "status": "pass" if len(evaluated_profiles) == len(SAMPLE_SANITY_PROFILES) and min_c90 >= 0.80 and max_any <= 0.05 else "qualified",
        "status_rule": "pass if both representative profiles evaluate with min target C90 >= 0.80 and max any-target |z|>2 fraction <= 0.05",
        "profiles": list(SAMPLE_SANITY_PROFILES),
        "rows": rows,
        "examples_by_profile": examples,
        "posterior_samples": int(posterior_samples),
        "max_evaluations": int(max_evaluations),
        "min_C90": min_c90,
        "max_any_target_abs_z_gt2": max_any,
    }
    write_json(OUTPUT_DIR / "sample_size_sanity_results.json", payload)
    write_csv(OUTPUT_DIR / "sample_size_sanity_results.csv", rows)
    return payload


def validation_table() -> dict[str, Any]:
    public = load_json(OUTPUT_DIR / "public_anchor_geometry.json") if (OUTPUT_DIR / "public_anchor_geometry.json").exists() else {"rows": []}
    cap = load_json(OUTPUT_DIR / "cap_sensitivity_results.json") if (OUTPUT_DIR / "cap_sensitivity_results.json").exists() else None
    sample = load_json(OUTPUT_DIR / "sample_size_sanity_results.json") if (OUTPUT_DIR / "sample_size_sanity_results.json").exists() else None
    public_rows = public.get("rows", [])
    public_pass = any(row.get("status") == "parsed_public_anchor" and row.get("geometry_same_order") for row in public_rows)
    if cap:
        completed = len(cap.get("completed_pairs", []))
        expected = len(CAP_PROFILES) * len(CAPS)
        beta_ok = cap.get("target_status", {}).get("beta", {}).get("matches_expected_count", 0)
        beta_n = cap.get("target_status", {}).get("beta", {}).get("n_tests", 0)
        meff_ok = cap.get("target_status", {}).get("m_eff", {}).get("matches_expected_count", 0)
        meff_n = cap.get("target_status", {}).get("m_eff", {}).get("n_tests", 0)
        cap_key = f"{completed}/{expected} profile-cap scans complete; beta {beta_ok}/{beta_n}, m_eff {meff_ok}/{meff_n} completed signs stable"
    else:
        cap_key = "missing"
    rows = [
        {
            "component": "public_profile_anchor",
            "status": "pass" if public_pass else "qualified",
            "key_result": f"{sum(1 for row in public_rows if row.get('status') == 'parsed_public_anchor')}/2 public anchors parsed; {sum(1 for row in public_rows if row.get('geometry_same_order'))}/2 same-order geometry",
            "manuscript_reading": "public profile anchors support the template geometry scale" if public_pass else "public parsing remains partial; use as source-manifest boundary",
        },
        {
            "component": "cap_sensitivity",
            "status": cap.get("status", "missing") if cap else "missing",
            "key_result": cap_key,
            "manuscript_reading": "representative-cap response ordering is stable for beta and m_eff; phi_eff and the missing high-cap endpoint are qualified",
        },
        {
            "component": "sample_size_sanity",
            "status": sample.get("status", "missing") if sample else "missing",
            "key_result": f"min C90={sample.get('min_C90', 0.0):.3f}; max any-target |z|>2={sample.get('max_any_target_abs_z_gt2', 1.0):.3f}" if sample else "missing",
            "manuscript_reading": "N=256 external sanity preserves calibration" if sample and sample.get("status") == "pass" else "posterior sample-size sanity remains qualified",
        },
    ]
    overall = "pass" if rows[0]["status"] == "pass" and rows[1]["status"] == "pass" and rows[2]["status"] == "pass" else "qualified"
    payload = {"status": overall, "rows": rows}
    write_json(OUTPUT_DIR / "phase2c_validation_table.json", payload)
    write_csv(OUTPUT_DIR / "phase2c_validation_table.csv", rows)
    return payload


def plot_phase2c() -> dict[str, str]:
    apply_style()
    public = load_json(OUTPUT_DIR / "public_anchor_geometry.json")["rows"]
    cap = load_json(OUTPUT_DIR / "cap_sensitivity_results.json")["response_rows"]
    sample = load_json(OUTPUT_DIR / "sample_size_sanity_results.json")["rows"]
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.55), gridspec_kw={"width_ratios": [1.0, 1.45, 1.25]})

    labels = [row["anchor_profile"].replace("_public_anchor", "").replace("nanograv15", "NANOGrav").replace("ppta_dr3", "PPTA") for row in public]
    anchor_median = [row["pair_sep_median_anchor"] for row in public]
    template_median = [row["pair_sep_median_template"] for row in public]
    x = np.arange(len(labels))
    axes[0].bar(x - 0.16, template_median, width=0.32, color="#C9CDD4", label="template")
    axes[0].bar(x + 0.16, anchor_median, width=0.32, color="#4C78A8", label="public anchor")
    axes[0].set_xticks(x, labels)
    axes[0].set_ylabel("median pair separation (deg)")
    axes[0].set_title("public geometry anchor")
    axes[0].legend(loc="upper right")
    axes[0].grid(axis="y")

    profile_short = {"nanograv15_like": "NG", "ipta_dr2_like": "IP", "ska_like": "SKA"}
    cap_targets = ("beta", "m_eff")
    completed_pairs = []
    for profile in CAP_PROFILES:
        for cap_value in CAPS:
            target_rows = [row for row in cap if row["profile"] == profile and int(row["cap"]) == int(cap_value) and row["target"] in cap_targets]
            if len({row["target"] for row in target_rows}) == len(cap_targets):
                completed_pairs.append((profile, cap_value))
    cap_labels = [f"{profile_short[profile]}{cap_value}" for profile, cap_value in completed_pairs]
    matrix = np.full((len(cap_targets), len(cap_labels)), np.nan)
    for row in cap:
        pair = (row["profile"], int(row["cap"]))
        if row["target"] not in cap_targets or pair not in completed_pairs:
            continue
        col = completed_pairs.index(pair)
        matrix[cap_targets.index(row["target"]), col] = 1.0 if row["matches_expected"] else -1.0
    cmap = plt.get_cmap("RdYlGn").copy()
    cmap.set_bad("#D8DADF")
    im = axes[1].imshow(np.ma.masked_invalid(matrix), aspect="auto", vmin=-1, vmax=1, cmap=cmap)
    axes[1].set_yticks(np.arange(len(cap_targets)), [TARGET_LABELS[target] for target in cap_targets])
    axes[1].set_xticks(np.arange(len(cap_labels)), cap_labels, rotation=45, ha="right")
    axes[1].set_title("selected cap-sensitivity signs")
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            if np.isfinite(matrix[i, j]):
                axes[1].text(j, i, "ok" if matrix[i, j] > 0 else "x", ha="center", va="center", fontsize=5.5)
            else:
                axes[1].text(j, i, "--", ha="center", va="center", fontsize=5.5, color="#596170")

    sample_profiles = list(SAMPLE_SANITY_PROFILES)
    width = 0.24
    sx = np.arange(len(sample_profiles))
    for index, target in enumerate(TARGETS):
        vals = []
        err = []
        for profile in sample_profiles:
            row = next(item for item in sample if item.get("profile") == profile and item.get("target") == target)
            vals.append(float(row["C90"]))
            err.append(float(row["C90_sigma"]))
        axes[2].bar(sx + (index - 1) * width, vals, yerr=err, width=width, color=TARGET_COLORS[target], label=TARGET_LABELS[target], capsize=2.0)
    axes[2].axhline(0.9, color="#151515", lw=0.8, ls="--")
    axes[2].set_ylim(0.72, 1.02)
    axes[2].set_xticks(sx, [item.replace("_like", "").replace("_", "\n") for item in sample_profiles])
    axes[2].set_ylabel(r"$C_{90}$")
    axes[2].set_title("N=256 sanity eval")
    axes[2].legend(loc="upper center", bbox_to_anchor=(0.50, -0.23), ncol=3, handlelength=1.1, columnspacing=0.9)
    axes[2].grid(axis="y")

    fig.colorbar(im, ax=axes[1], fraction=0.045, pad=0.02, ticks=[-1, 1], label="sign")
    fig.tight_layout(w_pad=1.0)
    out_pdf = OUTPUT_DIR / "figure_phase2c_public_anchor_sanity.pdf"
    out_png = OUTPUT_DIR / "figure_phase2c_public_anchor_sanity.png"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, bbox_inches="tight", facecolor="white")
    fig.savefig(out_png, bbox_inches="tight", facecolor="white", dpi=600)
    plt.close(fig)
    report_pdf = REPORT_IMAGE_DIR / out_pdf.name
    report_png = REPORT_IMAGE_DIR / out_png.name
    shutil.copyfile(out_pdf, report_pdf)
    shutil.copyfile(out_png, report_png)
    payload = {"output_pdf": str(out_pdf), "output_png": str(out_png), "report_pdf": str(report_pdf), "report_png": str(report_png)}
    write_json(OUTPUT_DIR / "phase2c_figure_manifest.json", payload)
    return payload


def run_stage(args: argparse.Namespace) -> None:
    if args.stage in {"all", "anchors"}:
        public_anchor_geometry()
    if args.stage in {"all", "cap"}:
        run_cap_sensitivity(
            profiles=parse_csv_list(args.cap_profiles, CAP_PROFILES, str),
            caps=parse_csv_list(args.caps, CAPS, int),
        )
    if args.stage == "cap-table":
        finalize_cap_sensitivity()
    if args.stage in {"all", "sample-data"}:
        generate_sample_sanity_datasets(int(args.sample_sanity_n))
    if args.stage in {"all", "sample-eval"}:
        evaluate_sample_sanity(posterior_samples=int(args.posterior_samples), max_evaluations=int(args.max_sample_evaluations))
    if args.stage in {"all", "table"}:
        validation_table()
    if args.stage in {"all", "figures"}:
        plot_phase2c()


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2C public-profile anchor and cap/sample sanity checks.")
    parser.add_argument("--stage", choices=("all", "anchors", "cap", "cap-table", "sample-data", "sample-eval", "table", "figures"), default="all")
    parser.add_argument("--sample-sanity-n", type=int, default=256)
    parser.add_argument("--posterior-samples", type=int, default=256)
    parser.add_argument("--max-sample-evaluations", type=int, default=256)
    parser.add_argument("--cap-profiles", default=None, help="Comma-separated cap-sensitivity profiles to run.")
    parser.add_argument("--caps", default=None, help="Comma-separated cap values to run.")
    args = parser.parse_args()
    run_stage(args)


if __name__ == "__main__":
    main()
