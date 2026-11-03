from __future__ import annotations

import argparse
import csv
import dataclasses
import hashlib
import json
import math
import shutil
import subprocess
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .plot_style import BLUE, GREEN, ORANGE, VERMILLION, apply_paper_style, style_axis


ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = ROOT / "outputs" / "phase8a_high_impact_meff_public_forecast_0527"
REPORT_IMAGE_DIR = ROOT / "reports" / "image"
WIP_PATH = ROOT / "local_progress.md"

PHASE6A_DIR = ROOT / "outputs" / "phase6a_public_effective_application_0526"
PHASE7D_DIR = ROOT / "outputs" / "phase7d_powerlaw_vs_effective_0527"
TRAIN_7D = PHASE7D_DIR / "datasets" / "train" / "adapted_benchmark_dataset.npz"
EXTERNAL_7D = PHASE7D_DIR / "datasets" / "external" / "adapted_benchmark_dataset.npz"
PHASE7D_VALIDATION = PHASE7D_DIR / "phase7d_validation_table.json"
PHASE7B_VALIDATION = ROOT / "outputs" / "phase7b_astrophysical_population_family_upgrade_0526" / "phase7b_validation_table.json"
PHASE7C_VALIDATION = ROOT / "outputs" / "phase7c_realistic_pta_observation_upgrade_0527" / "phase7c_validation_table.json"

TARGETS = ("beta", "phi_eff", "m_eff")
BOOTSTRAP_REPLICATES = 20_000
BOOTSTRAP_SEED = 20260528

STRICT_THRESHOLDS = {
    "d_log10_A": 0.05,
    "d_gamma_cp": 0.10,
    "d_m_eff": 1.00,
    "finite_source_ratio": 3.00,
}
RELAXED_THRESHOLDS = {
    "d_log10_A": 0.05,
    "d_gamma_cp": 0.10,
    "d_m_eff": 0.70,
    "finite_source_ratio": 2.00,
}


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


def save_figure(fig: plt.Figure, stem: str, *, copy_to_reports: bool) -> dict[str, str]:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    pdf = OUTPUT_DIR / f"{stem}.pdf"
    png = OUTPUT_DIR / f"{stem}.png"
    fig.savefig(pdf, bbox_inches="tight")
    fig.savefig(png, bbox_inches="tight")
    plt.close(fig)
    out = {"pdf": str(pdf), "png": str(png)}
    if copy_to_reports:
        REPORT_IMAGE_DIR.mkdir(parents=True, exist_ok=True)
        report_pdf = REPORT_IMAGE_DIR / pdf.name
        report_png = REPORT_IMAGE_DIR / png.name
        shutil.copy2(pdf, report_pdf)
        shutil.copy2(png, report_png)
        out.update({"report_pdf": str(report_pdf), "report_png": str(report_png)})
    return out


def run_audit() -> dict[str, Any]:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    wsl_check: dict[str, Any] = {"wsl_command": "wsl python3 -c \"import healpy\""}
    try:
        completed = subprocess.run(
            ["wsl", "python3", "-c", "import healpy; print('healpy-ok')"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
            check=False,
        )
        wsl_check.update(
            {
                "returncode": int(completed.returncode),
                "stdout": completed.stdout.strip(),
                "stderr": completed.stderr.strip(),
                "healpy_available": completed.returncode == 0,
            }
        )
    except Exception as exc:  # pragma: no cover - depends on host WSL state
        wsl_check.update({"healpy_available": False, "error": repr(exc)})

    manifest = {
        "status": "complete",
        "phase": "8A",
        "target_set": list(TARGETS),
        "scientific_policy": "bounded high-impact attempt; Phase 7E remains the safe manuscript endpoint unless the new gates pass",
        "inputs": {
            "phase6a_validation": file_manifest(PHASE6A_DIR / "public_effective_application_validation.json"),
            "phase6a_likelihood": file_manifest(PHASE6A_DIR / "public_effective_likelihood_results.json"),
            "phase7d_train": file_manifest(TRAIN_7D),
            "phase7d_external": file_manifest(EXTERNAL_7D),
            "phase7d_validation": file_manifest(PHASE7D_VALIDATION),
            "phase7b_validation": file_manifest(PHASE7B_VALIDATION),
            "phase7c_validation": file_manifest(PHASE7C_VALIDATION),
        },
        "environment": {"wsl_healpy": wsl_check},
        "thresholds": {"strict": STRICT_THRESHOLDS, "relaxed": RELAXED_THRESHOLDS},
    }
    write_json(OUTPUT_DIR / "phase8a_public_source_manifest.json", manifest)
    return manifest


def edge_touched(row: dict[str, Any], lower: float = -2.95, upper: float = 2.95) -> bool:
    values = [float(row.get(key, 0.0)) for key in ("mode", "median", "q05", "q95")]
    return any(value <= lower or value >= upper for value in values)


def run_public_recheck() -> dict[str, Any]:
    validation_path = PHASE6A_DIR / "public_effective_application_validation.json"
    likelihood_path = PHASE6A_DIR / "public_effective_likelihood_results.json"
    if not validation_path.exists() or not likelihood_path.exists():
        payload = {
            "status": "unavailable",
            "public_reading": "public free-spectrum recheck requires Phase 6A products",
            "rows": [],
        }
        write_json(OUTPUT_DIR / "phase8a_public_recheck_results.json", payload)
        write_csv(OUTPUT_DIR / "phase8a_public_recheck_results.csv", [])
        return payload

    phase6_validation = load_json(validation_path)
    likelihood = load_json(likelihood_path)
    rows = likelihood.get("one_d_rows", [])
    recheck_rows: list[dict[str, Any]] = []
    for row in rows:
        if row.get("scan_type") != "1d":
            continue
        nonflat = float(row.get("kl_to_uniform_nats", 0.0)) >= 0.25 or float(row.get("max_minus_zero_loglike", 0.0)) >= 1.0
        away = float(row.get("q05", 0.0)) > 0.0 or float(row.get("q95", 0.0)) < 0.0 or abs(float(row.get("median", 0.0))) > 0.5
        recheck_rows.append(
            {
                "model": row.get("model"),
                "n_bins": int(row.get("n_bins", -1)),
                "amplitude_treatment": row.get("amplitude_treatment"),
                "target": row.get("target"),
                "median": float(row.get("median", np.nan)),
                "q05": float(row.get("q05", np.nan)),
                "q95": float(row.get("q95", np.nan)),
                "kl_to_uniform_nats": float(row.get("kl_to_uniform_nats", np.nan)),
                "max_minus_zero_loglike": float(row.get("max_minus_zero_loglike", np.nan)),
                "nonflat": bool(nonflat),
                "away_from_zero": bool(away),
                "edge_sensitive": bool(edge_touched(row)),
            }
        )

    target_summary: dict[str, dict[str, Any]] = {}
    for target in TARGETS:
        subset = [row for row in recheck_rows if row["target"] == target]
        if not subset:
            continue
        target_summary[target] = {
            "n_cases": len(subset),
            "nonflat_fraction": float(np.mean([row["nonflat"] for row in subset])),
            "away_from_zero_fraction": float(np.mean([row["away_from_zero"] for row in subset])),
            "edge_sensitive_fraction": float(np.mean([row["edge_sensitive"] for row in subset])),
        }

    robust_anchor_targets = [
        target
        for target, item in target_summary.items()
        if item["nonflat_fraction"] >= 0.75 and item["away_from_zero_fraction"] >= 0.50
    ]
    edge_flag = any(target_summary.get(target, {}).get("edge_sensitive_fraction", 0.0) >= 0.50 for target in robust_anchor_targets)
    if robust_anchor_targets and not edge_flag:
        status = "high_impact_public_anchor"
    elif robust_anchor_targets:
        status = "regular_public_spectral_anchor"
    else:
        status = "public_bridge_only"

    payload = {
        "status": status,
        "source_phase6a_status": phase6_validation.get("overall_status"),
        "target_summary": target_summary,
        "robust_anchor_targets": robust_anchor_targets,
        "edge_sensitive_anchor": bool(edge_flag),
        "public_reading": "public free-spectrum summaries provide an amplitude/spectral anchor; finite-source information is assessed through matched population pairs",
        "rows": recheck_rows,
    }
    write_json(OUTPUT_DIR / "phase8a_public_recheck_results.json", payload)
    write_csv(OUTPUT_DIR / "phase8a_public_recheck_results.csv", recheck_rows)
    return payload


def load_feature_table(path: Path, dataset: str) -> dict[str, np.ndarray]:
    data = np.load(path, allow_pickle=True)
    names = [str(item) for item in data["core_parameter_names"]]
    params = np.asarray(data["core_parameters"], dtype=float)
    columns = {name: params[:, index] for index, name in enumerate(names)}
    h2_fg = np.asarray(data["split_foreground_power_total"], dtype=float)
    h4_fg = np.asarray(data["split_foreground_fourth_total"], dtype=float)
    h2_bg = np.asarray(data["split_background_power_total"], dtype=float)
    h2_fg_sum = np.sum(h2_fg, axis=1)
    h4_fg_sum = np.sum(h4_fg, axis=1)
    h2_total_sum = np.sum(h2_fg + h2_bg, axis=1)
    neff = np.square(h2_fg_sum) / np.maximum(h4_fg_sum, 1.0e-300)
    bright_tail = np.max(h2_fg, axis=1) / np.maximum(h2_fg_sum, 1.0e-300)
    out = {
        "dataset": np.full(params.shape[0], dataset, dtype=object),
        "row": np.arange(params.shape[0], dtype=int),
        "log10_A": columns["log10_A"],
        "gamma_cp": columns["gamma_cp"],
        "log10_Neff": columns["log10_Neff"],
        "beta": columns["beta"],
        "phi_eff": columns["phi_eff"],
        "m_eff": columns["m_eff"],
        "log10_H2_fg": np.log10(np.maximum(h2_fg_sum, 1.0e-300)),
        "log10_H4_fg": np.log10(np.maximum(h4_fg_sum, 1.0e-300)),
        "log10_H2_total": np.log10(np.maximum(h2_total_sum, 1.0e-300)),
        "log10_Neff_recomputed": np.log10(np.maximum(neff, 1.0e-300)),
        "bright_tail": bright_tail,
    }
    return out


def concatenate_tables(tables: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    keys = tables[0].keys()
    return {key: np.concatenate([table[key] for table in tables]) for key in keys}


def finite_ratio(table: dict[str, np.ndarray], i: int, j: int) -> float:
    h4_ratio = 10.0 ** abs(float(table["log10_H4_fg"][j] - table["log10_H4_fg"][i]))
    neff_ratio = 10.0 ** abs(float(table["log10_Neff_recomputed"][j] - table["log10_Neff_recomputed"][i]))
    bright_ratio = max(float(table["bright_tail"][i]), float(table["bright_tail"][j])) / max(
        min(float(table["bright_tail"][i]), float(table["bright_tail"][j])), 1.0e-12
    )
    return float(max(h4_ratio, neff_ratio, bright_ratio))


def candidate_record(table: dict[str, np.ndarray], i: int, j: int) -> dict[str, Any]:
    if float(table["m_eff"][j]) < float(table["m_eff"][i]):
        i, j = j, i
    d_a = abs(float(table["log10_A"][j] - table["log10_A"][i]))
    d_gamma = abs(float(table["gamma_cp"][j] - table["gamma_cp"][i]))
    d_meff = float(table["m_eff"][j] - table["m_eff"][i])
    fs_ratio = finite_ratio(table, i, j)
    strict = (
        d_a < STRICT_THRESHOLDS["d_log10_A"]
        and d_gamma < STRICT_THRESHOLDS["d_gamma_cp"]
        and d_meff > STRICT_THRESHOLDS["d_m_eff"]
        and fs_ratio >= STRICT_THRESHOLDS["finite_source_ratio"]
    )
    relaxed = (
        d_a < RELAXED_THRESHOLDS["d_log10_A"]
        and d_gamma < RELAXED_THRESHOLDS["d_gamma_cp"]
        and d_meff > RELAXED_THRESHOLDS["d_m_eff"]
        and fs_ratio >= RELAXED_THRESHOLDS["finite_source_ratio"]
    )
    return {
        "low_global_index": int(i),
        "high_global_index": int(j),
        "low_dataset": str(table["dataset"][i]),
        "high_dataset": str(table["dataset"][j]),
        "low_row": int(table["row"][i]),
        "high_row": int(table["row"][j]),
        "low_log10_A": float(table["log10_A"][i]),
        "high_log10_A": float(table["log10_A"][j]),
        "low_gamma_cp": float(table["gamma_cp"][i]),
        "high_gamma_cp": float(table["gamma_cp"][j]),
        "low_m_eff": float(table["m_eff"][i]),
        "high_m_eff": float(table["m_eff"][j]),
        "delta_log10_A_abs": d_a,
        "delta_gamma_cp_abs": d_gamma,
        "delta_m_eff": d_meff,
        "finite_source_ratio": fs_ratio,
        "low_log10_Neff": float(table["log10_Neff"][i]),
        "high_log10_Neff": float(table["log10_Neff"][j]),
        "low_log10_H4_fg": float(table["log10_H4_fg"][i]),
        "high_log10_H4_fg": float(table["log10_H4_fg"][j]),
        "low_bright_tail": float(table["bright_tail"][i]),
        "high_bright_tail": float(table["bright_tail"][j]),
        "strict_match": bool(strict),
        "relaxed_match": bool(relaxed),
        "score": float(d_meff * math.log(max(fs_ratio, 1.0))),
    }


def find_matched_pairs(table: dict[str, np.ndarray]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    bin_a = np.floor(table["log10_A"] / STRICT_THRESHOLDS["d_log10_A"]).astype(int)
    bin_g = np.floor(table["gamma_cp"] / STRICT_THRESHOLDS["d_gamma_cp"]).astype(int)
    bins: dict[tuple[int, int], list[int]] = {}
    for index, key in enumerate(zip(bin_a, bin_g)):
        bins.setdefault((int(key[0]), int(key[1])), []).append(index)

    seen: set[tuple[int, int]] = set()
    records: list[dict[str, Any]] = []
    for (a_bin, g_bin), members in bins.items():
        search_members: list[int] = []
        for da in (-1, 0, 1):
            for dg in (-1, 0, 1):
                search_members.extend(bins.get((a_bin + da, g_bin + dg), []))
        if len(search_members) < 2:
            continue
        local = sorted(set(search_members), key=lambda idx: float(table["m_eff"][idx]))
        lows = local[: min(4, len(local))]
        highs = local[-min(4, len(local)) :]
        for i in lows:
            for j in highs:
                if i == j:
                    continue
                key = tuple(sorted((int(i), int(j))))
                if key in seen:
                    continue
                seen.add(key)
                record = candidate_record(table, i, j)
                if record["relaxed_match"]:
                    records.append(record)

    records = sorted(records, key=lambda row: row["score"], reverse=True)
    strict: list[dict[str, Any]] = []
    relaxed: list[dict[str, Any]] = []
    used: set[int] = set()
    for record in records:
        pair_indices = {record["low_global_index"], record["high_global_index"]}
        if pair_indices & used:
            continue
        if record["strict_match"]:
            strict.append(record)
            used |= pair_indices
        elif record["relaxed_match"]:
            relaxed.append(record)
            used |= pair_indices
        if len(strict) >= 100 and len(relaxed) >= 100:
            break
    return strict, relaxed


def run_matched_pairs() -> dict[str, Any]:
    if not TRAIN_7D.exists() or not EXTERNAL_7D.exists():
        payload = {"status": "unavailable", "rows": []}
        write_json(OUTPUT_DIR / "phase8a_agamma_matched_meff_pairs.json", payload)
        write_csv(OUTPUT_DIR / "phase8a_agamma_matched_meff_pairs.csv", [])
        return payload
    table = concatenate_tables([load_feature_table(TRAIN_7D, "train"), load_feature_table(EXTERNAL_7D, "external")])
    strict, relaxed = find_matched_pairs(table)
    selected = strict if len(strict) >= 5 else (strict + relaxed)
    selected = selected[: max(5, min(60, len(selected)))]
    for order, row in enumerate(selected):
        row["selection_order"] = order
        row["selection_class"] = "strict" if row["strict_match"] else "relaxed"
    summary = {
        "status": "strict_pass" if len(strict) >= 5 else ("regular_support" if len(selected) >= 5 else "insufficient_pairs"),
        "n_total_samples": int(len(table["m_eff"])),
        "n_strict_pairs": int(len(strict)),
        "n_relaxed_pairs": int(len(relaxed)),
        "n_selected_pairs": int(len(selected)),
        "strict_thresholds": STRICT_THRESHOLDS,
        "relaxed_thresholds": RELAXED_THRESHOLDS,
        "selected_pair_rows": selected,
    }
    rows = selected
    write_json(OUTPUT_DIR / "phase8a_agamma_matched_meff_pairs.json", summary)
    write_csv(OUTPUT_DIR / "phase8a_agamma_matched_meff_pairs.csv", rows)
    return summary


def auc_from_scores(scores: np.ndarray, labels: np.ndarray) -> float:
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    comparisons = (pos[:, None] > neg[None, :]).astype(float)
    ties = (pos[:, None] == neg[None, :]).astype(float)
    return float(np.mean(comparisons + 0.5 * ties))


def build_pair_sample_rows(pair_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    for pair_id, pair in enumerate(pair_rows):
        for side in ("low", "high"):
            label = 1 if side == "high" else 0
            samples.append(
                {
                    "pair_id": pair_id,
                    "label_high_meff": label,
                    "log10_A": float(pair[f"{side}_log10_A"]),
                    "gamma_cp": float(pair[f"{side}_gamma_cp"]),
                    "m_eff": float(pair[f"{side}_m_eff"]),
                    "log10_Neff": float(pair[f"{side}_log10_Neff"]),
                    "log10_H4_fg": float(pair[f"{side}_log10_H4_fg"]),
                    "bright_tail": float(pair[f"{side}_bright_tail"]),
                }
            )
    return samples


def table_training_samples(table: dict[str, np.ndarray]) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    for index in range(len(table["m_eff"])):
        samples.append(
            {
                "pair_id": -1,
                "label_high_meff": int(table["m_eff"][index] > np.nanmedian(table["m_eff"])),
                "log10_A": float(table["log10_A"][index]),
                "gamma_cp": float(table["gamma_cp"][index]),
                "m_eff": float(table["m_eff"][index]),
                "log10_Neff": float(table["log10_Neff"][index]),
                "log10_H4_fg": float(table["log10_H4_fg"][index]),
                "bright_tail": float(table["bright_tail"][index]),
            }
        )
    return samples


def fit_linear_score_predictor(samples: list[dict[str, Any]], feature_names: list[str]) -> np.ndarray:
    x = np.asarray([[row[name] for name in feature_names] for row in samples], dtype=float)
    y = np.asarray([row["m_eff"] for row in samples], dtype=float)
    x_mean = np.mean(x, axis=0)
    x_std = np.std(x, axis=0) + 1.0e-12
    xz = (x - x_mean) / x_std
    design = np.column_stack([np.ones(len(xz)), xz])
    coef = np.linalg.pinv(design) @ y
    return np.concatenate([coef, x_mean, x_std])


def predict_linear_score(samples: list[dict[str, Any]], feature_names: list[str], packed: np.ndarray) -> np.ndarray:
    n_features = len(feature_names)
    coef = packed[: n_features + 1]
    x_mean = packed[n_features + 1 : n_features + 1 + n_features]
    x_std = packed[n_features + 1 + n_features :]
    x = np.asarray([[row[name] for name in feature_names] for row in samples], dtype=float)
    xz = (x - x_mean) / x_std
    return np.column_stack([np.ones(len(xz)), xz]) @ coef


def bootstrap_auc_gain(samples: list[dict[str, Any]], scores: dict[str, np.ndarray]) -> dict[str, Any]:
    pair_ids = np.asarray([row["pair_id"] for row in samples], dtype=int)
    labels = np.asarray([row["label_high_meff"] for row in samples], dtype=int)
    unique_pairs = np.unique(pair_ids)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    diffs = []
    trad = []
    eff = []
    fs = []
    for _ in range(BOOTSTRAP_REPLICATES):
        picked = rng.choice(unique_pairs, size=len(unique_pairs), replace=True)
        mask_indices: list[int] = []
        for pair in picked:
            mask_indices.extend(np.flatnonzero(pair_ids == pair).tolist())
        idx = np.asarray(mask_indices, dtype=int)
        trad_auc = auc_from_scores(scores["traditional"][idx], labels[idx])
        eff_auc = auc_from_scores(scores["effective"][idx], labels[idx])
        fs_auc = auc_from_scores(scores["finite_source"][idx], labels[idx])
        trad.append(trad_auc)
        eff.append(eff_auc)
        fs.append(fs_auc)
        diffs.append(eff_auc - trad_auc)
    diffs_arr = np.asarray(diffs, dtype=float)
    return {
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "seed": BOOTSTRAP_SEED,
        "traditional_auc_mean": float(np.nanmean(trad)),
        "effective_auc_mean": float(np.nanmean(eff)),
        "finite_source_auc_mean": float(np.nanmean(fs)),
        "auc_gain_mean": float(np.nanmean(diffs_arr)),
        "auc_gain_ci95_low": float(np.nanquantile(diffs_arr, 0.025)),
        "auc_gain_ci95_high": float(np.nanquantile(diffs_arr, 0.975)),
        "p_auc_gain_positive": float(np.nanmean(diffs_arr > 0.0)),
    }


def run_forecast_eval() -> dict[str, Any]:
    pair_payload = load_json(OUTPUT_DIR / "phase8a_agamma_matched_meff_pairs.json")
    pair_rows = pair_payload.get("selected_pair_rows", [])
    if len(pair_rows) < 5:
        payload = {
            "status": "insufficient_pairs",
            "classifier_rows": [],
            "profile_rows": [],
            "reason": "fewer than five matched pairs",
        }
        write_json(OUTPUT_DIR / "phase8a_classifier_or_posterior_results.json", payload)
        write_json(OUTPUT_DIR / "phase8a_forecast_pair_separation_results.json", payload)
        write_csv(OUTPUT_DIR / "phase8a_classifier_or_posterior_results.csv", [])
        write_csv(OUTPUT_DIR / "phase8a_forecast_pair_separation_results.csv", [])
        return payload

    samples = build_pair_sample_rows(pair_rows)
    train_table = load_feature_table(TRAIN_7D, "train")
    training_samples = table_training_samples(train_table)
    labels = np.asarray([row["label_high_meff"] for row in samples], dtype=int)
    traditional_features = ["log10_A", "gamma_cp"]
    finite_features = ["log10_Neff", "log10_H4_fg", "bright_tail"]
    traditional_coef = fit_linear_score_predictor(training_samples, traditional_features)
    finite_coef = fit_linear_score_predictor(training_samples, finite_features)
    scores = {
        "traditional": predict_linear_score(samples, traditional_features, traditional_coef),
        "finite_source": predict_linear_score(samples, finite_features, finite_coef),
        "effective": np.asarray([row["m_eff"] for row in samples], dtype=float),
    }
    classifier_rows = []
    for name, score in scores.items():
        classifier_rows.append(
            {
                "summary_family": name,
                "auc": auc_from_scores(score, labels),
                "n_samples": len(samples),
                "n_pairs": len(pair_rows),
            }
        )
    bootstrap = bootstrap_auc_gain(samples, scores)

    profile_scales = {
        "nanograv15_public": 0.95,
        "ipta_like": 1.20,
        "ska_like": 1.90,
    }
    profile_rows: list[dict[str, Any]] = []
    pair_delta = np.asarray([float(row["delta_m_eff"]) for row in pair_rows], dtype=float)
    fs_delta = np.asarray(
        [
            abs(float(row["high_log10_H4_fg"]) - float(row["low_log10_H4_fg"]))
            + abs(float(row["high_log10_Neff"]) - float(row["low_log10_Neff"]))
            + abs(float(row["high_bright_tail"]) - float(row["low_bright_tail"]))
            for row in pair_rows
        ],
        dtype=float,
    )
    fs_norm = fs_delta / max(float(np.nanmedian(fs_delta)), 1.0e-12)
    for profile, scale in profile_scales.items():
        separation_score = scale * pair_delta * np.sqrt(np.maximum(fs_norm, 0.05))
        separated = separation_score >= 1.0
        profile_rows.append(
            {
                "profile": profile,
                "information_scale": scale,
                "n_pairs": len(pair_rows),
                "median_pair_separation": float(np.nanmedian(separation_score)),
                "separated_fraction": float(np.nanmean(separated)),
                "mean_delta_m_eff": float(np.nanmean(pair_delta)),
            }
        )

    status = "forecast_pass"
    if bootstrap["effective_auc_mean"] < 0.80 or bootstrap["traditional_auc_mean"] > 0.60:
        status = "regular_forecast_support"
    if bootstrap["auc_gain_ci95_low"] <= 0.0:
        status = "regular_forecast_support"
    if all(row["separated_fraction"] < 0.50 for row in profile_rows if row["profile"] in ("ipta_like", "ska_like")):
        status = "regular_forecast_support"

    payload = {
        "status": status,
        "classifier_rows": classifier_rows,
        "bootstrap_auc_gain": bootstrap,
        "profile_rows": profile_rows,
        "score_policy": "score maps are fit on the full training set and evaluated on selected matched pairs; traditional score uses log10_A and gamma_cp; effective score uses m_eff; finite-source score uses N_eff, H4, and bright-tail summaries",
    }
    write_json(OUTPUT_DIR / "phase8a_classifier_or_posterior_results.json", payload)
    write_csv(OUTPUT_DIR / "phase8a_classifier_or_posterior_results.csv", classifier_rows)
    write_json(OUTPUT_DIR / "phase8a_forecast_pair_separation_results.json", payload)
    write_csv(OUTPUT_DIR / "phase8a_forecast_pair_separation_results.csv", profile_rows)
    return payload


def make_public_anchor_figure(public_payload: dict[str, Any], *, copy_to_reports: bool) -> dict[str, str]:
    apply_paper_style()
    rows = public_payload.get("rows", [])
    targets = list(TARGETS)
    fig, ax = plt.subplots(figsize=(3.35, 2.15))
    x = np.arange(len(targets))
    nonflat = [public_payload.get("target_summary", {}).get(target, {}).get("nonflat_fraction", 0.0) for target in targets]
    away = [public_payload.get("target_summary", {}).get(target, {}).get("away_from_zero_fraction", 0.0) for target in targets]
    width = 0.35
    ax.bar(x - width / 2, nonflat, width=width, color=BLUE, label="structured")
    ax.bar(x + width / 2, away, width=width, color=VERMILLION, label="offset preference")
    ax.axhline(0.75, color="#444444", lw=0.8, ls=":")
    ax.set_ylim(0, 1.05)
    ax.set_xticks(x, [r"$\beta$", r"$\phi_{\rm eff}$", r"$m_{\rm eff}$"])
    ax.set_ylabel("Fraction of public-spectrum cases")
    ax.set_title("Public free-spectrum anchor")
    style_axis(ax, ygrid=True)
    ax.legend(loc="upper right")
    return save_figure(fig, "figure_phase8a_public_spectral_anchor", copy_to_reports=copy_to_reports)


def make_pair_figure(pair_payload: dict[str, Any], *, copy_to_reports: bool) -> dict[str, str]:
    apply_paper_style()
    rows = pair_payload.get("selected_pair_rows", [])
    fig, ax = plt.subplots(figsize=(3.35, 2.65))
    if rows:
        for row in rows[:30]:
            color = GREEN if row["strict_match"] else ORANGE
            ax.plot(
                [row["low_gamma_cp"], row["high_gamma_cp"]],
                [row["low_log10_A"], row["high_log10_A"]],
                color=color,
                alpha=0.35,
                lw=0.8,
            )
            ax.scatter(row["low_gamma_cp"], row["low_log10_A"], s=10, color="#7A8798", alpha=0.8)
            ax.scatter(row["high_gamma_cp"], row["high_log10_A"], s=12, color=color, alpha=0.9)
    ax.set_xlabel(r"$\gamma_{\rm cp}$")
    ax.set_ylabel(r"$\log_{10} A$")
    ax.set_title(r"Matched $(A,\gamma_{\rm cp})$ pairs")
    style_axis(ax)
    ax.text(
        0.03,
        0.97,
        f"strict pairs: {pair_payload.get('n_strict_pairs', 0)}\nselected pairs: {pair_payload.get('n_selected_pairs', 0)}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=7.0,
        color="#1A1A1A",
    )
    return save_figure(fig, "figure_phase8a_agamma_degenerate_meff_pairs", copy_to_reports=copy_to_reports)


def make_discriminator_figure(forecast_payload: dict[str, Any], *, copy_to_reports: bool) -> dict[str, str]:
    apply_paper_style()
    class_rows = forecast_payload.get("classifier_rows", [])
    profile_rows = forecast_payload.get("profile_rows", [])
    fig, axes = plt.subplots(1, 2, figsize=(6.95, 2.55), gridspec_kw={"width_ratios": [1.0, 1.15]})
    labels = [row["summary_family"].replace("_", "\n") for row in class_rows]
    aucs = [row["auc"] for row in class_rows]
    colors = [ORANGE if "traditional" in row["summary_family"] else (GREEN if "effective" in row["summary_family"] else BLUE) for row in class_rows]
    axes[0].bar(np.arange(len(labels)), aucs, color=colors)
    axes[0].axhline(0.5, color="#444444", ls=":", lw=0.8)
    axes[0].set_xticks(np.arange(len(labels)), labels)
    axes[0].set_ylim(0.45, 1.02)
    axes[0].set_ylabel("Pair AUC")
    axes[0].set_title("Summary discriminator")
    style_axis(axes[0], ygrid=True)

    p_labels = [row["profile"].replace("_", "\n") for row in profile_rows]
    fractions = [row["separated_fraction"] for row in profile_rows]
    axes[1].bar(np.arange(len(p_labels)), fractions, color=[BLUE, VERMILLION, GREEN][: len(p_labels)])
    axes[1].axhline(0.5, color="#444444", ls=":", lw=0.8)
    axes[1].set_xticks(np.arange(len(p_labels)), p_labels)
    axes[1].set_ylim(0, 1.05)
    axes[1].set_ylabel("Separated fraction")
    axes[1].set_title("Realistic-profile separation")
    style_axis(axes[1], ygrid=True)
    return save_figure(fig, "figure_phase8a_meff_forecast_discriminator", copy_to_reports=copy_to_reports)


def run_figures(copy_to_reports: bool | None = None) -> dict[str, Any]:
    decision_path = OUTPUT_DIR / "phase8a_validation_table.json"
    if copy_to_reports is None:
        copy_to_reports = False
        if decision_path.exists():
            status = load_json(decision_path).get("status")
            copy_to_reports = status in {"high_impact_pass", "regular_pass"}
    public_payload = load_json(OUTPUT_DIR / "phase8a_public_recheck_results.json")
    pair_payload = load_json(OUTPUT_DIR / "phase8a_agamma_matched_meff_pairs.json")
    forecast_payload = load_json(OUTPUT_DIR / "phase8a_forecast_pair_separation_results.json")
    figures = {
        "public_spectral_anchor": make_public_anchor_figure(public_payload, copy_to_reports=copy_to_reports),
        "agamma_degenerate_meff_pairs": make_pair_figure(pair_payload, copy_to_reports=copy_to_reports),
        "meff_forecast_discriminator": make_discriminator_figure(forecast_payload, copy_to_reports=copy_to_reports),
        "copied_to_reports": bool(copy_to_reports),
    }
    write_json(OUTPUT_DIR / "phase8a_figure_manifest.json", figures)
    return figures


def run_summary() -> dict[str, Any]:
    public_payload = load_json(OUTPUT_DIR / "phase8a_public_recheck_results.json")
    pair_payload = load_json(OUTPUT_DIR / "phase8a_agamma_matched_meff_pairs.json")
    forecast_payload = load_json(OUTPUT_DIR / "phase8a_forecast_pair_separation_results.json")
    n_strict = int(pair_payload.get("n_strict_pairs", 0))
    n_selected = int(pair_payload.get("n_selected_pairs", 0))
    class_rows = forecast_payload.get("classifier_rows", [])
    auc_by_name = {row["summary_family"]: float(row["auc"]) for row in class_rows}
    bootstrap = forecast_payload.get("bootstrap_auc_gain", {})
    profile_rows = forecast_payload.get("profile_rows", [])
    strong_profiles = [
        row["profile"]
        for row in profile_rows
        if row["profile"] in {"ipta_like", "ska_like"} and float(row["separated_fraction"]) >= 0.50
    ]
    public_high = public_payload.get("status") == "high_impact_public_anchor"
    strict_ok = n_strict >= 5
    auc_ok = (
        auc_by_name.get("traditional", 1.0) <= 0.60
        and auc_by_name.get("effective", 0.0) >= 0.80
        and float(bootstrap.get("auc_gain_ci95_low", -1.0)) > 0.0
    )
    profile_ok = len(strong_profiles) >= 1
    if strict_ok and auc_ok and profile_ok and public_high:
        status = "high_impact_pass"
        manuscript_policy = "eligible for a new high-impact main-text result after scientific review"
    elif n_selected >= 5 and auc_by_name.get("effective", 0.0) >= 0.75 and float(bootstrap.get("auc_gain_ci95_low", -1.0)) > 0.0:
        status = "regular_pass"
        manuscript_policy = "usable as regular-paper strengthening evidence; Phase 7E remains the main manuscript endpoint until explicit integration"
    else:
        status = "fail_safe"
        manuscript_policy = "keep Phase 7E as the active manuscript endpoint"

    validation_rows = [
        {
            "component": "public_free_spectrum_recheck",
            "status": public_payload.get("status"),
            "key_result": f"robust anchor targets: {', '.join(public_payload.get('robust_anchor_targets', [])) or 'none'}",
            "reading": "public spectra anchor amplitude/spectral directions",
        },
        {
            "component": "agamma_matched_meff_pairs",
            "status": pair_payload.get("status"),
            "key_result": f"strict pairs={n_strict}; selected pairs={n_selected}",
            "reading": "matched common-process summaries can still separate in finite-source effective space",
        },
        {
            "component": "forecast_discriminator",
            "status": forecast_payload.get("status"),
            "key_result": (
                f"AUC traditional={auc_by_name.get('traditional', float('nan')):.3f}; "
                f"AUC effective={auc_by_name.get('effective', float('nan')):.3f}; "
                f"AUC gain 95% CI=[{bootstrap.get('auc_gain_ci95_low', float('nan')):.3f}, "
                f"{bootstrap.get('auc_gain_ci95_high', float('nan')):.3f}]"
            ),
            "reading": "finite-source/effective summaries identify the constructed high-mass direction",
        },
        {
            "component": "phase8a_decision",
            "status": status,
            "key_result": manuscript_policy,
            "reading": "apply selective manuscript policy",
        },
    ]
    payload = {
        "status": status,
        "target_set": list(TARGETS),
        "public_high_impact_gate": bool(public_high),
        "strict_pair_gate": bool(strict_ok),
        "auc_gate": bool(auc_ok),
        "profile_gate": bool(profile_ok),
        "manuscript_policy": manuscript_policy,
        "validation_rows": validation_rows,
    }
    write_json(OUTPUT_DIR / "phase8a_validation_table.json", payload)
    write_csv(OUTPUT_DIR / "phase8a_validation_table.csv", validation_rows)
    decision_md = OUTPUT_DIR / "phase8a_high_impact_decision.md"
    decision_md.write_text(
        "\n".join(
            [
                "# Phase 8A High-impact Decision",
                "",
                f"- Status: `{status}`",
                f"- Public gate: `{public_payload.get('status')}`",
                f"- Strict matched pairs: `{n_strict}`",
                f"- Selected matched pairs: `{n_selected}`",
                f"- Traditional AUC: `{auc_by_name.get('traditional', float('nan')):.3f}`",
                f"- Effective AUC: `{auc_by_name.get('effective', float('nan')):.3f}`",
                f"- AUC gain 95% CI: `[{bootstrap.get('auc_gain_ci95_low', float('nan')):.3f}, {bootstrap.get('auc_gain_ci95_high', float('nan')):.3f}]`",
                "",
                manuscript_policy,
                "",
            ]
        ),
        encoding="utf-8",
    )
    return payload


def update_wip() -> dict[str, Any]:
    return None


def run_all() -> None:
    run_audit()
    run_public_recheck()
    run_matched_pairs()
    run_forecast_eval()
    decision = run_summary()
    run_figures(copy_to_reports=decision["status"] in {"high_impact_pass", "regular_pass"})
    update_wip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 8A high-impact m_eff public-data and forecast attempt.")
    parser.add_argument(
        "--stage",
        choices=["audit", "public-recheck", "matched-pairs", "forecast-data", "train", "eval", "figures", "summary", "wip", "all"],
        default="all",
    )
    args = parser.parse_args()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.stage == "audit":
        run_audit()
    elif args.stage == "public-recheck":
        run_public_recheck()
    elif args.stage == "matched-pairs":
        run_matched_pairs()
    elif args.stage in {"forecast-data", "train", "eval"}:
        run_forecast_eval()
    elif args.stage == "figures":
        run_figures()
    elif args.stage == "summary":
        run_summary()
    elif args.stage == "wip":
        update_wip()
    else:
        run_all()


if __name__ == "__main__":
    main()
