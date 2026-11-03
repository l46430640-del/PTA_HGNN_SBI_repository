from __future__ import annotations

import csv
import json
import math
import shutil
from pathlib import Path
from typing import Any, Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from .effective_basis_gain_audit_0522 import (
    EFFECTIVE_ARTIFACT,
    EFFECTIVE_TARGETS,
    EXTERNAL_ENRICHED,
    RAW_ARTIFACT,
    RAW_TARGETS,
    REPORT_IMAGE_DIR,
    ROOT,
    TARGET_LABELS,
    apply_style,
    draw_posterior_samples,
    ensure_enriched_datasets,
    write_json,
)


SOURCE_DIR = ROOT / "outputs" / "direction_and_basis_audit_0522"
OUTPUT_DIR = ROOT / "outputs" / "effective_basis_paired_bootstrap_0522"
CACHE_PATH = OUTPUT_DIR / "paired_metric_cache.npz"
BOOTSTRAP_SEED = 20260523
POSTERIOR_SAMPLE_COUNT = 256
BOOTSTRAP_REPLICATES = 20_000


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


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(to_jsonable(payload), indent=2, ensure_ascii=False), encoding="utf-8")


def covariance_arrays(samples: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    max_corr = np.zeros(samples.shape[0], dtype=float)
    log10_condition = np.zeros(samples.shape[0], dtype=float)
    for index, sample in enumerate(samples):
        cov = np.cov(sample, rowvar=False)
        evals = np.linalg.eigvalsh(cov + 1.0e-12 * np.eye(cov.shape[0]))
        condition = float(np.max(evals) / max(float(np.min(evals)), 1.0e-30))
        scale = np.sqrt(np.clip(np.diag(cov), 1.0e-30, None))
        corr = cov / np.outer(scale, scale)
        max_corr[index] = float(np.max(np.abs(corr[np.triu_indices_from(corr, k=1)])))
        log10_condition[index] = math.log10(max(condition, 1.0e-30))
    return max_corr, log10_condition


def posterior_arrays(truth: np.ndarray, samples: np.ndarray) -> dict[str, np.ndarray]:
    mean = np.mean(samples, axis=1)
    std = np.std(samples, axis=1)
    z = (truth - mean) / np.clip(std, 1.0e-12, None)
    lower90 = np.quantile(samples, 0.05, axis=1)
    upper90 = np.quantile(samples, 0.95, axis=1)
    hits90 = (truth >= lower90) & (truth <= upper90)
    cdf = np.mean(samples <= truth[:, None, :], axis=1)
    truth_std = np.std(truth, axis=0)
    truth_std = np.where(truth_std > 0.0, truth_std, 1.0)
    max_corr, log10_condition = covariance_arrays(samples)
    return {
        "truth": truth,
        "samples": samples,
        "mean": mean,
        "std": std,
        "z": z,
        "max_abs_z": np.max(np.abs(z), axis=1),
        "any_gt2": np.any(np.abs(z) > 2.0, axis=1).astype(float),
        "hits90": hits90.astype(float),
        "cdf": cdf,
        "abs_error_norm": np.abs(mean - truth) / truth_std,
        "max_corr": max_corr,
        "log10_condition": log10_condition,
    }


def neighbor_distance(normalized_truth: np.ndarray, k: int = 6) -> np.ndarray:
    diff = normalized_truth[:, None, :] - normalized_truth[None, :, :]
    distance = np.sqrt(np.sum(diff**2, axis=2))
    np.fill_diagonal(distance, np.inf)
    nearest = np.partition(distance, kth=min(k, distance.shape[1] - 1), axis=1)[:, :k]
    return np.median(nearest, axis=1)


def local_plane_arrays(arrays: dict[str, np.ndarray], names: tuple[str, ...]) -> list[dict[str, Any]]:
    truth = arrays["truth"]
    mean = arrays["mean"]
    std = arrays["std"]
    rows: list[dict[str, Any]] = []
    for first in range(len(names)):
        for second in range(first + 1, len(names)):
            pair_truth = truth[:, [first, second]]
            pair_mean = mean[:, [first, second]]
            pair_std = std[:, [first, second]]
            scale = np.std(pair_truth, axis=0)
            scale = np.where(scale > 0.0, scale, 1.0)
            norm_truth = pair_truth / scale
            norm_mean = pair_mean / scale
            norm_std = pair_std / scale
            distance = neighbor_distance(norm_truth)
            radius = np.sqrt(np.sum(norm_std**2, axis=1))
            bias = np.sqrt(np.sum((norm_mean - norm_truth) ** 2, axis=1))
            score = distance / np.maximum(radius, 1.0e-8)
            separated = ((score >= 1.5) & (bias <= 1.0)).astype(float)
            rows.append(
                {
                    "pair": [names[first], names[second]],
                    "score": score,
                    "separated": separated,
                    "median_score": float(np.median(score)),
                    "separated_fraction": float(np.mean(separated)),
                }
            )
    return rows


def load_or_build_metric_cache() -> dict[str, dict[str, np.ndarray]]:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if CACHE_PATH.exists():
        with np.load(CACHE_PATH, allow_pickle=False) as handle:
            return {
                "raw": {key.removeprefix("raw_"): handle[key] for key in handle.files if key.startswith("raw_")},
                "effective": {
                    key.removeprefix("effective_"): handle[key]
                    for key in handle.files
                    if key.startswith("effective_")
                },
            }

    ensure_enriched_datasets()
    np.random.seed(BOOTSTRAP_SEED)
    torch.manual_seed(BOOTSTRAP_SEED)
    raw_truth, raw_samples = draw_posterior_samples(
        RAW_ARTIFACT,
        EXTERNAL_ENRICHED,
        num_samples=POSTERIOR_SAMPLE_COUNT,
    )
    np.random.seed(BOOTSTRAP_SEED + 1)
    torch.manual_seed(BOOTSTRAP_SEED + 1)
    effective_truth, effective_samples = draw_posterior_samples(
        EFFECTIVE_ARTIFACT,
        EXTERNAL_ENRICHED,
        num_samples=POSTERIOR_SAMPLE_COUNT,
    )
    raw = posterior_arrays(raw_truth, raw_samples)
    effective = posterior_arrays(effective_truth, effective_samples)
    np.savez_compressed(
        CACHE_PATH,
        **{f"raw_{key}": value for key, value in raw.items()},
        **{f"effective_{key}": value for key, value in effective.items()},
    )
    return {"raw": raw, "effective": effective}


def stat_median(values: np.ndarray, indices: np.ndarray) -> np.ndarray:
    return np.median(values[indices], axis=1)


def stat_mean(values: np.ndarray, indices: np.ndarray) -> np.ndarray:
    return np.mean(values[indices], axis=1)


def stat_mean_abs_coverage_error(hits: np.ndarray, indices: np.ndarray) -> np.ndarray:
    coverage = np.mean(hits[indices], axis=1)
    return np.mean(np.abs(coverage - 0.9), axis=1)


def stat_mean_cdf_ks(cdf: np.ndarray, indices: np.ndarray) -> np.ndarray:
    rows = np.zeros(indices.shape[0], dtype=float)
    grid = (np.arange(indices.shape[1]) + 0.5) / indices.shape[1]
    for row, draw in enumerate(indices):
        target_ks = []
        for target in range(cdf.shape[1]):
            sorted_cdf = np.sort(cdf[draw, target])
            target_ks.append(float(np.max(np.abs(sorted_cdf - grid))))
        rows[row] = float(np.mean(target_ks))
    return rows


def summarize_metric(
    *,
    metric_id: str,
    label: str,
    group: str,
    orientation: str,
    raw_full: float,
    effective_full: float,
    raw_boot: np.ndarray,
    effective_boot: np.ndarray,
    manuscript_candidate: bool,
    note: str,
) -> dict[str, Any]:
    raw_minus_effective = raw_boot - effective_boot
    if orientation == "lower_is_better":
        effective_win = raw_minus_effective
    elif orientation == "higher_is_better":
        effective_win = effective_boot - raw_boot
    else:
        raise ValueError(f"Unknown metric orientation: {orientation}")
    win_probability = float(np.mean(effective_win > 0.0))
    ci95 = np.quantile(effective_win, [0.025, 0.975])
    ci80 = np.quantile(effective_win, [0.10, 0.90])
    raw_minus_ci95 = np.quantile(raw_minus_effective, [0.025, 0.975])
    point_win = (raw_full - effective_full) if orientation == "lower_is_better" else (effective_full - raw_full)
    if point_win > 0.0 and ci95[0] > 0.0 and win_probability >= 0.975:
        decision = "strong_win"
    elif point_win > 0.0 and (ci80[0] > 0.0 or win_probability >= 0.90):
        decision = "moderate_win"
    elif point_win < 0.0 and (ci95[1] < 0.0 or win_probability <= 0.10):
        decision = "loss"
    else:
        decision = "tie"
    return {
        "metric_id": metric_id,
        "label": label,
        "group": group,
        "orientation": orientation,
        "raw_full": float(raw_full),
        "effective_full": float(effective_full),
        "raw_minus_effective_full": float(raw_full - effective_full),
        "effective_win_full": float(point_win),
        "effective_win_ci80": [float(ci80[0]), float(ci80[1])],
        "effective_win_ci95": [float(ci95[0]), float(ci95[1])],
        "raw_minus_effective_ci95": [float(raw_minus_ci95[0]), float(raw_minus_ci95[1])],
        "p_effective_win": win_probability,
        "decision": decision,
        "manuscript_candidate": manuscript_candidate,
        "selected_for_manuscript_figure": bool(manuscript_candidate and decision in {"strong_win", "moderate_win"}),
        "note": note,
    }


def add_metric_from_values(
    rows: list[dict[str, Any]],
    *,
    metric_id: str,
    label: str,
    group: str,
    orientation: str,
    raw_values: np.ndarray,
    effective_values: np.ndarray,
    indices: np.ndarray,
    statistic: Callable[[np.ndarray, np.ndarray], np.ndarray],
    full_statistic: Callable[[np.ndarray], float],
    manuscript_candidate: bool,
    note: str,
) -> None:
    rows.append(
        summarize_metric(
            metric_id=metric_id,
            label=label,
            group=group,
            orientation=orientation,
            raw_full=full_statistic(raw_values),
            effective_full=full_statistic(effective_values),
            raw_boot=statistic(raw_values, indices),
            effective_boot=statistic(effective_values, indices),
            manuscript_candidate=manuscript_candidate,
            note=note,
        )
    )


def bootstrap_metrics(cache: dict[str, dict[str, np.ndarray]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    raw = cache["raw"]
    effective = cache["effective"]
    n = int(raw["truth"].shape[0])
    if effective["truth"].shape[0] != n:
        raise ValueError(f"Raw/effective external sample counts differ: {n} vs {effective['truth'].shape[0]}")
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    indices = rng.integers(0, n, size=(BOOTSTRAP_REPLICATES, n), endpoint=False)

    rows: list[dict[str, Any]] = []
    add_metric_from_values(
        rows,
        metric_id="median_max_posterior_correlation",
        label="median max posterior correlation",
        group="primary_geometry",
        orientation="lower_is_better",
        raw_values=raw["max_corr"],
        effective_values=effective["max_corr"],
        indices=indices,
        statistic=stat_median,
        full_statistic=lambda values: float(np.median(values)),
        manuscript_candidate=True,
        note="Primary geometry diagnostic.",
    )
    add_metric_from_values(
        rows,
        metric_id="median_log10_covariance_condition",
        label=r"median $\log_{10}$ covariance condition",
        group="primary_geometry",
        orientation="lower_is_better",
        raw_values=raw["log10_condition"],
        effective_values=effective["log10_condition"],
        indices=indices,
        statistic=stat_median,
        full_statistic=lambda values: float(np.median(values)),
        manuscript_candidate=True,
        note="Primary geometry diagnostic; log scaling avoids extreme condition-number leverage.",
    )
    add_metric_from_values(
        rows,
        metric_id="median_max_abs_z",
        label=r"median max $|z|$",
        group="secondary_calibration",
        orientation="lower_is_better",
        raw_values=raw["max_abs_z"],
        effective_values=effective["max_abs_z"],
        indices=indices,
        statistic=stat_median,
        full_statistic=lambda values: float(np.median(values)),
        manuscript_candidate=True,
        note="Secondary aggregate calibration diagnostic.",
    )
    add_metric_from_values(
        rows,
        metric_id="any_target_gt2_fraction",
        label=r"any target $|z|>2$",
        group="secondary_calibration",
        orientation="lower_is_better",
        raw_values=raw["any_gt2"],
        effective_values=effective["any_gt2"],
        indices=indices,
        statistic=stat_mean,
        full_statistic=lambda values: float(np.mean(values)),
        manuscript_candidate=True,
        note="Secondary aggregate tail-calibration diagnostic.",
    )
    rows.append(
        summarize_metric(
            metric_id="mean_abs_coverage90_error",
            label="mean 90% coverage error",
            group="secondary_calibration",
            orientation="lower_is_better",
            raw_full=float(np.mean(np.abs(np.mean(raw["hits90"], axis=0) - 0.9))),
            effective_full=float(np.mean(np.abs(np.mean(effective["hits90"], axis=0) - 0.9))),
            raw_boot=stat_mean_abs_coverage_error(raw["hits90"], indices),
            effective_boot=stat_mean_abs_coverage_error(effective["hits90"], indices),
            manuscript_candidate=True,
            note="Secondary coverage calibration diagnostic.",
        )
    )
    rows.append(
        summarize_metric(
            metric_id="mean_cdf_at_truth_ks",
            label="mean CDF-at-truth KS",
            group="diagnostic_only",
            orientation="lower_is_better",
            raw_full=float(stat_mean_cdf_ks(raw["cdf"], np.arange(n)[None, :])[0]),
            effective_full=float(stat_mean_cdf_ks(effective["cdf"], np.arange(n)[None, :])[0]),
            raw_boot=stat_mean_cdf_ks(raw["cdf"], indices),
            effective_boot=stat_mean_cdf_ks(effective["cdf"], indices),
            manuscript_candidate=False,
            note="Diagnostic-only posterior calibration shape metric.",
        )
    )
    for target_index, (raw_name, effective_name) in enumerate(zip(RAW_TARGETS, EFFECTIVE_TARGETS)):
        add_metric_from_values(
            rows,
            metric_id=f"target{target_index + 1}_nmae",
            label=f"NMAE slot {target_index + 1}",
            group="diagnostic_only",
            orientation="lower_is_better",
            raw_values=raw["abs_error_norm"][:, target_index],
            effective_values=effective["abs_error_norm"][:, target_index],
            indices=indices,
            statistic=stat_mean,
            full_statistic=lambda values: float(np.mean(values)),
            manuscript_candidate=False,
            note=f"Diagnostic-only slot comparison: raw {raw_name} vs effective {effective_name}.",
        )

    raw_planes = local_plane_arrays(raw, RAW_TARGETS)
    effective_planes = local_plane_arrays(effective, EFFECTIVE_TARGETS)
    raw_best = max(raw_planes, key=lambda row: row["separated_fraction"])
    effective_best = max(effective_planes, key=lambda row: row["separated_fraction"])
    rows.append(
        summarize_metric(
            metric_id="best_plane_separated_fraction",
            label="best-plane separated fraction",
            group="diagnostic_only",
            orientation="higher_is_better",
            raw_full=float(raw_best["separated_fraction"]),
            effective_full=float(effective_best["separated_fraction"]),
            raw_boot=stat_mean(raw_best["separated"], indices),
            effective_boot=stat_mean(effective_best["separated"], indices),
            manuscript_candidate=False,
            note=(
                "Diagnostic-only local separation metric; raw plane "
                + "-".join(raw_best["pair"])
                + " vs effective plane "
                + "-".join(effective_best["pair"])
                + "."
            ),
        )
    )

    metadata = {
        "n": n,
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "seed": BOOTSTRAP_SEED,
        "posterior_sample_count": POSTERIOR_SAMPLE_COUNT,
        "raw_targets": RAW_TARGETS,
        "effective_targets": EFFECTIVE_TARGETS,
        "raw_best_plane": raw_best["pair"],
        "effective_best_plane": effective_best["pair"],
    }
    return rows, metadata


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = [
        "metric_id",
        "label",
        "group",
        "orientation",
        "raw_full",
        "effective_full",
        "raw_minus_effective_full",
        "effective_win_full",
        "effective_win_ci80",
        "effective_win_ci95",
        "raw_minus_effective_ci95",
        "p_effective_win",
        "decision",
        "manuscript_candidate",
        "selected_for_manuscript_figure",
        "note",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: json.dumps(row[field]) if isinstance(row[field], list) else row[field] for field in fieldnames})


def selection_decision(rows: list[dict[str, Any]], metadata: dict[str, Any]) -> dict[str, Any]:
    primary = [row for row in rows if row["group"] == "primary_geometry"]
    selected = [row for row in rows if row["selected_for_manuscript_figure"]]
    primary_losses = [row for row in primary if row["decision"] == "loss"]
    primary_strong = [row for row in primary if row["decision"] == "strong_win"]
    primary_moderate = [row for row in primary if row["decision"] == "moderate_win"]
    if primary_losses:
        manuscript_reading = "downgrade_to_direction_stability_only"
    elif len(primary_strong) == len(primary):
        manuscript_reading = "statistically_supported_fixed_dimension_geometry_gain"
    elif primary_strong and primary_moderate:
        manuscript_reading = "clearest_fixed_dimension_gain_is_posterior_conditioning"
    elif primary_strong:
        manuscript_reading = "geometry_gain_supported_for_selected_primary_metric"
    else:
        manuscript_reading = "no_strong_geometry_gain"
    return {
        "metadata": metadata,
        "decision_rules": {
            "strong_win": "effective-win 95% CI excludes zero and P(win)>=0.975",
            "moderate_win": "point effective win with 80% CI excluding zero or P(win)>=0.90",
            "tie": "not selected for manuscript evidence",
            "loss": "not used to support the effective-basis claim",
        },
        "manuscript_reading": manuscript_reading,
        "selected_metric_ids": [row["metric_id"] for row in selected],
        "primary_geometry_decisions": {row["metric_id"]: row["decision"] for row in primary},
        "all_metric_decisions": {row["metric_id"]: row["decision"] for row in rows},
        "excluded_losses": [row["metric_id"] for row in rows if row["decision"] == "loss"],
        "excluded_ties": [row["metric_id"] for row in rows if row["decision"] == "tie"],
    }


def metric_gain_text(row: dict[str, Any]) -> str:
    point = row["effective_win_full"]
    lo, hi = row["effective_win_ci95"]
    if row["metric_id"] == "median_log10_covariance_condition":
        return rf"$\Delta={point:.2f}$ dex [{lo:.2f},{hi:.2f}]"
    if "fraction" in row["metric_id"] or "coverage" in row["metric_id"]:
        return rf"$\Delta={point:.3f}$ [{lo:.3f},{hi:.3f}]"
    return rf"$\Delta={point:.3f}$ [{lo:.3f},{hi:.3f}]"


def plot_selected_wins(rows: list[dict[str, Any]], decision: dict[str, Any]) -> dict[str, str]:
    apply_style()
    selected = [
        row
        for row in rows
        if row["selected_for_manuscript_figure"] and row["group"] in {"primary_geometry", "secondary_calibration"}
    ]
    if not selected:
        selected = [row for row in rows if row["group"] == "primary_geometry"]
    selected = sorted(selected, key=lambda row: (row["group"] != "primary_geometry", row["p_effective_win"]))

    short_labels = {
        "median_max_posterior_correlation": "posterior correlation",
        "median_log10_covariance_condition": r"$\log_{10}$ condition",
        "any_target_gt2_fraction": r"tail fraction, $|z|>2$",
        "mean_abs_coverage90_error": "90% coverage error",
    }
    height = max(1.85, 0.34 * len(selected) + 0.85)
    fig, ax = plt.subplots(figsize=(6.8, height))
    y = np.arange(len(selected))
    probabilities = [row["p_effective_win"] for row in selected]
    colors = ["#0072B2" if row["decision"] == "strong_win" else "#009E73" for row in selected]
    ax.hlines(y, 0.86, probabilities, color=colors, lw=2.1, alpha=0.75)
    ax.scatter(probabilities, y, s=28, color=colors, edgecolor="white", linewidth=0.5, zorder=3)
    ax.axvline(0.90, color="#B8BEC8", lw=0.8, ls="--")
    ax.axvline(0.975, color="#596170", lw=0.8, ls=":")
    ax.set_xlim(0.86, 1.006)
    ax.set_yticks(y)
    ax.set_yticklabels([short_labels.get(row["metric_id"], row["label"]) for row in selected])
    ax.set_xlabel(r"$P(\mathrm{effective\ basis\ wins})$")
    ax.set_title("Selected paired-bootstrap gains", loc="left", fontweight="bold", pad=3)
    ax.grid(axis="x", alpha=0.65)
    for ypos, row in zip(y, selected):
        status = "strong" if row["decision"] == "strong_win" else "moderate"
        ax.text(
            1.008,
            ypos,
            rf"{status}; {metric_gain_text(row)}",
            va="center",
            ha="left",
            fontsize=6.4,
            color="#151515",
            clip_on=False,
        )
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.subplots_adjust(left=0.24, right=0.70, top=0.82, bottom=0.20)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    pdf = OUTPUT_DIR / "figure_selected_effective_wins_0522.pdf"
    png = OUTPUT_DIR / "figure_selected_effective_wins_0522.png"
    fig.savefig(pdf)
    fig.savefig(png, dpi=600)
    plt.close(fig)
    REPORT_IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    report_pdf = REPORT_IMAGE_DIR / pdf.name
    report_png = REPORT_IMAGE_DIR / png.name
    shutil.copyfile(pdf, report_pdf)
    shutil.copyfile(png, report_png)
    return {
        "pdf": str(pdf),
        "png": str(png),
        "report_pdf": str(report_pdf),
        "report_png": str(report_png),
        "manuscript_reading": decision["manuscript_reading"],
    }


def main() -> None:
    if not RAW_ARTIFACT.exists() or not EFFECTIVE_ARTIFACT.exists():
        raise FileNotFoundError("Direct raw/effective posterior artifacts are required before paired bootstrap.")
    cache = load_or_build_metric_cache()
    rows, metadata = bootstrap_metrics(cache)
    decision = selection_decision(rows, metadata)
    figure_manifest = plot_selected_wins(rows, decision)
    payload = {"metadata": metadata, "metrics": rows, "selection": decision, "figure_manifest": figure_manifest}
    save_json(OUTPUT_DIR / "paired_bootstrap_results.json", payload)
    save_json(OUTPUT_DIR / "metric_selection_decision.json", decision)
    write_csv(OUTPUT_DIR / "paired_bootstrap_results.csv", rows)
    save_json(OUTPUT_DIR / "figure_manifest.json", figure_manifest)
    print(json.dumps(to_jsonable({"selection": decision, "figure": figure_manifest}), indent=2))


if __name__ == "__main__":
    main()
