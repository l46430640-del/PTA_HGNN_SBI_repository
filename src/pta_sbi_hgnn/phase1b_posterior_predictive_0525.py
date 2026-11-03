from __future__ import annotations

import csv
import hashlib
import json
import math
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = ROOT / "outputs" / "phase1b_posterior_predictive_0525"
REPORT_IMAGE_DIR = ROOT / "reports" / "image"

ADAPTED_TRAIN_PATH = (
    ROOT / "outputs" / "direction_and_basis_audit_0522" / "datasets" / "train_enriched" / "adapted_benchmark_dataset.npz"
)
ADAPTED_EXTERNAL_PATH = (
    ROOT / "outputs" / "direction_and_basis_audit_0522" / "datasets" / "external_enriched" / "adapted_benchmark_dataset.npz"
)
DIRECT_EFFECTIVE_RESULTS_PATH = (
    ROOT / "outputs" / "direction_and_basis_audit_0522" / "effective3d_direct" / "effective3d_posterior_results.json"
)
DIRECT_EFFECTIVE_ARTIFACT_PATH = (
    ROOT
    / "outputs"
    / "direction_and_basis_audit_0522"
    / "effective3d_direct"
    / "effective3d_direct_posterior_artifact.pt"
)
TARGET_CONTEXT_PATH = ROOT / "outputs" / "direction_and_basis_audit_0522" / "target_context.json"
PHASE1A_LINEAR_PATH = ROOT / "outputs" / "phase1_benchmark_validation_0522" / "summary_predictive_check_results.json"
PHASE1A_CALIBRATION_PATH = ROOT / "outputs" / "phase1_benchmark_validation_0522" / "posterior_calibration_results.json"

TARGETS = ("beta", "phi_eff", "m_eff")
TARGET_LABELS = {
    "beta": r"$\beta$",
    "phi_eff": r"$\phi_{\rm eff}$",
    "m_eff": r"$m_{\rm eff}$",
}
TARGET_COLORS = {"beta": "#0072B2", "phi_eff": "#D55E00", "m_eff": "#009E73"}
INK = "#151515"
MUTED = "#596170"
GRID = "#E8EBF0"
MASS_PIVOT_MSUN = 1.0e10


@dataclass(frozen=True)
class TargetContext:
    beta_mean: float
    beta_std: float
    phi_mean: float
    phi_std: float
    logm_mean: float
    logm_std: float
    phi_eff_phi_weight: float
    phi_eff_beta_weight: float
    m_eff_phi_weight: float
    m_eff_logm_weight: float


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


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as handle:
        return {key: handle[key] for key in handle.files}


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


def save_figure(fig: plt.Figure, stem: str) -> dict[str, str]:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    paths = {"pdf": OUTPUT_DIR / f"{stem}.pdf", "png": OUTPUT_DIR / f"{stem}.png"}
    fig.savefig(paths["pdf"], bbox_inches="tight", facecolor="white")
    fig.savefig(paths["png"], bbox_inches="tight", facecolor="white", dpi=600)
    plt.close(fig)
    copied: dict[str, str] = {}
    for suffix, source in paths.items():
        target = REPORT_IMAGE_DIR / f"{stem}.{suffix}"
        shutil.copyfile(source, target)
        copied[suffix] = str(target)
    return {"output_pdf": str(paths["pdf"]), "output_png": str(paths["png"]), **{f"report_{k}": v for k, v in copied.items()}}


def sha256_manifest(path: Path) -> dict[str, Any]:
    item: dict[str, Any] = {"path": str(path), "exists": path.exists()}
    if not path.exists():
        return item
    stat = path.stat()
    item.update({"size_bytes": int(stat.st_size), "mtime_ns": int(stat.st_mtime_ns)})
    if stat.st_size <= 128 * 1024 * 1024:
        item.update({"hash_mode": "full_sha256", "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        return item
    h = hashlib.sha256()
    with path.open("rb") as handle:
        head = handle.read(8 * 1024 * 1024)
        handle.seek(max(stat.st_size - 8 * 1024 * 1024, 0))
        tail = handle.read(8 * 1024 * 1024)
    h.update(head)
    h.update(tail)
    item.update({"hash_mode": "head_tail_8MiB_sha256", "sha256": h.hexdigest()})
    return item


def load_target_context(path: Path = TARGET_CONTEXT_PATH) -> TargetContext:
    payload = load_json(path)
    return TargetContext(
        beta_mean=float(payload["beta_mean"]),
        beta_std=float(payload["beta_std"]),
        phi_mean=float(payload["phi_star_mean"]),
        phi_std=float(payload["phi_star_std"]),
        logm_mean=float(payload["ell_M_mean"]),
        logm_std=float(payload["ell_M_std"]),
        phi_eff_phi_weight=float(payload["phi_eff_weights"]["phi_star"]),
        phi_eff_beta_weight=float(payload["phi_eff_weights"]["beta"]),
        m_eff_phi_weight=float(payload["m_eff_weights"]["phi_star"]),
        m_eff_logm_weight=float(payload["m_eff_weights"]["ell_M"]),
    )


def effective_targets_from_core(core: np.ndarray, names: np.ndarray, context: TargetContext) -> np.ndarray:
    lookup = {str(name): i for i, name in enumerate(names.tolist())}
    beta = core[:, lookup["beta"]]
    phi = core[:, lookup["phi_star"]]
    ell_m = np.log10(np.clip(core[:, lookup["M_BH_max"]] / MASS_PIVOT_MSUN, 1.0e-30, None))
    z_beta = (beta - context.beta_mean) / context.beta_std
    z_phi = (phi - context.phi_mean) / context.phi_std
    z_logm = (ell_m - context.logm_mean) / context.logm_std
    phi_eff = context.phi_eff_phi_weight * z_phi + context.phi_eff_beta_weight * z_beta
    m_eff = context.m_eff_phi_weight * z_phi + context.m_eff_logm_weight * z_logm
    return np.column_stack([beta, phi_eff, m_eff])


def summary_handles(arrays: dict[str, np.ndarray]) -> tuple[np.ndarray, list[str]]:
    fg_h2 = np.asarray(arrays["split_foreground_power_total"], dtype=float)
    bg_h2 = np.asarray(arrays["split_background_power_total"], dtype=float)
    fg_h4 = np.asarray(arrays["split_foreground_fourth_total"], dtype=float)
    total_h2_freq = fg_h2 + bg_h2
    total_h2 = np.sum(total_h2_freq, axis=1)
    total_h4 = np.sum(fg_h4, axis=1)
    cross = np.asarray(arrays["total_cross_power_pairs"], dtype=float)
    angular = np.asarray(arrays["angular_pair_features"], dtype=float).reshape(total_h2.shape[0], -1)
    contrast = np.asarray(arrays["anisotropy_contrast_per_frequency"], dtype=float)
    residual_rms = np.asarray(arrays["total_residual_rms_per_pulsar"], dtype=float)
    handles = np.column_stack(
        [
            np.log10(np.maximum(total_h2, 1.0e-300)),
            np.log10(np.maximum(total_h4, 1.0e-300)),
            np.log10(np.maximum(total_h2**2 / np.maximum(total_h4, 1.0e-300), 1.0e-300)),
            np.sum(fg_h2, axis=1) / np.maximum(total_h2, 1.0e-300),
            total_h2_freq[:, -1] / np.maximum(total_h2, 1.0e-300),
            np.mean(cross, axis=1),
            np.sqrt(np.mean(np.square(cross), axis=1)),
            np.mean(contrast, axis=1),
            np.sqrt(np.mean(np.square(angular), axis=1)),
            np.mean(residual_rms, axis=1),
        ]
    )
    labels = [
        "log10_total_H2",
        "log10_foreground_H4",
        "log10_Neff_proxy",
        "foreground_power_fraction",
        "high_frequency_power_fraction",
        "cross_power_mean",
        "cross_power_rms",
        "anisotropy_contrast_mean",
        "angular_pair_rms",
        "residual_rms_mean",
    ]
    return handles, labels


def standardize_with_reference(values: np.ndarray, reference: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = np.mean(reference, axis=0)
    scale = np.std(reference, axis=0)
    scale = np.where(scale > 0.0, scale, 1.0)
    return (values - mean) / scale, mean, scale


def normal_cdf(x: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.vectorize(math.erf)(x / math.sqrt(2.0)))


def central_coverage_from_cdf(cdf: np.ndarray, nominal: float) -> float:
    low = (1.0 - nominal) / 2.0
    high = (1.0 + nominal) / 2.0
    return float(np.mean((cdf >= low) & (cdf <= high)))


def knn_predict_summary_z(
    train_theta_z: np.ndarray,
    train_summary_z: np.ndarray,
    query_theta_z: np.ndarray,
    *,
    k: int = 64,
    chunk_size: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    n_query = query_theta_z.shape[0]
    n_summary = train_summary_z.shape[1]
    means = np.empty((n_query, n_summary), dtype=np.float64)
    variances = np.empty((n_query, n_summary), dtype=np.float64)
    train_theta = np.ascontiguousarray(train_theta_z, dtype=np.float64)
    train_summary = np.ascontiguousarray(train_summary_z, dtype=np.float64)
    for start in range(0, n_query, chunk_size):
        stop = min(start + chunk_size, n_query)
        query = np.ascontiguousarray(query_theta_z[start:stop], dtype=np.float64)
        diff = query[:, None, :] - train_theta[None, :, :]
        d2 = np.einsum("qnd,qnd->qn", diff, diff, optimize=True)
        idx = np.argpartition(d2, kth=k - 1, axis=1)[:, :k]
        local_d2 = np.take_along_axis(d2, idx, axis=1)
        neigh = train_summary[idx]
        weights = 1.0 / (local_d2 + 1.0e-6)
        weights /= np.sum(weights, axis=1, keepdims=True)
        mean = np.einsum("qk,qks->qs", weights, neigh, optimize=True)
        second = np.einsum("qk,qks->qs", weights, neigh * neigh, optimize=True)
        means[start:stop] = mean
        variances[start:stop] = np.maximum(second - mean * mean, 1.0e-6)
    return means, variances


def solve_emulator_floor(raw_residual: np.ndarray, variance: np.ndarray) -> np.ndarray:
    floors = np.zeros(raw_residual.shape[1], dtype=float)
    for j in range(raw_residual.shape[1]):
        raw = raw_residual[:, j]
        var = np.maximum(variance[:, j], 1.0e-8)
        if float(np.mean((raw * raw) / var)) <= 1.0:
            continue
        lo = 0.0
        hi = max(float(np.std(raw)) * 4.0, 1.0)
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            scale = float(np.mean((raw * raw) / (var + mid * mid)))
            if scale > 1.0:
                lo = mid
            else:
                hi = mid
        floors[j] = hi
    return floors


def cdf_ks_uniform(values: np.ndarray) -> float:
    sorted_values = np.sort(values)
    expected = (np.arange(sorted_values.size) + 0.5) / sorted_values.size
    return float(np.max(np.abs(sorted_values - expected)))


def asset_manifest() -> dict[str, Any]:
    assets = {
        "adapted_train_summary_dataset": ADAPTED_TRAIN_PATH,
        "adapted_external_summary_dataset": ADAPTED_EXTERNAL_PATH,
        "direct_effective_posterior_results": DIRECT_EFFECTIVE_RESULTS_PATH,
        "direct_effective_posterior_artifact": DIRECT_EFFECTIVE_ARTIFACT_PATH,
        "target_context": TARGET_CONTEXT_PATH,
        "phase1a_linear_summary_check": PHASE1A_LINEAR_PATH,
        "phase1a_posterior_calibration": PHASE1A_CALIBRATION_PATH,
    }
    manifest = {name: sha256_manifest(path) for name, path in assets.items()}
    posterior = load_json(DIRECT_EFFECTIVE_RESULTS_PATH)
    manifest["posterior_target_names"] = list(posterior["target_names"])
    manifest["target_set_passes_gate"] = list(posterior["target_names"]) == list(TARGETS)
    with np.load(ADAPTED_TRAIN_PATH, allow_pickle=False) as train, np.load(ADAPTED_EXTERNAL_PATH, allow_pickle=False) as external:
        manifest["dataset_shapes"] = {
            "train_core_parameters": list(train["core_parameters"].shape),
            "external_core_parameters": list(external["core_parameters"].shape),
        }
    return {"status": "complete", "assets": manifest}


def nonlinear_summary_predictive_check() -> dict[str, Any]:
    rng = np.random.default_rng(20260525)
    context = load_target_context()
    train = load_npz(ADAPTED_TRAIN_PATH)
    external = load_npz(ADAPTED_EXTERNAL_PATH)

    train_theta = effective_targets_from_core(train["core_parameters"], train["core_parameter_names"], context)
    train_summary, labels = summary_handles(train)
    external_summary, _ = summary_handles(external)

    train_theta_z, theta_mean, theta_scale = standardize_with_reference(train_theta, train_theta)
    train_summary_z, summary_mean, summary_scale = standardize_with_reference(train_summary, train_summary)
    external_summary_z = (external_summary - summary_mean) / summary_scale

    perm = rng.permutation(train_theta_z.shape[0])
    cal_size = min(2048, max(512, train_theta_z.shape[0] // 8))
    cal_idx = perm[:cal_size]
    ref_idx = perm[cal_size:]
    cal_mean, cal_var = knn_predict_summary_z(train_theta_z[ref_idx], train_summary_z[ref_idx], train_theta_z[cal_idx], k=64)
    cal_raw = train_summary_z[cal_idx] - cal_mean
    emulator_floor = solve_emulator_floor(cal_raw, cal_var)
    cal_residual_z = cal_raw / np.sqrt(cal_var + emulator_floor[None, :] ** 2)

    posterior = load_json(DIRECT_EFFECTIVE_RESULTS_PATH)["posterior_examples"]
    mean = np.asarray(posterior["posterior_mean"], dtype=float)
    std = np.asarray(posterior["posterior_std"], dtype=float)
    n_object = mean.shape[0]
    n_draws = 192
    draws = rng.normal(loc=mean[:, None, :], scale=np.maximum(std[:, None, :], 1.0e-12), size=(n_object, n_draws, mean.shape[1]))
    query_theta_z = ((draws.reshape(-1, mean.shape[1])) - theta_mean) / theta_scale
    draw_mean, draw_var = knn_predict_summary_z(train_theta_z, train_summary_z, query_theta_z, k=64)
    draw_mean = draw_mean.reshape(n_object, n_draws, -1)
    draw_var = draw_var.reshape(n_object, n_draws, -1)

    pred_mean = np.mean(draw_mean, axis=1)
    pred_second = np.mean(draw_var + draw_mean * draw_mean, axis=1)
    pred_var = np.maximum(pred_second - pred_mean * pred_mean + emulator_floor[None, :] ** 2, 1.0e-6)
    residual_z = (external_summary_z - pred_mean) / np.sqrt(pred_var)
    cdf = normal_cdf(residual_z)

    linear = load_json(PHASE1A_LINEAR_PATH)
    linear_rows = {row["summary"]: row for row in linear["rows"]}
    rows: list[dict[str, Any]] = []
    for i, label in enumerate(labels):
        median_abs_z = float(np.median(np.abs(residual_z[:, i])))
        fraction_lt2 = float(np.mean(np.abs(residual_z[:, i]) < 2.0))
        linear_row = linear_rows[label]
        rows.append(
            {
                "summary": label,
                "linear_median_abs_z": float(linear_row["median_abs_z"]),
                "knn_median_abs_z": median_abs_z,
                "delta_median_abs_z_linear_minus_knn": float(linear_row["median_abs_z"] - median_abs_z),
                "linear_fraction_abs_z_lt2": float(linear_row["fraction_abs_z_lt2"]),
                "knn_fraction_abs_z_lt2": fraction_lt2,
                "delta_fraction_abs_z_lt2_knn_minus_linear": float(fraction_lt2 - linear_row["fraction_abs_z_lt2"]),
                "mean_abs_z": float(np.mean(np.abs(residual_z[:, i]))),
                "fraction_abs_z_lt1": float(np.mean(np.abs(residual_z[:, i]) < 1.0)),
                "cdf_ks_uniform": cdf_ks_uniform(cdf[:, i]),
                "heldout_emulator_median_abs_z": float(np.median(np.abs(cal_residual_z[:, i]))),
                "heldout_emulator_fraction_abs_z_lt2": float(np.mean(np.abs(cal_residual_z[:, i]) < 2.0)),
                "emulator_floor_z_units": float(emulator_floor[i]),
            }
        )

    global_median_abs_z = float(np.median(np.abs(residual_z)))
    global_fraction_lt2 = float(np.mean(np.abs(residual_z) < 2.0))
    median_improvement = float(linear["global_median_abs_z"] - global_median_abs_z)
    fraction_improvement = float(global_fraction_lt2 - linear["global_fraction_abs_z_lt2"])
    if global_median_abs_z <= 1.5 and global_fraction_lt2 >= 0.80:
        status = "pass"
    elif median_improvement >= 0.15 or fraction_improvement >= 0.10:
        status = "qualified_improved"
    else:
        status = "qualified_unrepaired"

    return {
        "status": status,
        "diagnostic_kind": "knn_summary_space_posterior_predictive",
        "status_rule": "pass if global median |z| <= 1.5 and global fraction |z|<2 >= 0.80; qualified_improved if nonlinear kNN improves median |z| by >=0.15 or fraction |z|<2 by >=0.10",
        "n": int(n_object),
        "n_draws_per_object": int(n_draws),
        "knn_k": 64,
        "heldout_emulator_calibration_size": int(cal_size),
        "posterior_sample_approximation": "diagonal Gaussian approximation from saved posterior mean/std; no posterior retraining or truth-error calibration",
        "summary_labels": labels,
        "global_median_abs_z": global_median_abs_z,
        "global_fraction_abs_z_lt2": global_fraction_lt2,
        "linear_global_median_abs_z": float(linear["global_median_abs_z"]),
        "linear_global_fraction_abs_z_lt2": float(linear["global_fraction_abs_z_lt2"]),
        "global_delta_median_abs_z_linear_minus_knn": median_improvement,
        "global_delta_fraction_abs_z_lt2_knn_minus_linear": fraction_improvement,
        "median_sample_radius": float(np.median(np.sqrt(np.mean(residual_z * residual_z, axis=1)))),
        "p84_sample_radius": float(np.quantile(np.sqrt(np.mean(residual_z * residual_z, axis=1)), 0.84)),
        "rows": rows,
        "source_files": {
            "train": str(ADAPTED_TRAIN_PATH),
            "external": str(ADAPTED_EXTERNAL_PATH),
            "posterior": str(DIRECT_EFFECTIVE_RESULTS_PATH),
            "phase1a_linear": str(PHASE1A_LINEAR_PATH),
        },
    }


def write_predictive_csv(result: dict[str, Any]) -> None:
    path = OUTPUT_DIR / "nonlinear_summary_predictive_check_results.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(result["rows"][0].keys()))
        writer.writeheader()
        writer.writerows(result["rows"])


def beta_calibration_depth_audit() -> dict[str, Any]:
    posterior = load_json(DIRECT_EFFECTIVE_RESULTS_PATH)["posterior_examples"]
    truth = np.asarray(posterior["truth"], dtype=float)
    mean = np.asarray(posterior["posterior_mean"], dtype=float)
    std = np.asarray(posterior["posterior_std"], dtype=float)
    cdf = np.asarray(posterior["posterior_cdf_at_truth"], dtype=float)
    z = (truth - mean) / np.maximum(std, 1.0e-30)
    nominals = (0.50, 0.68, 0.80, 0.90, 0.95)
    rows = []
    for i, target in enumerate(TARGETS):
        curve = []
        for nominal in nominals:
            empirical = central_coverage_from_cdf(cdf[:, i], nominal)
            sigma_nominal = math.sqrt(nominal * (1.0 - nominal) / truth.shape[0])
            curve.append(
                {
                    "nominal": nominal,
                    "empirical": empirical,
                    "sigma_to_nominal": sigma_nominal,
                    "delta_in_nominal_sigma": (empirical - nominal) / sigma_nominal,
                }
            )
        coverage90 = next(item["empirical"] for item in curve if item["nominal"] == 0.90)
        sigma90 = next(item["sigma_to_nominal"] for item in curve if item["nominal"] == 0.90)
        z_std = float(np.std(z[:, i]))
        if coverage90 < 0.90 - 2.0 * sigma90:
            status = "undercovered"
        elif coverage90 > 0.90 + 2.0 * sigma90 and z_std < 1.0:
            status = "conservative"
        elif abs(coverage90 - 0.90) <= 2.0 * sigma90:
            status = "calibrated_at_90"
        else:
            status = "qualified"
        rows.append(
            {
                "target": target,
                "n": int(truth.shape[0]),
                "status": status,
                "cdf_mean": float(np.mean(cdf[:, i])),
                "cdf_std": float(np.std(cdf[:, i])),
                "cdf_ks_uniform": cdf_ks_uniform(cdf[:, i]),
                "z_mean": float(np.mean(z[:, i])),
                "z_std": z_std,
                "fraction_abs_z_gt2": float(np.mean(np.abs(z[:, i]) > 2.0)),
                "coverage90": coverage90,
                "coverage90_sigma_to_nominal": sigma90,
                "coverage90_delta_in_nominal_sigma": (coverage90 - 0.90) / sigma90,
                "diagnostic_width_multiplier_to_unit_zstd": z_std,
                "current_width_over_unit_z_width": float(1.0 / max(z_std, 1.0e-30)),
                "median_posterior_width": float(np.median(std[:, i])),
                "truth_std": float(np.std(truth[:, i])),
                "coverage_curve": curve,
            }
        )
    if any(row["status"] == "undercovered" for row in rows):
        overall = "qualified_undercoverage"
    elif rows[0]["status"] == "conservative":
        overall = "beta_conservative"
    else:
        overall = "calibration_depth_recorded"
    return {
        "status": overall,
        "diagnostic_kind": "posterior_calibration_depth",
        "status_rule": "undercoverage if empirical C90 is below nominal by more than 2 binomial sigma; conservative if above nominal by more than 2 sigma and z_std<1",
        "n": int(truth.shape[0]),
        "target_names": TARGETS,
        "rows": rows,
        "source_file": str(DIRECT_EFFECTIVE_RESULTS_PATH),
    }


def write_calibration_depth_csv(result: dict[str, Any]) -> None:
    path = OUTPUT_DIR / "calibration_depth_results.csv"
    fields = [key for key in result["rows"][0].keys() if key != "coverage_curve"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in result["rows"]:
            writer.writerow({key: row[key] for key in fields})


def validation_table(predictive: dict[str, Any], calibration: dict[str, Any]) -> dict[str, Any]:
    rows = [
        {
            "component": "nonlinear_summary_predictive_check",
            "status": predictive["status"],
            "criterion": predictive["status_rule"],
            "key_result": (
                f"kNN median |z|={predictive['global_median_abs_z']:.3f}, "
                f"fraction |z|<2={predictive['global_fraction_abs_z_lt2']:.3f}; "
                f"linear-to-kNN deltas=({predictive['global_delta_median_abs_z_linear_minus_knn']:.3f}, "
                f"{predictive['global_delta_fraction_abs_z_lt2_knn_minus_linear']:.3f})"
            ),
        },
        {
            "component": "calibration_depth",
            "status": calibration["status"],
            "criterion": calibration["status_rule"],
            "key_result": "; ".join(
                f"{row['target']} C90={row['coverage90']:.3f}, z_std={row['z_std']:.3f}, {row['status']}"
                for row in calibration["rows"]
            ),
        },
    ]
    if predictive["status"] == "pass" and not str(calibration["status"]).startswith("qualified"):
        overall = "pass"
    elif predictive["status"] == "qualified_improved" and not str(calibration["status"]).startswith("qualified"):
        overall = "qualified_improved"
    else:
        overall = "qualified"
    return {
        "status": overall,
        "status_reading": "Phase 1B tests nonlinear summary predictivity and calibration depth without retraining or target changes.",
        "rows": rows,
    }


def write_validation_table_csv(result: dict[str, Any]) -> None:
    path = OUTPUT_DIR / "phase1b_validation_table.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(result["rows"][0].keys()))
        writer.writeheader()
        writer.writerows(result["rows"])


def plot_nonlinear_predictive(result: dict[str, Any]) -> dict[str, str]:
    label_map = {
        "log10_total_H2": r"$\log_{10}H^{(2)}$",
        "log10_foreground_H4": r"$\log_{10}H^{(4)}_{\rm fg}$",
        "log10_Neff_proxy": r"$\log_{10}N_{\rm eff}$",
        "foreground_power_fraction": "fg power frac.",
        "high_frequency_power_fraction": "high-f frac.",
        "cross_power_mean": "cross mean",
        "cross_power_rms": "cross rms",
        "anisotropy_contrast_mean": "anis. contrast",
        "angular_pair_rms": "angular rms",
        "residual_rms_mean": "residual rms",
    }
    rows = result["rows"]
    labels = [label_map.get(row["summary"], row["summary"]) for row in rows]
    y = np.arange(len(rows))
    fig, axes = plt.subplots(1, 2, figsize=(7.05, 3.25), constrained_layout=True)
    axes[0].barh(y - 0.18, [row["linear_median_abs_z"] for row in rows], height=0.34, color="#A5ACB8", label="linear")
    axes[0].barh(y + 0.18, [row["knn_median_abs_z"] for row in rows], height=0.34, color="#4C78A8", label="kNN")
    axes[0].axvline(1.0, color="#999999", linestyle="--", linewidth=0.8)
    axes[0].axvline(2.0, color="#999999", linestyle=":", linewidth=0.8)
    axes[0].set_yticks(y, labels)
    axes[0].invert_yaxis()
    axes[0].set_xlabel(r"median $|z|$")
    axes[0].set_title("summary residual scale")
    axes[0].legend(loc="lower right")

    axes[1].barh(y - 0.18, [row["linear_fraction_abs_z_lt2"] for row in rows], height=0.34, color="#A5ACB8", label="linear")
    axes[1].barh(y + 0.18, [row["knn_fraction_abs_z_lt2"] for row in rows], height=0.34, color="#009E73", label="kNN")
    axes[1].axvline(0.80, color="#999999", linestyle="--", linewidth=0.8)
    axes[1].set_yticks(y, [])
    axes[1].invert_yaxis()
    axes[1].set_xlim(0.0, 1.05)
    axes[1].set_xlabel(r"fraction $|z|<2$")
    axes[1].set_title("predictive coverage")
    for label, ax in zip(("a", "b"), axes, strict=True):
        ax.text(-0.10, 1.06, label, transform=ax.transAxes, fontweight="bold", fontsize=8.4)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="x", alpha=0.6)
    return save_figure(fig, "figure_phase1b_nonlinear_predictive_check")


def plot_calibration_depth(result: dict[str, Any]) -> dict[str, str]:
    fig, axes = plt.subplots(1, 2, figsize=(7.05, 2.45), constrained_layout=True)
    for row in result["rows"]:
        target = row["target"]
        curve = row["coverage_curve"]
        axes[0].errorbar(
            [item["nominal"] for item in curve],
            [item["empirical"] for item in curve],
            yerr=[math.sqrt(item["empirical"] * (1.0 - item["empirical"]) / row["n"]) for item in curve],
            marker="o",
            markersize=3.0,
            linewidth=1.0,
            color=TARGET_COLORS[target],
            label=TARGET_LABELS[target],
        )
    axes[0].plot([0.45, 0.98], [0.45, 0.98], color="#999999", linestyle="--", linewidth=0.9)
    axes[0].set_xlabel("nominal central coverage")
    axes[0].set_ylabel("empirical coverage")
    axes[0].set_title("coverage depth")
    axes[0].legend(loc="upper left", ncol=1)

    x = np.arange(len(result["rows"]))
    axes[1].bar(x, [row["z_std"] for row in result["rows"]], color=[TARGET_COLORS[row["target"]] for row in result["rows"]], alpha=0.85)
    axes[1].axhline(1.0, color="#999999", linestyle="--", linewidth=0.9)
    axes[1].set_xticks(x, [TARGET_LABELS[row["target"]] for row in result["rows"]])
    axes[1].set_ylabel(r"$z$-score standard deviation")
    axes[1].set_title("posterior width depth")
    for label, ax in zip(("a", "b"), axes, strict=True):
        ax.text(-0.10, 1.06, label, transform=ax.transAxes, fontweight="bold", fontsize=8.4)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, alpha=0.6)
    return save_figure(fig, "figure_phase1b_calibration_depth")


def main() -> None:
    apply_style()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    manifest = asset_manifest()
    if not manifest["assets"]["target_set_passes_gate"]:
        raise RuntimeError("Direct effective posterior target names do not match beta, phi_eff, m_eff.")
    write_json(OUTPUT_DIR / "phase1b_asset_manifest.json", manifest)

    predictive = nonlinear_summary_predictive_check()
    write_json(OUTPUT_DIR / "nonlinear_summary_predictive_check_results.json", predictive)
    write_predictive_csv(predictive)

    calibration = beta_calibration_depth_audit()
    write_json(OUTPUT_DIR / "calibration_depth_results.json", calibration)
    write_calibration_depth_csv(calibration)

    table = validation_table(predictive, calibration)
    write_json(OUTPUT_DIR / "phase1b_validation_table.json", table)
    write_validation_table_csv(table)

    figures = {
        "nonlinear_predictive": plot_nonlinear_predictive(predictive),
        "calibration_depth": plot_calibration_depth(calibration),
    }
    write_json(OUTPUT_DIR / "phase1b_figure_manifest.json", figures)


if __name__ == "__main__":
    main()
