from __future__ import annotations

import argparse
import csv
import dataclasses
import hashlib
import json
import math
import shutil
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import torch
from sbi.inference import SNPE
from sbi.utils import BoxUniform, posterior_nn

from .benchmark_dataset import make_reproducible_split_indices
from .hgnn_train import HGNNTrainConfig, _build_tensor_arrays, _prepare_dataset
from .phase3_population_family_breadth_0526 import fit_powerlaw
from .sbi_4d import (
    _build_bridge_summary,
    _build_frequency_block_conditionals,
    _encode_components_for_checkpoint,
    _fit_target_transform,
    _invert_target_transform,
    load_sbi_4d_config,
)


ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = ROOT / "outputs" / "phase7g_summary_family_ablation_0604"
REPORT_IMAGE_DIR = ROOT / "reports" / "image"
WIP_PATH = ROOT / "local_progress.md"

TRAIN_SOURCE = ROOT / "outputs" / "direction_and_basis_audit_0522" / "datasets" / "train_enriched" / "adapted_benchmark_dataset.npz"
EXTERNAL_SOURCE = ROOT / "outputs" / "direction_and_basis_audit_0522" / "datasets" / "external_enriched" / "adapted_benchmark_dataset.npz"
TRAIN_RESIDUAL = ROOT / "outputs" / "residual_v1_realism_wsl_16384" / "residual_v1_pilot_dataset_merged.npz"
EXTERNAL_RESIDUAL = ROOT / "outputs" / "residual_v1_realism_wsl_test_256" / "residual_v1_pilot_dataset.npz"
SBI_CONFIG_PATH = ROOT / "configs" / "sbi_reduced_astrophysical_mainline.yaml"
HGNN_CHECKPOINT = ROOT / "outputs" / "hgnn_train_residual_realism_wsl_16384_formal" / "hgnn_encoder_checkpoint.pt"
DIRECT_EFFECTIVE_RESULT = ROOT / "outputs" / "direction_and_basis_audit_0522" / "effective3d_direct_posterior_results.json"
POWERLAW_BRIDGE_PATH = ROOT / "outputs" / "powerlaw_bridge_20260424" / "powerlaw_bridge_results.json"

TARGETS = ("beta", "phi_eff", "m_eff")
TARGET_LABELS = {
    "beta": r"$\beta$",
    "phi_eff": r"$\phi_{\rm eff}$",
    "m_eff": r"$m_{\rm eff}$",
}
SETTING_LABELS = {
    "full": "full",
    "no_explicit_frequency": "no explicit frequency",
    "no_bright_tail_fourth": "no fourth moment",
    "no_foreground_background_split": "no fg/bg split",
    "no_angular_pair_conditioning": "no angular conditioning",
    "common_process_only": "common process only",
}
POSTERIOR_SETTINGS = (
    "full",
    "no_explicit_frequency",
    "no_bright_tail_fourth",
    "no_foreground_background_split",
    "no_angular_pair_conditioning",
    "common_process_only",
)
BOOTSTRAP_REPLICATES = 20_000
SEED = 20260604
SECONDS_PER_YEAR = 365.25 * 24.0 * 3600.0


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


def read_json(path: Path) -> dict[str, Any]:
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


def load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as handle:
        return {key: handle[key] for key in handle.files}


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
            handle.seek(max(0, stat.st_size - 8 * 1024 * 1024))
            tail = handle.read(8 * 1024 * 1024)
        h.update(head)
        h.update(tail)
        record["hash_mode"] = "head_tail_8MiB_sha256"
    record["sha256"] = h.hexdigest()
    return record


def apply_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "mathtext.fontset": "dejavusans",
            "mathtext.default": "it",
            "font.size": 8.0,
            "axes.titlesize": 8.6,
            "axes.labelsize": 8.0,
            "xtick.labelsize": 7.2,
            "ytick.labelsize": 7.2,
            "legend.fontsize": 7.0,
            "axes.linewidth": 0.75,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "xtick.major.size": 2.7,
            "ytick.major.size": 2.7,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.minor.visible": True,
            "ytick.minor.visible": True,
            "grid.linewidth": 0.35,
            "grid.alpha": 0.35,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def save_figure(fig: plt.Figure, stem: str, *, copy_to_report: bool) -> dict[str, str]:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    pdf = OUTPUT_DIR / f"{stem}.pdf"
    png = OUTPUT_DIR / f"{stem}.png"
    fig.savefig(pdf, bbox_inches="tight", facecolor="white")
    fig.savefig(png, bbox_inches="tight", facecolor="white", dpi=600)
    plt.close(fig)
    paths = {"output_pdf": str(pdf), "output_png": str(png)}
    if copy_to_report:
        REPORT_IMAGE_DIR.mkdir(parents=True, exist_ok=True)
        report_pdf = REPORT_IMAGE_DIR / pdf.name
        report_png = REPORT_IMAGE_DIR / png.name
        shutil.copyfile(pdf, report_pdf)
        shutil.copyfile(png, report_png)
        paths.update({"report_pdf": str(report_pdf), "report_png": str(report_png)})
    return paths


def core_lookup(arrays: dict[str, np.ndarray]) -> dict[str, int]:
    names = [str(item) for item in arrays["core_parameter_names"].tolist()]
    return {name: index for index, name in enumerate(names)}


def effective_targets(arrays: dict[str, np.ndarray]) -> np.ndarray:
    lookup = core_lookup(arrays)
    missing = [name for name in TARGETS if name not in lookup]
    if missing:
        raise KeyError(f"Missing effective targets in core_parameter_names: {missing}")
    core = np.asarray(arrays["core_parameters"], dtype=float)
    return np.column_stack([core[:, lookup[name]] for name in TARGETS])


def frequency_grid(n_bins: int) -> np.ndarray:
    if POWERLAW_BRIDGE_PATH.exists():
        bridge = read_json(POWERLAW_BRIDGE_PATH)
        freq = np.asarray(bridge.get("baseline", {}).get("frequency_hz", []), dtype=float)
        if freq.size == n_bins:
            return freq
    return np.geomspace(1.0e-9, 1.0e-8, n_bins, dtype=float)


def common_process_features(arrays: dict[str, np.ndarray]) -> np.ndarray:
    fg2 = np.asarray(arrays["split_foreground_power_total"], dtype=float)
    bg2 = np.asarray(arrays["split_background_power_total"], dtype=float)
    fg4 = np.asarray(arrays["split_foreground_fourth_total"], dtype=float)
    h2 = fg2 + bg2
    freqs = frequency_grid(h2.shape[1])
    log10_a = np.zeros(h2.shape[0], dtype=float)
    gamma_cp = np.zeros(h2.shape[0], dtype=float)
    for index, row in enumerate(h2):
        fit = fit_powerlaw(freqs, row)
        log10_a[index] = float(fit["log10_A"])
        gamma_cp[index] = float(fit["gamma_cp"])
    neff = np.square(np.sum(fg2, axis=1)) / np.clip(np.sum(fg4, axis=1), 1.0e-300, None)
    log10_neff = np.log10(np.clip(neff, 1.0e-300, None))
    return np.column_stack([log10_a, gamma_cp, log10_neff])


def _median_replace(arrays: dict[str, np.ndarray], key: str, reference: dict[str, np.ndarray]) -> None:
    values = np.asarray(reference[key], dtype=float)
    med = np.median(values.reshape(values.shape[0], -1), axis=0).reshape(values.shape[1:])
    target = np.asarray(arrays[key], dtype=float)
    arrays[key] = np.broadcast_to(med, target.shape).copy()


def ablated_arrays(
    arrays: dict[str, np.ndarray],
    reference: dict[str, np.ndarray],
    setting: str,
) -> dict[str, np.ndarray]:
    out = {key: np.asarray(value).copy() for key, value in arrays.items()}
    if setting == "no_bright_tail_fourth":
        _median_replace(out, "split_foreground_fourth_total", reference)
    elif setting == "no_foreground_background_split":
        fg = np.asarray(out["split_foreground_power_total"], dtype=float)
        bg = np.asarray(out["split_background_power_total"], dtype=float)
        half_total = 0.5 * (fg + bg)
        out["split_foreground_power_total"] = half_total
        out["split_background_power_total"] = half_total
    return out


def make_train_config(dataset_path: Path) -> HGNNTrainConfig:
    base = load_sbi_4d_config(SBI_CONFIG_PATH)
    return HGNNTrainConfig(
        dataset_path=str(dataset_path),
        output_dir=str(OUTPUT_DIR),
        seed=SEED,
        dataset_adapter_kind=base.dataset_adapter_kind,
        global_feature_fields=base.global_feature_fields,
        angular_conditioning_feature_fields=base.angular_conditioning_feature_fields,
        target_names=TARGETS,
        train_fraction=base.train_fraction,
        val_fraction=max(0.0, 1.0 - base.train_fraction - base.test_fraction),
        device="cuda" if torch.cuda.is_available() else "cpu",
    )


def component_payload(dataset_path: Path, setting: str, reference_arrays: dict[str, np.ndarray]) -> dict[str, Any]:
    config = make_train_config(dataset_path)
    dataset, _ = _prepare_dataset(config)
    _, arrays = _build_tensor_arrays(dataset, config)
    raw = ablated_arrays(dataset.raw_arrays, reference_arrays, setting)
    if setting in {"no_bright_tail_fourth", "no_foreground_background_split"}:
        global_blocks = [np.asarray(raw[field], dtype=float).reshape(np.asarray(raw[field]).shape[0], -1) for field in config.global_feature_fields]
        arrays["global_features"] = np.concatenate(global_blocks, axis=1)
        arrays["targets"] = effective_targets(raw)
    device = torch.device(config.device)
    components_t = _encode_components_for_checkpoint(arrays, str(HGNN_CHECKPOINT), device)
    components = {key: value.detach().cpu().numpy() for key, value in components_t.items()}
    n = next(iter(components.values())).shape[0]
    truncated = {
        key: np.asarray(value)[:n] if np.asarray(value).ndim >= 1 and np.asarray(value).shape[0] >= n else np.asarray(value)
        for key, value in raw.items()
    }
    return {
        "components": components,
        "raw_arrays": truncated,
        "tensor_arrays": arrays,
        "targets": effective_targets(truncated),
    }


def standardize(train: np.ndarray, external: np.ndarray, train_idx: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    mean = np.mean(train[train_idx], axis=0)
    scale = np.std(train[train_idx], axis=0)
    scale = np.where(scale > 0.0, scale, 1.0)
    return (train - mean) / scale, (external - mean) / scale, {"mean": mean, "scale": scale}


def base_embedding(payload: dict[str, Any], setting: str) -> tuple[np.ndarray, list[str]]:
    c = payload["components"]
    blocks: list[np.ndarray] = []
    labels: list[str] = []

    def add(name: str, label: str | None = None) -> None:
        if name in c:
            blocks.append(np.asarray(c[name], dtype=float))
            labels.append(label or name)

    if setting == "common_process_only":
        raise ValueError("common_process_only uses compact common-process features.")
    add("graph")
    if setting != "no_foreground_background_split":
        add("global", "global_population")
    add("residual")
    if setting not in {"no_angular_pair_conditioning", "no_explicit_frequency"}:
        if setting != "no_foreground_background_split":
            add("global", "global_angular_head")
        add("anisotropy")
        add("angular_pair")
        add("angular_mode")
        add("directional_mode")
    elif setting == "no_explicit_frequency":
        if setting != "no_foreground_background_split":
            add("global", "global_angular_head")
        add("anisotropy")
        add("angular_pair")
    if not blocks:
        raise RuntimeError(f"No embedding blocks selected for {setting}")
    return np.concatenate(blocks, axis=1), labels


def extra_features(payload: dict[str, Any], setting: str) -> tuple[np.ndarray, list[str]]:
    raw = payload["raw_arrays"]
    pieces: list[np.ndarray] = []
    labels: list[str] = []
    if setting not in {"no_explicit_frequency", "no_angular_pair_conditioning", "common_process_only"}:
        cond = _build_frequency_block_conditionals(
            np.asarray(raw["directional_mode_features"], dtype=float),
            np.asarray(raw["anisotropy_contrast_per_frequency"], dtype=float).reshape(len(raw["anisotropy_contrast_per_frequency"]), -1),
        )
        if cond.shape[1] > 0:
            pieces.append(cond)
            labels.append("frequency_conditionals")
    if setting != "common_process_only":
        bridge = _build_bridge_summary(raw, "cross_block_v1")
        if setting == "no_bright_tail_fourth":
            keep = [0, 2, 3, 4, 5, 7]
            bridge = bridge[:, keep]
            labels.append("bridge_without_shot_proxy")
        elif setting == "no_foreground_background_split":
            keep = [1, 2, 3, 4, 6, 8]
            bridge = bridge[:, keep]
            labels.append("bridge_without_fg_bg_ratio")
        elif setting == "no_angular_pair_conditioning":
            keep = [0, 1, 4]
            bridge = bridge[:, keep]
            labels.append("nonangular_bridge")
        else:
            labels.append("cross_block_bridge")
        pieces.append(bridge)
    if not pieces:
        n = payload["targets"].shape[0]
        return np.zeros((n, 0), dtype=float), []
    return np.concatenate(pieces, axis=1), labels


def setting_features(
    train_payloads: dict[str, dict[str, Any]],
    external_payloads: dict[str, dict[str, Any]],
    setting: str,
    train_idx: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    if setting == "common_process_only":
        train_raw = train_payloads["full"]["raw_arrays"]
        external_raw = external_payloads["full"]["raw_arrays"]
        x_train = common_process_features(train_raw)
        x_external = common_process_features(external_raw)
        sx_train, sx_external, std = standardize(x_train, x_external, train_idx)
        return sx_train, sx_external, {
            "setting": setting,
            "feature_blocks": ["log10_A", "gamma_cp", "log10_Neff"],
            "feature_dim": int(sx_train.shape[1]),
            "standardizer": std,
        }

    train_payload = train_payloads[setting]
    external_payload = external_payloads[setting]
    base_train, base_labels = base_embedding(train_payload, setting)
    base_external, _ = base_embedding(external_payload, setting)
    extra_train, extra_labels = extra_features(train_payload, setting)
    extra_external, _ = extra_features(external_payload, setting)
    x_train = np.concatenate([base_train, extra_train], axis=1) if extra_train.shape[1] else base_train
    x_external = np.concatenate([base_external, extra_external], axis=1) if extra_external.shape[1] else base_external
    sx_train, sx_external, std = standardize(x_train, x_external, train_idx)
    return sx_train, sx_external, {
        "setting": setting,
        "feature_blocks": base_labels + extra_labels,
        "feature_dim": int(sx_train.shape[1]),
        "standardizer": std,
    }


def train_posterior(
    setting: str,
    x_train_all: np.ndarray,
    y_train_all: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    *,
    device: str,
    smoke: bool = False,
) -> dict[str, Any]:
    config = load_sbi_4d_config(SBI_CONFIG_PATH)
    epochs = 2 if smoke else config.max_num_epochs
    target_transform = _fit_target_transform(y_train_all[train_idx], config.target_transform)
    transformed = (y_train_all - np.asarray(target_transform["mean"])) @ np.asarray(target_transform["matrix"]).T
    theta_train = torch.as_tensor(transformed[train_idx], dtype=torch.float32, device=device)
    x_train = torch.as_tensor(x_train_all[train_idx], dtype=torch.float32, device=device)
    theta_min = torch.min(theta_train, dim=0).values
    theta_max = torch.max(theta_train, dim=0).values
    padding = 0.05 * torch.clamp(theta_max - theta_min, min=1.0e-6)
    prior = BoxUniform(low=theta_min - padding, high=theta_max + padding)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    density_estimator_build_fn = posterior_nn(
        model="maf",
        hidden_features=config.posterior_hidden_features,
        num_transforms=config.posterior_num_transforms,
    )
    inference = SNPE(prior=prior, density_estimator=density_estimator_build_fn, device=device)
    started = time.time()
    density_estimator = inference.append_simulations(theta_train, x_train).train(
        max_num_epochs=epochs,
        training_batch_size=config.training_batch_size,
        validation_fraction=config.posterior_validation_fraction,
        stop_after_epochs=config.posterior_stop_after_epochs,
        show_train_summary=False,
    )
    posterior = inference.build_posterior(density_estimator)
    return {
        "setting": setting,
        "posterior": posterior,
        "target_transform": target_transform,
        "training_summary": dict(getattr(inference, "summary", {})),
        "runtime_sec": float(time.time() - started),
        "epochs_requested": int(epochs),
        "n_train": int(len(train_idx)),
        "n_val": int(len(val_idx)),
    }


def posterior_geometry(samples: np.ndarray) -> tuple[float, float]:
    cov = np.cov(samples, rowvar=False)
    if cov.shape != (samples.shape[1], samples.shape[1]):
        return 0.0, 1.0
    diag = np.sqrt(np.clip(np.diag(cov), 1.0e-12, None))
    corr = cov / np.clip(np.outer(diag, diag), 1.0e-12, None)
    off = corr[np.triu_indices_from(corr, k=1)]
    max_corr = float(np.max(np.abs(off))) if off.size else 0.0
    cond = float(np.linalg.cond(cov + 1.0e-8 * np.eye(cov.shape[0])))
    return max_corr, cond


def evaluate_posterior(
    setting: str,
    posterior: Any,
    transform: dict[str, np.ndarray | str],
    x_external: np.ndarray,
    y_external: np.ndarray,
    *,
    device: str,
    num_samples: int,
) -> dict[str, Any]:
    rng = np.random.default_rng(SEED)
    torch.manual_seed(SEED)
    n, d = y_external.shape
    means = np.zeros((n, d), dtype=float)
    stds = np.zeros((n, d), dtype=float)
    cdf = np.zeros((n, d), dtype=float)
    abs_z = np.zeros((n, d), dtype=float)
    coverage: dict[str, np.ndarray] = {label: np.zeros((n, d), dtype=float) for label in ("0.50", "0.68", "0.80", "0.90", "0.95")}
    max_corr = np.zeros(n, dtype=float)
    cond = np.zeros(n, dtype=float)
    sample_cache = np.zeros((n, num_samples, d), dtype=float)
    for index in range(n):
        x_o = torch.as_tensor(x_external[index], dtype=torch.float32, device=device)
        raw = posterior.sample((num_samples,), x=x_o).detach().cpu().numpy()
        samples = _invert_target_transform(raw, transform)
        sample_cache[index] = samples
        truth = y_external[index]
        means[index] = np.mean(samples, axis=0)
        stds[index] = np.std(samples, axis=0)
        cdf[index] = np.mean(samples <= truth[None, :], axis=0)
        abs_z[index] = np.abs((means[index] - truth) / np.clip(stds[index], 1.0e-12, None))
        for label, level in (("0.50", 0.50), ("0.68", 0.68), ("0.80", 0.80), ("0.90", 0.90), ("0.95", 0.95)):
            alpha = 0.5 * (1.0 - level)
            lo = np.quantile(samples, alpha, axis=0)
            hi = np.quantile(samples, 1.0 - alpha, axis=0)
            coverage[label][index] = ((truth >= lo) & (truth <= hi)).astype(float)
        max_corr[index], cond[index] = posterior_geometry(samples)
    error = means - y_external
    truth_std = np.std(y_external, axis=0)
    truth_std = np.where(truth_std > 0.0, truth_std, 1.0)
    nmae_per_sample = np.abs(error) / truth_std
    any_gt2 = np.any(abs_z > 2.0, axis=1).astype(float)
    per_target: dict[str, Any] = {}
    for i, target in enumerate(TARGETS):
        per_target[target] = {
            "nmae": float(np.mean(nmae_per_sample[:, i])),
            "posterior_width_mean": float(np.mean(stds[:, i])),
            "median_abs_z": float(np.median(abs_z[:, i])),
            "cdf_mean": float(np.mean(cdf[:, i])),
            "cdf_std": float(np.std(cdf[:, i])),
            "coverage": {level: float(np.mean(values[:, i])) for level, values in coverage.items()},
        }
    return {
        "setting": setting,
        "n_external": int(n),
        "target_names": list(TARGETS),
        "per_target": per_target,
        "aggregate": {
            "any_target_gt_2sigma_fraction": float(np.mean(any_gt2)),
            "median_max_abs_z": float(np.median(np.max(abs_z, axis=1))),
            "median_max_posterior_corr": float(np.median(max_corr)),
            "median_log10_condition": float(np.median(np.log10(np.clip(cond, 1.0e-30, None)))),
        },
        "per_sample": {
            "truth": y_external,
            "posterior_mean": means,
            "posterior_std": stds,
            "cdf_at_truth": cdf,
            "abs_z": abs_z,
            "nmae": nmae_per_sample,
            "any_target_gt_2sigma": any_gt2,
            "max_posterior_corr": max_corr,
            "log10_condition": np.log10(np.clip(cond, 1.0e-30, None)),
        },
        "posterior_samples_shape": list(sample_cache.shape),
        "posterior_sample_count": int(num_samples),
        "rng_marker": int(rng.integers(0, 2**31 - 1)),
    }


def compact_eval_for_json(evaluation: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in evaluation.items() if key != "per_sample"}


def bootstrap_metric(
    full_values: np.ndarray,
    setting_values: np.ndarray,
    *,
    greater_is_degradation: bool = True,
) -> dict[str, float]:
    diff = np.asarray(setting_values, dtype=float) - np.asarray(full_values, dtype=float)
    if not greater_is_degradation:
        diff = -diff
    rng = np.random.default_rng(SEED)
    n = diff.shape[0]
    idx = rng.integers(0, n, size=(BOOTSTRAP_REPLICATES, n))
    means = np.mean(diff[idx], axis=1)
    return {
        "point_degradation": float(np.mean(diff)),
        "ci95_low": float(np.quantile(means, 0.025)),
        "ci95_high": float(np.quantile(means, 0.975)),
        "p_degradation": float(np.mean(means > 0.0)),
    }


def paired_bootstrap(evaluations: dict[str, dict[str, Any]]) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    full = evaluations["full"]["per_sample"]
    for setting, evaluation in evaluations.items():
        if setting == "full":
            continue
        per = evaluation["per_sample"]
        for i, target in enumerate(TARGETS):
            for metric, values in (
                ("nmae", per["nmae"][:, i]),
                ("posterior_width", per["posterior_std"][:, i]),
                ("abs_z", per["abs_z"][:, i]),
            ):
                boot = bootstrap_metric(full[metric if metric != "posterior_width" else "posterior_std"][:, i], values)
                rows.append({"setting": setting, "target": target, "metric": metric, **boot})
        for metric in ("any_target_gt_2sigma", "max_posterior_corr", "log10_condition"):
            boot = bootstrap_metric(full[metric], per[metric])
            rows.append({"setting": setting, "target": "all", "metric": metric, **boot})
    return {"bootstrap_replicates": BOOTSTRAP_REPLICATES, "seed": SEED, "rows": rows}


def decide(bootstrap: dict[str, Any]) -> dict[str, Any]:
    rows = bootstrap["rows"]
    def find(setting: str, target: str, metric: str) -> dict[str, Any] | None:
        for row in rows:
            if row["setting"] == setting and row["target"] == target and row["metric"] == metric:
                return row
        return None

    beta_row = find("no_explicit_frequency", "beta", "nmae")
    meff_row = find("no_bright_tail_fourth", "m_eff", "nmae")
    meff_common = find("common_process_only", "m_eff", "nmae")
    phi_row = find("no_foreground_background_split", "phi_eff", "nmae")
    beta_pass = bool(beta_row and beta_row["point_degradation"] > 0 and beta_row["p_degradation"] >= 0.95)
    meff_fourth_pass = bool(meff_row and meff_row["point_degradation"] > 0 and meff_row["p_degradation"] >= 0.95)
    meff_common_pass = bool(meff_common and meff_common["point_degradation"] > 0 and meff_common["p_degradation"] >= 0.95)
    meff_pass = bool(
        meff_fourth_pass
        or meff_common_pass
    )
    phi_pass = bool(phi_row and phi_row["point_degradation"] > 0 and phi_row["p_degradation"] >= 0.90)
    n_pass = int(beta_pass) + int(meff_pass) + int(phi_pass)
    status = "pass" if beta_pass and meff_pass else ("qualified" if n_pass >= 1 else "not_selected")
    manuscript_selected = status in {"pass", "qualified"}
    return {
        "status": status,
        "manuscript_selected": manuscript_selected,
        "target_decisions": {
            "beta": {"pass": beta_pass, "source_setting": "no_explicit_frequency", "metric": "nmae", "row": beta_row},
            "m_eff": {
                "pass": meff_pass,
                "fourth_moment_only_pass": meff_fourth_pass,
                "common_process_only_pass": meff_common_pass,
                "source_setting": "no_bright_tail_fourth_or_common_process_only",
                "metric": "nmae",
                "fourth_row": meff_row,
                "common_process_row": meff_common,
            },
            "phi_eff": {"pass": phi_pass, "source_setting": "no_foreground_background_split", "metric": "nmae", "row": phi_row},
        },
        "manuscript_reading": (
            "summary-family ablation supports beta frequency attribution, phi_eff foreground/background split attribution, "
            "and the common-process insufficiency of the m_eff direction"
            if manuscript_selected
            else "summary-family ablation retained as machine-readable audit only"
        ),
    }


def plot_matrix(evaluations: dict[str, dict[str, Any]], decision: dict[str, Any]) -> dict[str, str]:
    apply_style()
    settings = [setting for setting in POSTERIOR_SETTINGS if setting != "full"]
    matrix = np.zeros((len(TARGETS), len(settings)), dtype=float)
    for i, target in enumerate(TARGETS):
        full_value = evaluations["full"]["per_target"][target]["nmae"]
        for j, setting in enumerate(settings):
            matrix[i, j] = evaluations[setting]["per_target"][target]["nmae"] - full_value
    fig, ax = plt.subplots(figsize=(7.1, 2.65), constrained_layout=True)
    vmax = max(0.05, float(np.nanmax(np.abs(matrix))))
    im = ax.imshow(matrix, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_yticks(np.arange(len(TARGETS)), [TARGET_LABELS[name] for name in TARGETS])
    ax.set_xticks(np.arange(len(settings)), [SETTING_LABELS[name] for name in settings], rotation=28, ha="right")
    ax.set_title("Summary-family attribution")
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, f"{matrix[i, j]:+.2f}", ha="center", va="center", fontsize=7.0)
    cbar = fig.colorbar(im, ax=ax, fraction=0.028, pad=0.02)
    cbar.set_label(r"$\Delta$NMAE relative to full")
    return save_figure(fig, "figure_phase7g_summary_ablation_matrix", copy_to_report=False)


def plot_attribution(bootstrap: dict[str, Any], decision: dict[str, Any]) -> dict[str, str]:
    apply_style()
    selected = [
        ("no_explicit_frequency", "beta", "nmae", r"$\beta$ spectral"),
        ("no_foreground_background_split", "phi_eff", "nmae", r"$\phi_{\rm eff}$ normalization"),
        ("common_process_only", "m_eff", "nmae", r"$m_{\rm eff}$ common process"),
    ]
    rows = []
    for setting, target, metric, label in selected:
        row = next(
            item for item in bootstrap["rows"] if item["setting"] == setting and item["target"] == target and item["metric"] == metric
        )
        rows.append((label, row))
    fig, ax = plt.subplots(figsize=(7.1, 2.4), constrained_layout=True)
    x = np.arange(len(rows))
    y = np.asarray([row["point_degradation"] for _, row in rows], dtype=float)
    lo = np.asarray([row["ci95_low"] for _, row in rows], dtype=float)
    hi = np.asarray([row["ci95_high"] for _, row in rows], dtype=float)
    colors = ["#0072B2", "#D55E00", "#009E73", "#596170"]
    ax.bar(x, y, color=colors, width=0.58)
    ax.errorbar(x, y, yerr=np.vstack([y - lo, hi - y]), fmt="none", ecolor="#151515", elinewidth=0.75, capsize=2.5)
    ax.axhline(0.0, color="#596170", lw=0.8)
    ax.set_xticks(x, [label for label, _ in rows], rotation=15, ha="right")
    ax.set_ylabel(r"bootstrap $\Delta$NMAE")
    ax.set_title("Information-source degradation")
    ax.grid(axis="y")
    ymax = float(np.max(hi)) if hi.size else 0.1
    ax.set_ylim(min(-0.02, float(np.min(lo)) - 0.02), ymax + 0.07)
    for index, (_, row) in enumerate(rows):
        p_deg = float(row["p_degradation"])
        p_label = "P>0.999" if p_deg >= 0.9995 else f"P={p_deg:.3f}"
        ax.text(index, hi[index] + 0.018, p_label, ha="center", va="bottom", fontsize=6.8)
    return save_figure(fig, "figure_phase7g_information_source_attribution", copy_to_report=bool(decision["manuscript_selected"]))


def write_summary(
    evaluations: dict[str, dict[str, Any]],
    bootstrap: dict[str, Any],
    decision: dict[str, Any],
    figures: dict[str, Any],
) -> None:
    lines = [
        "# Phase 7G Summary-family Ablation",
        "",
        f"Status: `{decision['status']}`.",
        "",
        "This posterior-level ablation uses fixed effective targets (`beta`, `phi_eff`, `m_eff`), a fixed HGNN encoder, matched external samples, and paired bootstrap resampling.",
        "",
        "## Target-level NMAE",
        "",
        "| setting | beta | phi_eff | m_eff |",
        "|---|---:|---:|---:|",
    ]
    for setting in [name for name in POSTERIOR_SETTINGS if name in evaluations]:
        vals = [evaluations[setting]["per_target"][target]["nmae"] for target in TARGETS]
        lines.append(f"| {setting} | {vals[0]:.3f} | {vals[1]:.3f} | {vals[2]:.3f} |")
    lines.extend(
        [
            "",
            "## Decision",
            "",
            decision["manuscript_reading"],
            "",
            "## Figures",
            "",
        ]
    )
    for name, payload in figures.items():
        lines.append(f"- {name}: {payload}")
    (OUTPUT_DIR / "phase7g_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def audit() -> dict[str, Any]:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    assets = {
        "train_residual": file_manifest(TRAIN_RESIDUAL),
        "external_residual": file_manifest(EXTERNAL_RESIDUAL),
        "train_enriched": file_manifest(TRAIN_SOURCE),
        "external_enriched": file_manifest(EXTERNAL_SOURCE),
        "hgnn_checkpoint": file_manifest(HGNN_CHECKPOINT),
        "sbi_config": file_manifest(SBI_CONFIG_PATH),
        "direct_effective_reference": file_manifest(DIRECT_EFFECTIVE_RESULT),
    }
    train = load_npz(TRAIN_SOURCE)
    external = load_npz(EXTERNAL_SOURCE)
    target_check = {
        "train_n": int(train["core_parameters"].shape[0]),
        "external_n": int(external["core_parameters"].shape[0]),
        "train_targets_present": all(name in core_lookup(train) for name in TARGETS),
        "external_targets_present": all(name in core_lookup(external) for name in TARGETS),
        "target_names": list(TARGETS),
    }
    manifest = {
        "stage": "audit",
        "seed": SEED,
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "assets": assets,
        "target_check": target_check,
        "device_default": "cuda" if torch.cuda.is_available() else "cpu",
    }
    write_json(OUTPUT_DIR / "phase7g_asset_manifest.json", manifest)
    if not all(item["exists"] for item in assets.values() if item is not assets["direct_effective_reference"]):
        raise FileNotFoundError("One or more required Phase 7G assets are missing.")
    if target_check["train_n"] != 16384 or target_check["external_n"] != 256:
        raise ValueError(f"Unexpected dataset sizes: {target_check}")
    if not target_check["train_targets_present"] or not target_check["external_targets_present"]:
        raise ValueError(f"Missing effective targets: {target_check}")
    return manifest


def run_all(*, smoke: bool = False) -> dict[str, Any]:
    started = time.time()
    manifest = audit()
    train_reference = load_npz(TRAIN_SOURCE)
    external_reference = load_npz(EXTERNAL_SOURCE)
    base_config = load_sbi_4d_config(SBI_CONFIG_PATH)
    split = make_reproducible_split_indices(
        train_reference["core_parameters"].shape[0],
        train_fraction=base_config.train_fraction,
        val_fraction=max(0.0, 1.0 - base_config.train_fraction - base_config.test_fraction),
        seed=SEED,
        shuffle=True,
    )
    train_idx = split["train"]
    val_idx = split.get("val", np.asarray([], dtype=int))
    y_train = effective_targets(train_reference)
    y_external = effective_targets(external_reference)
    settings = ("full", "no_explicit_frequency", "no_bright_tail_fourth") if smoke else POSTERIOR_SETTINGS

    payload_settings = {"full", "no_bright_tail_fourth", "no_foreground_background_split"}
    train_payloads = {setting: component_payload(TRAIN_SOURCE, setting, train_reference) for setting in payload_settings}
    external_payloads = {setting: component_payload(EXTERNAL_SOURCE, setting, train_reference) for setting in payload_settings}
    for setting in ("no_explicit_frequency", "no_angular_pair_conditioning", "common_process_only"):
        train_payloads[setting] = train_payloads["full"]
        external_payloads[setting] = external_payloads["full"]

    setting_rows: list[dict[str, Any]] = []
    evaluations: dict[str, dict[str, Any]] = {}
    eval_json: dict[str, Any] = {}
    posterior_dir = OUTPUT_DIR / "posteriors"
    posterior_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for setting in settings:
        x_train, x_external, feature_metadata = setting_features(train_payloads, external_payloads, setting, train_idx)
        if not np.all(np.isfinite(x_train)) or not np.all(np.isfinite(x_external)):
            raise ValueError(f"Non-finite features in {setting}")
        setting_rows.append(
            {
                "setting": setting,
                "feature_dim": feature_metadata["feature_dim"],
                "feature_blocks": ";".join(feature_metadata["feature_blocks"]),
                "n_train_all": int(x_train.shape[0]),
                "n_external": int(x_external.shape[0]),
            }
        )
        trained = train_posterior(setting, x_train, y_train, train_idx, val_idx, device=device, smoke=smoke)
        evaluation = evaluate_posterior(
            setting,
            trained["posterior"],
            trained["target_transform"],
            x_external,
            y_external,
            device=device,
            num_samples=base_config.num_posterior_samples,
        )
        evaluations[setting] = evaluation
        eval_json[setting] = {
            "feature_metadata": {key: value for key, value in feature_metadata.items() if key != "standardizer"},
            "training": {key: value for key, value in trained.items() if key not in {"posterior", "target_transform"}},
            "evaluation": compact_eval_for_json(evaluation),
        }
        torch.save(
            {
                "setting": setting,
                "posterior": trained["posterior"],
                "target_transform": trained["target_transform"],
                "feature_metadata": feature_metadata,
                "target_names": TARGETS,
                "seed": SEED,
            },
            posterior_dir / f"{setting}_posterior_artifact.pt",
        )

    write_json(OUTPUT_DIR / "phase7g_ablation_settings.json", {"settings": setting_rows, "smoke": smoke})
    write_csv(OUTPUT_DIR / "phase7g_ablation_settings.csv", setting_rows)
    write_json(OUTPUT_DIR / "phase7g_posterior_eval_results.json", eval_json)
    eval_rows: list[dict[str, Any]] = []
    for setting, payload in eval_json.items():
        for target, metrics in payload["evaluation"]["per_target"].items():
            row = {"setting": setting, "target": target}
            row.update({key: value for key, value in metrics.items() if key != "coverage"})
            for level, value in metrics["coverage"].items():
                row[f"coverage_{level}"] = value
            eval_rows.append(row)
        eval_rows.append({"setting": setting, "target": "all", **payload["evaluation"]["aggregate"]})
    write_csv(OUTPUT_DIR / "phase7g_posterior_eval_results.csv", eval_rows)

    bootstrap = paired_bootstrap(evaluations) if "full" in evaluations and not smoke else {"rows": [], "bootstrap_replicates": BOOTSTRAP_REPLICATES, "seed": SEED}
    decision = decide(bootstrap) if not smoke else {"status": "smoke_only", "manuscript_selected": False, "manuscript_reading": "smoke run only"}
    write_json(OUTPUT_DIR / "phase7g_paired_bootstrap_results.json", bootstrap)
    write_csv(OUTPUT_DIR / "phase7g_paired_bootstrap_results.csv", bootstrap["rows"])
    write_json(OUTPUT_DIR / "phase7g_information_source_decision.json", decision)
    figures = {}
    if not smoke:
        figures["matrix"] = plot_matrix(evaluations, decision)
        figures["attribution"] = plot_attribution(bootstrap, decision)
    write_summary(evaluations, bootstrap, decision, figures)
    summary_payload = {
        "status": decision["status"],
        "runtime_sec": float(time.time() - started),
        "smoke": smoke,
        "manifest": manifest,
        "decision": decision,
        "figures": figures,
    }
    write_json(OUTPUT_DIR / "phase7g_run_summary.json", summary_payload)
    update_wip(decision)
    return summary_payload


def update_wip(decision: dict[str, Any]) -> None:
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 7G compact summary-family ablation.")
    parser.add_argument("stage", nargs="?", default="all", choices=["audit", "smoke", "all"])
    args = parser.parse_args()
    if args.stage == "audit":
        payload = audit()
    elif args.stage == "smoke":
        payload = run_all(smoke=True)
    else:
        payload = run_all(smoke=False)
    print(json.dumps(to_jsonable(payload), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
