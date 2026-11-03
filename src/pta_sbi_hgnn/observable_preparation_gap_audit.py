from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .observable_support_gap_audit import default_observable_support_gap_audit_config
from .observable_support_audit import _load_npz, _safe_quantile


RAW_SUMMARY_LABELS: tuple[str, ...] = (
    "mean_cadence_days_mean",
    "mean_cadence_days_std",
    "span_days_mean",
    "span_days_std",
    "toa_counts_mean",
    "toa_counts_std",
    "toa_valid_fraction",
)


@dataclass(frozen=True)
class ObservablePreparationGapAuditConfig:
    train_raw_dataset_path: str
    train_adapted_dataset_path: str
    external_raw_dataset_path: str
    external_adapted_dataset_path: str
    support_gap_results_path: str
    output_dir: str
    output_filename: str = "observable_preparation_gap_audit_results.json"
    summary_filename: str = "observable_preparation_gap_audit_summary.md"
    simulator_generate_threshold: float = 0.03
    external_preparation_shift_threshold: float = 0.20


def default_observable_preparation_gap_audit_config() -> ObservablePreparationGapAuditConfig:
    root = Path(__file__).resolve().parents[2]
    return ObservablePreparationGapAuditConfig(
        train_raw_dataset_path=str(root / "outputs" / "residual_v1_realism_wsl_16384" / "residual_v1_pilot_dataset_merged.npz"),
        train_adapted_dataset_path=str(
            root / "outputs" / "hgnn_train_residual_realism_wsl_16384_formal" / "adapted_dataset" / "adapted_benchmark_dataset.npz"
        ),
        external_raw_dataset_path=str(root / "outputs" / "residual_v1_realism_wsl_test_256" / "residual_v1_pilot_dataset.npz"),
        external_adapted_dataset_path=str(
            root / "outputs" / "failure_typology_embedding_mainline" / "adapted_dataset" / "adapted_benchmark_dataset.npz"
        ),
        support_gap_results_path=str(
            root / "outputs" / "observable_support_gap_audit_mainline" / "observable_support_gap_audit_results.json"
        ),
        output_dir=str(root / "outputs" / "observable_preparation_gap_audit_mainline"),
    )


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    defaults = default_observable_preparation_gap_audit_config()
    parser = argparse.ArgumentParser(description="Audit train-vs-external preparation gaps on hard-regime cells.")
    parser.add_argument("--train-raw-dataset", default=defaults.train_raw_dataset_path)
    parser.add_argument("--train-adapted-dataset", default=defaults.train_adapted_dataset_path)
    parser.add_argument("--external-raw-dataset", default=defaults.external_raw_dataset_path)
    parser.add_argument("--external-adapted-dataset", default=defaults.external_adapted_dataset_path)
    parser.add_argument("--support-gap-results", default=defaults.support_gap_results_path)
    parser.add_argument("--output-dir", default=defaults.output_dir)
    return parser.parse_args(argv)


def load_observable_preparation_gap_audit_config(argv: list[str] | None = None) -> ObservablePreparationGapAuditConfig:
    args = _parse_args(argv)
    return ObservablePreparationGapAuditConfig(
        train_raw_dataset_path=str(args.train_raw_dataset).strip(),
        train_adapted_dataset_path=str(args.train_adapted_dataset).strip(),
        external_raw_dataset_path=str(args.external_raw_dataset).strip(),
        external_adapted_dataset_path=str(args.external_adapted_dataset).strip(),
        support_gap_results_path=str(args.support_gap_results).strip(),
        output_dir=str(args.output_dir).strip(),
    )


def _raw_summary_features(raw_arrays: dict[str, np.ndarray]) -> np.ndarray:
    mean_cadence_days = np.asarray(raw_arrays["mean_cadence_days"], dtype=float)
    span_days = np.asarray(raw_arrays["span_days"], dtype=float)
    toa_counts = np.asarray(raw_arrays["toa_counts"], dtype=float)
    valid_fraction = np.mean(np.asarray(raw_arrays["toa_valid_mask"], dtype=bool), axis=-1, dtype=float)
    return np.stack(
        [
            np.mean(mean_cadence_days, axis=1),
            np.std(mean_cadence_days, axis=1),
            np.mean(span_days, axis=1),
            np.std(span_days, axis=1),
            np.mean(toa_counts, axis=1),
            np.std(toa_counts, axis=1),
            np.mean(valid_fraction, axis=1),
        ],
        axis=1,
    )


def _feature_shift(train_values: np.ndarray, compare_values: np.ndarray) -> dict[str, float]:
    train = np.asarray(train_values, dtype=float)
    compare = np.asarray(compare_values, dtype=float)
    iqr = _safe_quantile(train, 0.75) - _safe_quantile(train, 0.25)
    if abs(iqr) <= 1.0e-12:
        iqr = max(float(np.std(train)), 1.0)
    q = np.linspace(0.0, 1.0, max(train.size, compare.size, 2), dtype=float)
    train_interp = np.interp(q, np.linspace(0.0, 1.0, max(train.size, 2), dtype=float), np.sort(train))
    compare_interp = np.interp(q, np.linspace(0.0, 1.0, max(compare.size, 2), dtype=float), np.sort(compare))
    points = np.unique(np.concatenate([train, compare]))
    train_cdf = np.searchsorted(np.sort(train), points, side="right") / max(1, train.size)
    compare_cdf = np.searchsorted(np.sort(compare), points, side="right") / max(1, compare.size)
    return {
        "normalized_wasserstein": float(np.mean(np.abs(train_interp - compare_interp)) / iqr),
        "ks": float(np.max(np.abs(train_cdf - compare_cdf))),
    }


def _bin_membership(values: np.ndarray, labels: list[str], edges: list[list[float]], target_cells: list[dict[str, Any]]) -> np.ndarray:
    if not target_cells:
        return np.zeros(values.shape[0], dtype=bool)
    bins = np.zeros_like(values, dtype=int)
    for feature_index, feature_edges in enumerate(edges):
        bins[:, feature_index] = np.digitize(values[:, feature_index], np.asarray(feature_edges, dtype=float), right=False)
    cell_keys = []
    for row in bins:
        cell_keys.append("__".join(f"{label}:{int(value)}" for label, value in zip(labels, row, strict=True)))
    target_keys = {str(item["cell_key"]) for item in target_cells}
    return np.asarray([key in target_keys for key in cell_keys], dtype=bool)


def run_observable_preparation_gap_audit(config: ObservablePreparationGapAuditConfig) -> dict[str, Any]:
    support_gap = json.loads(Path(config.support_gap_results_path).read_text(encoding="utf-8"))
    train_raw = _load_npz(config.train_raw_dataset_path)
    external_raw = _load_npz(config.external_raw_dataset_path)
    train_adapted = _load_npz(config.train_adapted_dataset_path)
    external_adapted = _load_npz(config.external_adapted_dataset_path)

    target_cells = list(support_gap.get("target_cells", []))
    hard_labels = list(support_gap["hard_cell_feature_labels"])
    hard_edges = [list(item) for item in support_gap["hard_cell_bin_edges"]]

    train_hard = np.asarray(
        train_adapted["systematics_observable_features"][:, [0, 5, 11, 12]],
        dtype=float,
    )
    external_hard = np.asarray(
        external_adapted["systematics_observable_features"][:, [0, 5, 11, 12]],
        dtype=float,
    )
    train_target_mask = _bin_membership(train_hard, hard_labels, hard_edges, target_cells)
    external_target_mask = _bin_membership(external_hard, hard_labels, hard_edges, target_cells)

    raw_train_features = _raw_summary_features(train_raw)
    raw_external_features = _raw_summary_features(external_raw)
    raw_shifts = {
        RAW_SUMMARY_LABELS[index]: _feature_shift(raw_train_features[:, index], raw_external_features[:, index])
        for index in range(raw_train_features.shape[1])
    }

    target_shifts = {
        RAW_SUMMARY_LABELS[index]: _feature_shift(
            raw_train_features[train_target_mask, index],
            raw_external_features[external_target_mask, index],
        )
        for index in range(raw_train_features.shape[1])
        if int(np.sum(train_target_mask)) > 0 and int(np.sum(external_target_mask)) > 0
    }

    overall_raw_mean_w = float(np.mean([item["normalized_wasserstein"] for item in raw_shifts.values()]))
    target_raw_mean_w = float(np.mean([item["normalized_wasserstein"] for item in target_shifts.values()])) if target_shifts else 0.0
    train_target_fraction = float(np.mean(train_target_mask))
    external_target_fraction = float(np.mean(external_target_mask))

    if train_target_fraction >= float(config.simulator_generate_threshold) and target_raw_mean_w <= float(config.external_preparation_shift_threshold):
        recommendation = "simulator_can_generate_but_train_support_definition_misaligned"
        rationale = "target hard-regime cells already exist in simulator-generated train data and raw preparation drift remains modest"
    else:
        recommendation = "external_preparation_gap"
        rationale = "target hard-regime cells are too sparse in train or raw preparation drift is material"

    results = {
        "support_gap_results_path": str(Path(config.support_gap_results_path)),
        "train_raw_dataset_path": str(Path(config.train_raw_dataset_path)),
        "external_raw_dataset_path": str(Path(config.external_raw_dataset_path)),
        "train_target_fraction": train_target_fraction,
        "external_target_fraction": external_target_fraction,
        "overall_raw_mean_normalized_wasserstein": overall_raw_mean_w,
        "target_raw_mean_normalized_wasserstein": target_raw_mean_w,
        "raw_feature_shifts": raw_shifts,
        "target_feature_shifts": target_shifts,
        "recommendation": recommendation,
        "rationale": rationale,
    }

    lines = [
        "# Observable preparation gap audit summary",
        "",
        f"- support_gap_results: `{Path(config.support_gap_results_path).resolve().as_posix()}`",
        f"- train_raw_dataset: `{Path(config.train_raw_dataset_path).resolve().as_posix()}`",
        f"- external_raw_dataset: `{Path(config.external_raw_dataset_path).resolve().as_posix()}`",
        "",
        "## Decision",
        "",
        f"- recommendation: `{recommendation}`",
        f"- rationale: {rationale}",
        f"- train_target_fraction: {train_target_fraction:.4f}",
        f"- external_target_fraction: {external_target_fraction:.4f}",
        f"- overall_raw_mean_normalized_wasserstein: {overall_raw_mean_w:.3f}",
        f"- target_raw_mean_normalized_wasserstein: {target_raw_mean_w:.3f}",
        "",
        "## Raw feature shifts",
        "",
    ]
    for label, payload in raw_shifts.items():
        lines.append(f"- {label}: w/IQR={payload['normalized_wasserstein']:.3f}, ks={payload['ks']:.3f}")
    lines.extend(["", "## Target-cell raw feature shifts", ""])
    for label, payload in target_shifts.items():
        lines.append(f"- {label}: w/IQR={payload['normalized_wasserstein']:.3f}, ks={payload['ks']:.3f}")

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / config.output_filename).write_text(json.dumps(results, indent=2), encoding="utf-8")
    (output_dir / config.summary_filename).write_text("\n".join(lines), encoding="utf-8")
    return results


def main(argv: list[str] | None = None) -> int:
    config = load_observable_preparation_gap_audit_config(argv)
    if not Path(config.support_gap_results_path).exists():
        defaults = default_observable_support_gap_audit_config()
        raise FileNotFoundError(
            f"Support gap results not found at {config.support_gap_results_path!r}. "
            f"Run python -m pta_sbi_hgnn.observable_support_gap_audit --output-dir {defaults.output_dir!r} first."
        )
    run_observable_preparation_gap_audit(config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
