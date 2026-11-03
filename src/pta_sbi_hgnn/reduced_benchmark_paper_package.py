from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from .plot_style import apply_paper_style, color_for, identity_line, save_figure, style_axis


ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = ROOT / "outputs" / "paper_reduced_benchmark_package_20260423"
apply_paper_style()

INTERNAL_RESULT_PATH = ROOT / "outputs" / "sbi_reduced_astrophysical_mainline" / "sbi_reduced_results.json"
EXTERNAL_RESULT_PATH = ROOT / "outputs" / "sbi_reduced_external_test_wsl_256_mainline" / "external_test_results.json"
EXTERNAL_DATASET_PATH = ROOT / "outputs" / "residual_v1_realism_wsl_test_256" / "residual_v1_pilot_dataset.npz"
CHAIN_AUDIT_PATH = ROOT / "outputs" / "observable_chain_audit_mainline" / "observable_chain_audit_results.json"

REALISM_RESULT_PATHS = {
    "random_mask_v1": ROOT / "outputs" / "preparation_realism_mask_validation_wsl_v1" / "preparation_realism_validation_results.json",
    "structured_mask_v2": ROOT / "outputs" / "preparation_realism_mask_validation_wsl_v2" / "preparation_realism_validation_results.json",
    "history_mask_v1": ROOT / "outputs" / "preparation_realism_history_validation_wsl_v1" / "preparation_realism_validation_results.json",
    "real_final_history_v1": ROOT / "outputs" / "preparation_realism_realmeta_validation_wsl_v1_campaign30d_64" / "preparation_realism_validation_results.json",
    "tim_processmeta_v1": ROOT / "outputs" / "preparation_realism_processmeta_validation_wsl_v1_64" / "preparation_realism_validation_results.json",
}


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_csv(path: Path, header: list[str], rows: list[list[Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def _write_markdown_table(path: Path, header: list[str], rows: list[list[Any]]) -> None:
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join("---" for _ in header) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(item) for item in row) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _plot_recovered_vs_truth(external_result: dict[str, Any], output_path: Path) -> None:
    target_names = external_result["target_names"]
    truth = np.asarray(external_result["posterior_examples"]["truth"], dtype=float)
    posterior_mean = np.asarray(external_result["posterior_examples"]["posterior_mean"], dtype=float)

    fig, axes = plt.subplots(1, len(target_names), figsize=(3.8 * len(target_names), 3.4), constrained_layout=True)
    if len(target_names) == 1:
        axes = [axes]
    for index, (ax, target_name) in enumerate(zip(axes, target_names)):
        x = truth[:, index]
        y = posterior_mean[:, index]
        ax.scatter(x, y, s=13, alpha=0.60, color=color_for("effective"), edgecolor="none", rasterized=True)
        min_v = float(min(np.min(x), np.min(y)))
        max_v = float(max(np.max(x), np.max(y)))
        identity_line(ax, min_v, max_v)
        ax.set_title(target_name)
        ax.set_xlabel("Truth")
        ax.set_ylabel("Posterior mean")
        style_axis(ax)
    fig.suptitle("Figure A. Reduced Inference Benchmark: recovered vs truth on ext256")
    save_figure(fig, output_path)


def _select_representative_indices(truth: np.ndarray, posterior_mean: np.ndarray, posterior_std: np.ndarray) -> list[int]:
    abs_z = np.abs((posterior_mean - truth) / np.clip(posterior_std, 1.0e-12, None))
    selected = [
        int(np.argmin(np.mean(abs_z, axis=1))),
        int(np.argmax(abs_z[:, 0])),
        int(np.argmax(abs_z[:, 1])),
        int(np.argmax(abs_z[:, 2])),
    ]
    deduped: list[int] = []
    for index in selected:
        if index not in deduped:
            deduped.append(index)
    while len(deduped) < 4:
        for candidate in np.argsort(np.mean(abs_z, axis=1)).tolist():
            if candidate not in deduped:
                deduped.append(int(candidate))
            if len(deduped) == 4:
                break
    return deduped[:4]


def _plot_representative_gallery(external_result: dict[str, Any], output_path: Path) -> list[dict[str, Any]]:
    dataset = np.load(EXTERNAL_DATASET_PATH, allow_pickle=False)
    sample_ids = [str(item) for item in dataset["sample_ids"].tolist()]
    target_names = external_result["target_names"]
    truth = np.asarray(external_result["posterior_examples"]["truth"], dtype=float)
    posterior_mean = np.asarray(external_result["posterior_examples"]["posterior_mean"], dtype=float)
    posterior_std = np.asarray(external_result["posterior_examples"]["posterior_std"], dtype=float)
    chosen = _select_representative_indices(truth, posterior_mean, posterior_std)
    labels = ["best_joint", "worst_beta", "worst_phi_star", "worst_m_eff"]

    fig, axes = plt.subplots(1, 4, figsize=(13.2, 3.8), sharey=True, constrained_layout=True)
    report: list[dict[str, Any]] = []
    y = np.arange(len(target_names))
    for ax, index, label in zip(axes, chosen, labels):
        truth_row = truth[index]
        mean_row = posterior_mean[index]
        std_row = posterior_std[index]
        ax.errorbar(mean_row, y, xerr=std_row, fmt="o", color=color_for("effective"), capsize=2.5, label="posterior mean +/- std")
        ax.scatter(truth_row, y, marker="x", s=42, color=color_for("external"), label="truth")
        ax.set_title(f"{label}\n{sample_ids[index]}")
        ax.set_yticks(y)
        ax.set_yticklabels(target_names)
        style_axis(ax, grid=False, xgrid=True)
        report.append(
            {
                "label": label,
                "sample_index": int(index),
                "sample_id": sample_ids[index],
            }
        )
    axes[0].legend(loc="best", fontsize=8)
    fig.suptitle("Figure B. Representative posterior gallery on ext256")
    save_figure(fig, output_path)
    return report


def _plot_failure_regime(chain_audit: dict[str, Any], output_path: Path) -> None:
    groups = ["head_mass_failure", "b_BH_failure", "mixed_failure"]
    blocks = ["angular_physics_features", "systematics_observable_features", "cadence_summary", "bridge_summary"]
    pretty_blocks = ["angular", "systematics", "cadence", "bridge"]
    shared = chain_audit["train_external_alignment"]["shared_block_auc"]

    fig, axes = plt.subplots(1, len(groups), figsize=(12.0, 3.6), sharey=True, constrained_layout=True)
    colors = [color_for("beta"), "#7E57C2", color_for("phi_eff"), color_for("m_eff")]
    for ax, group in zip(axes, groups):
        values = [float(shared[block][group]["external_auc"]) for block in blocks]
        ax.bar(pretty_blocks, values, color=colors)
        ax.set_ylim(0.45, 0.9)
        ax.set_title(group.replace("_", "\n"))
        ax.set_ylabel("external AUC")
        style_axis(ax, grid=False, ygrid=True)
    fig.suptitle("Figure C. Failure typology and observable regime sensitivity")
    save_figure(fig, output_path)


def _plot_realism_ceiling(realism_rows: list[dict[str, Any]], output_path: Path) -> None:
    labels = [row["route"] for row in realism_rows]
    coverage = [row["covered_external_failure_fraction"] for row in realism_rows]
    toa_valid = [row["toa_valid_fraction_w_iqr"] for row in realism_rows]
    toa_counts = [row["toa_counts_mean_w_iqr"] for row in realism_rows]

    fig, axes = plt.subplots(1, 3, figsize=(12.8, 3.8), constrained_layout=True)
    axes[0].bar(labels, coverage, color=color_for("m_eff"))
    axes[0].set_title("target-cell coverage")
    axes[0].set_ylabel("covered external failure fraction")
    axes[0].tick_params(axis="x", rotation=35)

    axes[1].bar(labels, toa_valid, color=color_for("phi_eff"))
    axes[1].axhline(0.5718128789409809, linestyle="--", color="black", linewidth=1.0, label="supportfix_v1 ref")
    axes[1].set_title("toa_valid_fraction weighted shift")
    axes[1].set_ylabel("w/IQR")
    axes[1].tick_params(axis="x", rotation=35)
    axes[1].legend(fontsize=8)

    axes[2].bar(labels, toa_counts, color=color_for("beta"))
    axes[2].axhline(0.2949303949041092, linestyle="--", color="black", linewidth=1.0, label="supportfix_v1 ref")
    axes[2].set_title("toa_counts_mean weighted shift")
    axes[2].set_ylabel("w/IQR")
    axes[2].tick_params(axis="x", rotation=35)
    axes[2].legend(fontsize=8)

    fig.suptitle("Figure D. Observation-process realism ceiling")
    for ax in axes:
        style_axis(ax, grid=False, ygrid=True)
    save_figure(fig, output_path)


def _build_reduced_summary_rows(internal_result: dict[str, Any], external_result: dict[str, Any]) -> list[list[Any]]:
    rows: list[list[Any]] = []
    for index, target_name in enumerate(internal_result["target_names"]):
        rows.append(
            [
                target_name,
                f"{internal_result['results']['posterior_mean_mae'][index]:.6e}",
                f"{internal_result['results']['empirical_coverage']['0.9'][index]:.3f}",
                f"{external_result['results']['posterior_mean_mae'][index]:.6e}",
                f"{external_result['results']['empirical_coverage']['0.9'][index]:.3f}",
            ]
        )
    return rows


def _build_realism_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for route_name, path in REALISM_RESULT_PATHS.items():
        payload = _load_json(path)
        rows.append(
            {
                "route": route_name,
                "covered_external_failure_fraction": float(payload["target_coverage"]["covered_external_failure_fraction"]),
                "toa_valid_fraction_w_iqr": float(payload["candidate_weighted_raw_shift"]["toa_valid_fraction"]),
                "toa_counts_mean_w_iqr": float(payload["candidate_weighted_raw_shift"]["toa_counts_mean"]),
                "truth_drift_small": bool(payload["truth_shift"]["overall_small"]),
                "overall_pass": bool(payload["gate"]["overall_pass"]),
            }
        )
    return rows


def _write_summary_markdown(
    output_path: Path,
    representative_samples: list[dict[str, Any]],
    realism_rows: list[dict[str, Any]],
) -> None:
    lines = [
        "# Reduced Benchmark Paper Package",
        "",
        "## Verdict",
        "",
        "`beta + phi_star + m_eff` 已经形成论文级 headline result package 的最小证据闭环。",
        "",
        "## Included Figures",
        "",
        "- Figure A: `figure_A_recovered_vs_truth_ext256.png`",
        "- Figure B: `figure_B_representative_gallery_ext256.png`",
        "- Figure C: `figure_C_failure_regime_auc.png`",
        "- Figure D: `figure_D_realism_ceiling.png`",
        "",
        "## Included Tables",
        "",
        "- Table 1: `table_1_reduced_benchmark_summary.md` / `.csv`",
        "- Table 2: `table_2_realism_ceiling_summary.md` / `.csv`",
        "",
        "## Representative Samples Used In Figure B",
        "",
    ]
    for item in representative_samples:
        lines.append(f"- {item['label']}: `{item['sample_id']}` (index={item['sample_index']})")
    lines.extend(["", "## Realism Ceiling Routes Included In Figure D", ""])
    for row in realism_rows:
        lines.append(
            f"- `{row['route']}`: coverage={row['covered_external_failure_fraction']:.3f}, "
            f"toa_valid_fraction_w/IQR={row['toa_valid_fraction_w_iqr']:.3f}, "
            f"toa_counts_mean_w/IQR={row['toa_counts_mean_w_iqr']:.3f}, "
            f"truth_drift_small={int(row['truth_drift_small'])}, pass={int(row['overall_pass'])}"
        )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    internal_result = _load_json(INTERNAL_RESULT_PATH)
    external_result = _load_json(EXTERNAL_RESULT_PATH)
    chain_audit = _load_json(CHAIN_AUDIT_PATH)
    realism_rows = _build_realism_rows()

    _plot_recovered_vs_truth(external_result, OUTPUT_DIR / "figure_A_recovered_vs_truth_ext256.png")
    representative_samples = _plot_representative_gallery(external_result, OUTPUT_DIR / "figure_B_representative_gallery_ext256.png")
    _plot_failure_regime(chain_audit, OUTPUT_DIR / "figure_C_failure_regime_auc.png")
    _plot_realism_ceiling(realism_rows, OUTPUT_DIR / "figure_D_realism_ceiling.png")

    table1_header = ["target", "internal_mae", "internal_cov90", "external_mae", "external_cov90"]
    table1_rows = _build_reduced_summary_rows(internal_result, external_result)
    _write_csv(OUTPUT_DIR / "table_1_reduced_benchmark_summary.csv", table1_header, table1_rows)
    _write_markdown_table(OUTPUT_DIR / "table_1_reduced_benchmark_summary.md", table1_header, table1_rows)

    table2_header = [
        "route",
        "covered_external_failure_fraction",
        "toa_valid_fraction_w_iqr",
        "toa_counts_mean_w_iqr",
        "truth_drift_small",
        "overall_pass",
    ]
    table2_rows = [
        [
            row["route"],
            f"{row['covered_external_failure_fraction']:.3f}",
            f"{row['toa_valid_fraction_w_iqr']:.3f}",
            f"{row['toa_counts_mean_w_iqr']:.3f}",
            int(row["truth_drift_small"]),
            int(row["overall_pass"]),
        ]
        for row in realism_rows
    ]
    _write_csv(OUTPUT_DIR / "table_2_realism_ceiling_summary.csv", table2_header, table2_rows)
    _write_markdown_table(OUTPUT_DIR / "table_2_realism_ceiling_summary.md", table2_header, table2_rows)

    package_manifest = {
        "figure_files": [
            "figure_A_recovered_vs_truth_ext256.png",
            "figure_B_representative_gallery_ext256.png",
            "figure_C_failure_regime_auc.png",
            "figure_D_realism_ceiling.png",
        ],
        "table_files": [
            "table_1_reduced_benchmark_summary.csv",
            "table_1_reduced_benchmark_summary.md",
            "table_2_realism_ceiling_summary.csv",
            "table_2_realism_ceiling_summary.md",
        ],
        "source_results": {
            "internal_reduced_benchmark": str(INTERNAL_RESULT_PATH),
            "external_reduced_benchmark": str(EXTERNAL_RESULT_PATH),
            "observable_chain_audit": str(CHAIN_AUDIT_PATH),
            "realism_routes": {key: str(value) for key, value in REALISM_RESULT_PATHS.items()},
        },
    }
    (OUTPUT_DIR / "package_manifest.json").write_text(json.dumps(package_manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_summary_markdown(OUTPUT_DIR / "paper_package_summary.md", representative_samples, realism_rows)
    print(json.dumps({"output_dir": str(OUTPUT_DIR)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
