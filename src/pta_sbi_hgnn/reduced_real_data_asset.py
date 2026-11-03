from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TARGET_NAMES = ("beta", "phi_star", "m_eff")
DEFAULT_OUTPUT_DIR = ROOT / "outputs" / "reduced_real_data_inference_asset_nanograv15yr"
DEFAULT_FINAL_LIBRARY = (
    ROOT / "outputs" / "real_observation_history_nanograv15yr" / "real_observation_history_library.json"
)
DEFAULT_PROCESS_LIBRARY = (
    ROOT / "outputs" / "real_observation_process_nanograv15yr" / "real_observation_history_library.json"
)
DEFAULT_CONFIG_LIBRARY = (
    ROOT
    / "outputs"
    / "real_observation_process_config_nanograv15yr"
    / "observation_process_config_library.json"
)
DEFAULT_BLOCKER_SUMMARY = (
    ROOT
    / "outputs"
    / "observation_process_metadata_blocker_20260422"
    / "observation_process_metadata_blocker_summary.md"
)


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _extract_missing_metadata(blocker_summary_text: str) -> list[str]:
    lines = blocker_summary_text.splitlines()
    missing: list[str] = []
    in_missing_section = False
    for raw_line in lines:
        line = raw_line.strip()
        if line.startswith("## "):
            in_missing_section = line == "## What Is Still Missing"
            continue
        if in_missing_section and line.startswith("- "):
            missing.append(line[2:].strip())
    return missing


def _summarize_pulsar(
    pulsar_name: str,
    final_template: dict[str, Any],
    process_template: dict[str, Any],
    config_template: dict[str, Any],
) -> dict[str, Any]:
    return {
        "pulsar_name": pulsar_name,
        "final_grouped_toas": int(final_template.get("n_grouped_toas", 0)),
        "final_unique_epochs": int(final_template.get("n_unique_epochs", 0)),
        "final_raw_span_days": float(final_template.get("raw_span_days", 0.0)),
        "process_initial_raw_toas": int(process_template.get("n_initial_raw_toas", 0)),
        "process_grouped_valid_toas": int(process_template.get("n_grouped_valid_toas", 0)),
        "process_grouped_excised_toas": int(process_template.get("n_grouped_excised_toas", 0)),
        "config_n_toa_files": int(config_template.get("n_toa_files", 0)),
        "config_n_bad_toa": int(config_template.get("n_bad_toa", 0)),
        "config_n_bad_range": int(config_template.get("n_bad_range", 0)),
        "orphaned_rec": [str(item) for item in config_template.get("orphaned_rec", [])],
        "poor_febe": [str(item) for item in config_template.get("poor_febe", [])],
        "aggregate_cut_reason_counts": {
            str(key): int(value)
            for key, value in dict(process_template.get("aggregate_cut_reason_counts", {})).items()
        },
        "bad_toa_reason_counts": {
            str(key): int(value) for key, value in dict(config_template.get("bad_toa_reason_counts", {})).items()
        },
        "source_final_tim_path": str(final_template.get("source_tim_path") or final_template.get("source_final_tim_path") or ""),
        "source_excise_tim_path": str(process_template.get("source_excise_tim_path") or ""),
        "source_config_path": str(config_template.get("config_path") or ""),
    }


def build_reduced_real_data_inference_asset(
    *,
    final_library_path: Path = DEFAULT_FINAL_LIBRARY,
    process_library_path: Path = DEFAULT_PROCESS_LIBRARY,
    config_library_path: Path = DEFAULT_CONFIG_LIBRARY,
    blocker_summary_path: Path = DEFAULT_BLOCKER_SUMMARY,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    target_names: tuple[str, ...] = DEFAULT_TARGET_NAMES,
) -> dict[str, Any]:
    final_library = _load_json(final_library_path)
    process_library = _load_json(process_library_path)
    config_library = _load_json(config_library_path)
    blocker_summary_text = blocker_summary_path.read_text(encoding="utf-8")

    final_templates = dict(final_library.get("templates_by_pulsar", {}))
    process_templates = dict(process_library.get("templates_by_pulsar", {}))
    config_templates = dict(config_library.get("templates_by_pulsar", {}))

    common_pulsars = sorted(set(final_templates) & set(process_templates) & set(config_templates))
    pulsar_summaries = [
        _summarize_pulsar(
            pulsar_name,
            final_templates[pulsar_name],
            process_templates[pulsar_name],
            config_templates[pulsar_name],
        )
        for pulsar_name in common_pulsars
    ]

    missing_metadata = _extract_missing_metadata(blocker_summary_text)
    readiness = {
        "has_final_history_templates": bool(common_pulsars),
        "has_initial_excise_process_templates": bool(common_pulsars),
        "has_public_process_config_metadata": bool(common_pulsars),
        "has_event_level_backend_logs": False,
        "has_campaign_outage_calendars": False,
        "has_full_qc_intermediate_metrics": False,
        "has_nonretained_observation_opportunity_log": False,
    }
    readiness["public_release_reduced_inference_ready"] = all(
        readiness[key]
        for key in (
            "has_final_history_templates",
            "has_initial_excise_process_templates",
            "has_public_process_config_metadata",
            "has_event_level_backend_logs",
            "has_campaign_outage_calendars",
            "has_full_qc_intermediate_metrics",
            "has_nonretained_observation_opportunity_log",
        )
    )

    manifest = {
        "asset_name": "public_release_reduced_real_data_inference_asset",
        "release": "NANOGrav15yr_PulsarTiming_v2.1.0",
        "headline_target_names": list(target_names),
        "supplementary_only_targets": ["M_BH_max", "b_BH"],
        "source_libraries": {
            "final_history": str(final_library_path),
            "process_history": str(process_library_path),
            "process_config": str(config_library_path),
            "blocker_summary": str(blocker_summary_path),
        },
        "n_common_pulsars": len(common_pulsars),
        "pulsars": pulsar_summaries,
        "missing_public_metadata": missing_metadata,
        "readiness": readiness,
        "scientific_decision": (
            "Asset package can be constructed from the public release, "
            "but the release is not yet sufficient for reduced real-data inference."
            if not readiness["public_release_reduced_inference_ready"]
            else "Public release is sufficient for reduced real-data inference."
        ),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "reduced_real_data_asset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    table_lines = [
        "| pulsar | final_grouped_toas | final_unique_epochs | process_valid | process_excised | config_toa_files | bad_toa | bad_range |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for item in pulsar_summaries:
        table_lines.append(
            f"| {item['pulsar_name']} | {item['final_grouped_toas']} | {item['final_unique_epochs']} | "
            f"{item['process_grouped_valid_toas']} | {item['process_grouped_excised_toas']} | "
            f"{item['config_n_toa_files']} | {item['config_n_bad_toa']} | {item['config_n_bad_range']} |"
        )

    summary_lines = [
        "# Reduced Real-Data Inference Asset Summary",
        "",
        "## Scope",
        "",
        "This asset packages the public-release inputs that would be used by any future reduced real-data inference.",
        "",
        f"- release: `{manifest['release']}`",
        f"- headline targets: `{', '.join(target_names)}`",
        "- supplementary-only targets: `M_BH_max`, `b_BH`",
        "",
        "## Public Inputs Included",
        "",
        f"- final clean history library: `{final_library_path}`",
        f"- initial/excise process library: `{process_library_path}`",
        f"- public process-config library: `{config_library_path}`",
        f"- blocker summary: `{blocker_summary_path}`",
        "",
        "## Common Pulsar Subset",
        "",
        f"- n_common_pulsars: `{len(common_pulsars)}`",
        "",
        *table_lines,
        "",
        "## Readiness Decision",
        "",
        f"- public_release_reduced_inference_ready: `{int(readiness['public_release_reduced_inference_ready'])}`",
        f"- has_final_history_templates: `{int(readiness['has_final_history_templates'])}`",
        f"- has_initial_excise_process_templates: `{int(readiness['has_initial_excise_process_templates'])}`",
        f"- has_public_process_config_metadata: `{int(readiness['has_public_process_config_metadata'])}`",
        f"- has_event_level_backend_logs: `{int(readiness['has_event_level_backend_logs'])}`",
        f"- has_campaign_outage_calendars: `{int(readiness['has_campaign_outage_calendars'])}`",
        f"- has_full_qc_intermediate_metrics: `{int(readiness['has_full_qc_intermediate_metrics'])}`",
        f"- has_nonretained_observation_opportunity_log: `{int(readiness['has_nonretained_observation_opportunity_log'])}`",
        "",
        "## Missing Public Metadata",
        "",
        *[f"- {item}" for item in missing_metadata],
        "",
        "## Scientific Decision",
        "",
        manifest["scientific_decision"],
        "",
        "## Next Allowed Step",
        "",
        "Do not start reduced real-data inference from the public release yet.",
        "Only proceed if deeper observation-process metadata becomes available or if the project is explicitly reframed as a public-release ceiling result.",
        "",
    ]
    summary_path = output_dir / "reduced_real_data_asset_summary.md"
    summary_path.write_text("\n".join(summary_lines), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Package a public-release reduced real-data inference asset.")
    parser.add_argument("--final-library", type=str, default=str(DEFAULT_FINAL_LIBRARY))
    parser.add_argument("--process-library", type=str, default=str(DEFAULT_PROCESS_LIBRARY))
    parser.add_argument("--config-library", type=str, default=str(DEFAULT_CONFIG_LIBRARY))
    parser.add_argument("--blocker-summary", type=str, default=str(DEFAULT_BLOCKER_SUMMARY))
    parser.add_argument("--output-dir", type=str, default=str(DEFAULT_OUTPUT_DIR))
    args = parser.parse_args()

    build_reduced_real_data_inference_asset(
        final_library_path=Path(args.final_library),
        process_library_path=Path(args.process_library),
        config_library_path=Path(args.config_library),
        blocker_summary_path=Path(args.blocker_summary),
        output_dir=Path(args.output_dir),
    )


if __name__ == "__main__":
    main()
