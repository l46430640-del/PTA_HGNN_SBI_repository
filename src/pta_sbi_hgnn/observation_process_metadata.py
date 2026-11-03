from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import yaml


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return list(value)
    return [value]


def _count_bad_toa_reasons(entries: list[Any]) -> dict[str, int]:
    counter: Counter[str] = Counter()
    for entry in entries:
        if isinstance(entry, list) and len(entry) >= 4:
            counter[str(entry[3])] += 1
    return dict(sorted(counter.items()))


def _count_changelog_tags(entries: list[Any]) -> dict[str, int]:
    counter: Counter[str] = Counter()
    for entry in entries:
        text = str(entry)
        parts = text.split()
        if len(parts) >= 3 and parts[1].count(".") >= 1:
            counter[str(parts[2].rstrip(":"))] += 1
    return dict(sorted(counter.items()))


def parse_observation_process_config(path: str | Path) -> dict[str, Any]:
    payload = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    ignore = dict(payload.get("ignore", {}) or {})
    intermediate = dict(payload.get("intermediate-results", {}) or {})
    changelog = _as_list(payload.get("changelog"))
    toas = [str(item) for item in _as_list(payload.get("toas"))]
    bad_toa = _as_list(ignore.get("bad-toa"))
    bad_range = _as_list(ignore.get("bad-range"))
    return {
        "source": str(payload.get("source", "")),
        "timing_model": str(payload.get("timing-model", "")),
        "compare_model": str(payload.get("compare-model", "")),
        "toa_files": toas,
        "n_toa_files": int(len(toas)),
        "intermediate_excised_tim": str(intermediate.get("excised-tim", "")),
        "intermediate_noise_dir": str(intermediate.get("noise-dir", "")),
        "intermediate_compare_noise_dir": str(intermediate.get("compare-noise-dir", "")),
        "orphaned_rec": [str(item) for item in _as_list(ignore.get("orphaned-rec"))],
        "poor_febe": [str(item) for item in _as_list(ignore.get("poor-febe"))],
        "mjd_start": ignore.get("mjd-start"),
        "mjd_end": ignore.get("mjd-end"),
        "snr_cut": ignore.get("snr-cut"),
        "prob_outlier": ignore.get("prob-outlier"),
        "n_bad_toa": int(len(bad_toa)),
        "n_bad_range": int(len(bad_range)),
        "n_bad_file": int(len(_as_list(ignore.get("bad-file")))),
        "bad_toa_reason_counts": _count_bad_toa_reasons(bad_toa),
        "bad_range_entries": bad_range,
        "changelog_entries": [str(item) for item in changelog],
        "changelog_tag_counts": _count_changelog_tags(changelog),
    }


def build_observation_process_config_library(
    config_dir: str | Path,
    *,
    target_pulsars: list[str] | None = None,
) -> dict[str, Any]:
    root = Path(config_dir)
    templates: dict[str, Any] = {}
    for yaml_path in sorted(root.glob("*.yaml")):
        pulsar_name = yaml_path.name.split(".", 1)[0]
        if target_pulsars is not None and pulsar_name not in set(target_pulsars):
            continue
        templates[pulsar_name] = {
            "config_path": str(yaml_path),
            **parse_observation_process_config(yaml_path),
        }
    if not templates:
        raise ValueError("No observation-process config templates were found.")
    return {
        "source": "NANOGrav15yr_PulsarTiming_v2.1.0 narrowband/config YAML",
        "templates_by_pulsar": templates,
    }


def render_observation_process_config_summary(library: dict[str, Any]) -> str:
    templates = dict(library["templates_by_pulsar"])
    lines = [
        "# Observation Process Config Metadata Summary",
        "",
        f"- source: {library['source']}",
        f"- n_templates: {len(templates)}",
        "",
        "| pulsar | n_toa_files | n_bad_toa | n_bad_range | orphaned_rec | poor_febe |",
        "| --- | ---: | ---: | ---: | --- | --- |",
    ]
    for pulsar_name, template in sorted(templates.items()):
        lines.append(
            f"| {pulsar_name} | {template['n_toa_files']} | {template['n_bad_toa']} | {template['n_bad_range']} | "
            f"{','.join(template['orphaned_rec']) or '-'} | {','.join(template['poor_febe']) or '-'} |"
        )
    lines.extend(
        [
            "",
            "## Publicly Recoverable Metadata",
            "",
            "- TOA-file membership by backend/receiver/band",
            "- Explicit manual `bad-toa` excision lists and reason labels",
            "- Explicit `bad-range` windows and `poor-febe` / `orphaned-rec` declarations",
            "- Curation changelog entries describing major observation-process interventions",
            "",
            "## Still Missing From Public Release",
            "",
            "- Per-observation backend/receiver state logs",
            "- Campaign/outage calendars at event level",
            "- Full QC pipeline intermediate metrics for every excised or retained TOA",
            "- The internal `/nanograv/share/...` intermediate assets referenced by the YAML configs",
            "",
        ]
    )
    return "\n".join(lines)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="Build a compact library of public observation-process config metadata from NANOGrav timing YAMLs.")
    parser.add_argument(
        "--config-dir",
        default=str(
            root
            / "external_data"
            / "nanograv15yr"
            / "extracted"
            / "NANOGrav15yr_PulsarTiming_v2.1.0"
            / "narrowband"
            / "config"
        ),
    )
    parser.add_argument(
        "--output-dir",
        default=str(root / "outputs" / "real_observation_process_config_nanograv15yr"),
    )
    parser.add_argument(
        "--target-pulsars",
        nargs="*",
        default=["J0030+0451", "J0437-4715", "J1713+0747", "J1909-3744"],
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    library = build_observation_process_config_library(
        args.config_dir,
        target_pulsars=list(args.target_pulsars) if args.target_pulsars else None,
    )
    (output_dir / "observation_process_config_library.json").write_text(
        json.dumps(library, indent=2),
        encoding="utf-8",
    )
    (output_dir / "observation_process_config_summary.md").write_text(
        render_observation_process_config_summary(library),
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
