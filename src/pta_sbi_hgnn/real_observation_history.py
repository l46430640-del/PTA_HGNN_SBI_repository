from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np


def _parse_tim_flags(tokens: list[str]) -> dict[str, str]:
    flags: dict[str, str] = {}
    index = 0
    while index < len(tokens):
        token = str(tokens[index])
        if not token.startswith("-"):
            index += 1
            continue
        if index + 1 >= len(tokens):
            break
        flags[token] = str(tokens[index + 1])
        index += 2
    return flags


def parse_tempo2_tim_file(path: str | Path) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for raw_line in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("C ") or line.startswith("#") or line.startswith("FORMAT"):
            continue
        tokens = line.split()
        if len(tokens) < 5:
            continue
        flags = _parse_tim_flags(tokens[5:])
        entries.append(
            {
                "filename": str(tokens[0]),
                "frequency_mhz": float(tokens[1]),
                "mjd": float(tokens[2]),
                "uncertainty_us": float(tokens[3]),
                "site": str(tokens[4]),
                "flags": flags,
                "frontend_backend": str(flags.get("-f", "")),
                "frontend": str(flags.get("-fe", "")),
                "backend": str(flags.get("-be", "")),
            }
        )
    return entries


def _canonical_pulsar_name(tim_path: Path) -> str:
    name = tim_path.name
    if "_PINT_" in name:
        name = name.split("_PINT_", 1)[0]
    elif name.endswith(".nb_excise.tim"):
        name = name[: -len(".nb_excise.tim")]
    elif name.endswith(".wb_excise.tim"):
        name = name[: -len(".wb_excise.tim")]
    elif "." in name:
        name = name.split(".", 1)[0]
    if name.endswith("ao") or name.endswith("gbt"):
        trimmed = name[:-2]
        if trimmed:
            return trimmed
    return name


def _group_tim_paths_by_pulsar(tim_dir: Path) -> dict[str, list[Path]]:
    grouped: dict[str, list[Path]] = defaultdict(list)
    for tim_path in sorted(tim_dir.glob("*.tim")):
        grouped[_canonical_pulsar_name(tim_path)].append(tim_path)
    return grouped


def _select_primary_tim_paths(tim_dir: Path) -> dict[str, Path]:
    grouped = _group_tim_paths_by_pulsar(tim_dir)
    selected: dict[str, Path] = {}
    for pulsar_name, paths in grouped.items():
        exact = [
            path
            for path in paths
            if path.name.startswith(f"{pulsar_name}_PINT_")
            or path.name.startswith(f"{pulsar_name}.")
        ]
        selected[pulsar_name] = sorted(exact or paths)[-1]
    return selected


def _group_real_toas(
    entries: list[dict[str, Any]],
    *,
    rounding_digits: int = 4,
    time_bin_days: float = 0.0,
) -> dict[str, Any]:
    grouped: dict[tuple[float | int, str], list[dict[str, Any]]] = defaultdict(list)
    mjd0 = min(float(entry["mjd"]) for entry in entries)
    for entry in entries:
        if float(time_bin_days) > 0.0:
            key = int((float(entry["mjd"]) - mjd0) // float(time_bin_days))
        else:
            key = round(float(entry["mjd"]), int(rounding_digits))
        grouped[(key, "campaign_bin")].append(entry)

    records: list[dict[str, Any]] = []
    for (_, instrument), members in grouped.items():
        mjd = float(np.median([float(member["mjd"]) for member in members]))
        frequency_mhz = float(np.median([float(member["frequency_mhz"]) for member in members]))
        bandwidth_mhz = float(
            np.median(
                [
                    float(member["flags"].get("-bw", 0.0))
                    for member in members
                    if str(member["flags"].get("-bw", "")).strip()
                ]
                or [0.0]
            )
        )
        records.append(
            {
                "mjd": mjd,
                "frequency_mhz": frequency_mhz,
                "bandwidth_mhz": bandwidth_mhz,
                "instrument": instrument,
                "n_raw_toas": int(len(members)),
                "site": str(members[0]["site"]),
            }
        )

    records = sorted(records, key=lambda item: (float(item["mjd"]), float(item["frequency_mhz"])))
    mjd = np.asarray([float(item["mjd"]) for item in records], dtype=float)
    frequency_mhz = np.asarray([float(item["frequency_mhz"]) for item in records], dtype=float)
    if mjd.size == 0:
        raise ValueError("No valid TOA rows were parsed from the timing file.")
    if mjd.size == 1 or float(mjd[-1] - mjd[0]) <= 0.0:
        normalized_mjd = np.zeros_like(mjd)
    else:
        normalized_mjd = (mjd - float(mjd[0])) / float(mjd[-1] - mjd[0])
    unique_epochs = np.unique(np.round(mjd, decimals=rounding_digits))
    epoch_diffs = np.diff(unique_epochs) if unique_epochs.size > 1 else np.asarray([], dtype=float)
    return {
        "normalized_toa_mjd": normalized_mjd.tolist(),
        "observing_frequency_mhz": frequency_mhz.tolist(),
        "nominal_band_center_mhz": frequency_mhz.tolist(),
        "raw_span_days": float(mjd[-1] - mjd[0]),
        "n_grouped_toas": int(mjd.size),
        "n_unique_epochs": int(unique_epochs.size),
        "mean_epoch_cadence_days": float(np.mean(epoch_diffs)) if epoch_diffs.size > 0 else 0.0,
        "records": records,
    }


def _group_process_toas(
    entries: list[dict[str, Any]],
    *,
    rounding_digits: int = 4,
    time_bin_days: float = 30.0,
) -> dict[str, Any]:
    grouped: dict[tuple[int | float, str], list[dict[str, Any]]] = defaultdict(list)
    mjd0 = min(float(entry["mjd"]) for entry in entries)
    for entry in entries:
        if float(time_bin_days) > 0.0:
            key = int((float(entry["mjd"]) - mjd0) // float(time_bin_days))
        else:
            key = round(float(entry["mjd"]), int(rounding_digits))
        instrument = str(entry.get("frontend_backend", "") or entry.get("frontend", "") or "unknown")
        grouped[(key, instrument)].append(entry)

    records: list[dict[str, Any]] = []
    for (_, instrument), members in grouped.items():
        mjd = float(np.median([float(member["mjd"]) for member in members]))
        frequency_mhz = float(np.median([float(member["frequency_mhz"]) for member in members]))
        bandwidth_mhz = float(
            np.median(
                [
                    float(member["flags"].get("-bw", 0.0))
                    for member in members
                    if str(member["flags"].get("-bw", "")).strip()
                ]
                or [0.0]
            )
        )
        cut_reason_counts: dict[str, int] = defaultdict(int)
        n_valid_toas = 0
        for member in members:
            cut_reason = str(member["flags"].get("-cut", "")).strip()
            if cut_reason:
                cut_reason_counts[cut_reason] += 1
            else:
                n_valid_toas += 1
        n_raw_toas = int(len(members))
        n_excised_toas = int(n_raw_toas - n_valid_toas)
        valid_fraction = float(n_valid_toas / max(n_raw_toas, 1))
        dominant_cut_reason = ""
        if cut_reason_counts:
            dominant_cut_reason = max(sorted(cut_reason_counts), key=lambda item: cut_reason_counts[item])
        records.append(
            {
                "mjd": mjd,
                "frequency_mhz": frequency_mhz,
                "bandwidth_mhz": bandwidth_mhz,
                "instrument": instrument,
                "site": str(members[0]["site"]),
                "n_raw_toas": n_raw_toas,
                "n_valid_toas": n_valid_toas,
                "n_excised_toas": n_excised_toas,
                "valid_fraction": valid_fraction,
                "cut_reason_counts": dict(sorted(cut_reason_counts.items())),
                "dominant_cut_reason": dominant_cut_reason,
            }
        )

    records = sorted(records, key=lambda item: (float(item["mjd"]), float(item["frequency_mhz"])))
    mjd = np.asarray([float(item["mjd"]) for item in records], dtype=float)
    frequency_mhz = np.asarray([float(item["frequency_mhz"]) for item in records], dtype=float)
    valid_probabilities = np.asarray([float(item["valid_fraction"]) for item in records], dtype=float)
    if mjd.size == 0:
        raise ValueError("No grouped process records could be built from the excise timing file.")
    if mjd.size == 1 or float(mjd[-1] - mjd[0]) <= 0.0:
        normalized_mjd = np.zeros_like(mjd)
    else:
        normalized_mjd = (mjd - float(mjd[0])) / float(mjd[-1] - mjd[0])
    unique_epochs = np.unique(np.round(mjd, decimals=rounding_digits))
    epoch_diffs = np.diff(unique_epochs) if unique_epochs.size > 1 else np.asarray([], dtype=float)
    return {
        "normalized_toa_mjd": normalized_mjd.tolist(),
        "observing_frequency_mhz": frequency_mhz.tolist(),
        "nominal_band_center_mhz": frequency_mhz.tolist(),
        "valid_probabilities": valid_probabilities.tolist(),
        "raw_span_days": float(mjd[-1] - mjd[0]),
        "n_grouped_toas": int(mjd.size),
        "n_unique_epochs": int(unique_epochs.size),
        "mean_epoch_cadence_days": float(np.mean(epoch_diffs)) if epoch_diffs.size > 0 else 0.0,
        "records": records,
    }


def build_real_observation_history_library(
    tim_dir: str | Path,
    *,
    target_pulsars: list[str] | None = None,
    rounding_digits: int = 4,
    time_bin_days: float = 0.0,
) -> dict[str, Any]:
    tim_root = Path(tim_dir)
    selected = _select_primary_tim_paths(tim_root)
    if target_pulsars is not None:
        selected = {name: path for name, path in selected.items() if name in set(target_pulsars)}
    templates: dict[str, Any] = {}
    for pulsar_name, tim_path in sorted(selected.items()):
        entries = parse_tempo2_tim_file(tim_path)
        grouped = _group_real_toas(entries, rounding_digits=rounding_digits, time_bin_days=time_bin_days)
        templates[pulsar_name] = {
            "pulsar_name": pulsar_name,
            "source_tim_path": str(tim_path),
            **grouped,
        }
    if not templates:
        raise ValueError("No real observation-history templates were built.")
    return {
        "source": "NANOGrav15yr_PulsarTiming_v2.1.0 narrowband tim",
        "rounding_digits": int(rounding_digits),
        "time_bin_days": float(time_bin_days),
        "templates_by_pulsar": templates,
    }


def build_real_observation_process_library(
    *,
    final_tim_dir: str | Path,
    excise_tim_dir: str | Path,
    initial_tim_dir: str | Path,
    target_pulsars: list[str] | None = None,
    rounding_digits: int = 4,
    time_bin_days: float = 30.0,
) -> dict[str, Any]:
    final_selected = _select_primary_tim_paths(Path(final_tim_dir))
    excise_selected = _select_primary_tim_paths(Path(excise_tim_dir))
    initial_grouped = _group_tim_paths_by_pulsar(Path(initial_tim_dir))
    if target_pulsars is not None:
        target_set = set(target_pulsars)
        excise_selected = {name: path for name, path in excise_selected.items() if name in target_set}
    templates: dict[str, Any] = {}
    for pulsar_name, excise_path in sorted(excise_selected.items()):
        excise_entries = parse_tempo2_tim_file(excise_path)
        grouped = _group_process_toas(excise_entries, rounding_digits=rounding_digits, time_bin_days=time_bin_days)
        final_entries = parse_tempo2_tim_file(final_selected[pulsar_name]) if pulsar_name in final_selected else []
        initial_paths = list(initial_grouped.get(pulsar_name, []))
        initial_rows = 0
        for initial_path in initial_paths:
            initial_rows += len(parse_tempo2_tim_file(initial_path))
        grouped_records = list(grouped["records"])
        n_valid_grouped = int(sum(int(record["n_valid_toas"]) for record in grouped_records))
        n_excised_grouped = int(sum(int(record["n_excised_toas"]) for record in grouped_records))
        aggregate_cut_counts: dict[str, int] = defaultdict(int)
        for record in grouped_records:
            for cut_reason, count in dict(record["cut_reason_counts"]).items():
                aggregate_cut_counts[str(cut_reason)] += int(count)
        templates[pulsar_name] = {
            "template_kind": "process_excise_grouped_v1",
            "pulsar_name": pulsar_name,
            "source_excise_tim_path": str(excise_path),
            "source_final_tim_path": str(final_selected.get(pulsar_name, "")),
            "source_initial_tim_paths": [str(path) for path in sorted(initial_paths)],
            "n_initial_raw_toas": int(initial_rows),
            "n_excise_rows": int(len(excise_entries)),
            "n_final_clean_toas": int(len(final_entries)),
            "n_grouped_valid_toas": n_valid_grouped,
            "n_grouped_excised_toas": n_excised_grouped,
            "aggregate_cut_reason_counts": dict(sorted(aggregate_cut_counts.items())),
            **grouped,
        }
    if not templates:
        raise ValueError("No real observation-process templates were built.")
    return {
        "source": "NANOGrav15yr_PulsarTiming_v2.1.0 narrowband alternate/tim initial+excise",
        "rounding_digits": int(rounding_digits),
        "time_bin_days": float(time_bin_days),
        "templates_by_pulsar": templates,
    }


def _render_summary(library: dict[str, Any]) -> str:
    templates = dict(library["templates_by_pulsar"])
    lines = [
        "# Real Observation History Library",
        "",
        f"- source: {library['source']}",
        f"- n_templates: {len(templates)}",
        "",
        "| pulsar | grouped_toas | unique_epochs | raw_span_days | mean_epoch_cadence_days |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for pulsar_name, template in sorted(templates.items()):
        row = (
            f"| {pulsar_name} | {template['n_grouped_toas']} | {template['n_unique_epochs']} | "
            f"{template['raw_span_days']:.1f} | {template['mean_epoch_cadence_days']:.2f} |"
        )
        lines.append(row)
    if any("n_excise_rows" in template for template in templates.values()):
        lines.extend(
            [
                "",
                "| pulsar | initial_raw_toas | excise_rows | final_clean_toas | grouped_valid_toas | grouped_excised_toas |",
                "| --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for pulsar_name, template in sorted(templates.items()):
            if "n_excise_rows" not in template:
                continue
            lines.append(
                f"| {pulsar_name} | {template['n_initial_raw_toas']} | {template['n_excise_rows']} | "
                f"{template['n_final_clean_toas']} | {template['n_grouped_valid_toas']} | {template['n_grouped_excised_toas']} |"
            )
    lines.append("")
    return "\n".join(lines)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="Build a compact real observation-history template library from PTA .tim files.")
    parser.add_argument(
        "--tim-dir",
        default=str(
            root
            / "external_data"
            / "nanograv15yr"
            / "extracted"
            / "NANOGrav15yr_PulsarTiming_v2.1.0"
            / "narrowband"
            / "tim"
        ),
    )
    parser.add_argument(
        "--mode",
        choices=("final", "process"),
        default="final",
    )
    parser.add_argument(
        "--final-tim-dir",
        default=str(
            root
            / "external_data"
            / "nanograv15yr"
            / "extracted"
            / "NANOGrav15yr_PulsarTiming_v2.1.0"
            / "narrowband"
            / "tim"
        ),
    )
    parser.add_argument(
        "--initial-tim-dir",
        default=str(
            root
            / "external_data"
            / "nanograv15yr"
            / "extracted"
            / "NANOGrav15yr_PulsarTiming_v2.1.0"
            / "narrowband"
            / "alternate"
            / "tim"
            / "initial"
        ),
    )
    parser.add_argument(
        "--excise-tim-dir",
        default=str(
            root
            / "external_data"
            / "nanograv15yr"
            / "extracted"
            / "NANOGrav15yr_PulsarTiming_v2.1.0"
            / "narrowband"
            / "alternate"
            / "tim"
            / "excise"
        ),
    )
    parser.add_argument(
        "--output-dir",
        default=str(root / "outputs" / "real_observation_history_nanograv15yr"),
    )
    parser.add_argument(
        "--target-pulsars",
        nargs="*",
        default=["J0030+0451", "J0437-4715", "J1713+0747", "J1909-3744"],
    )
    parser.add_argument("--rounding-digits", type=int, default=4)
    parser.add_argument("--time-bin-days", type=float, default=30.0)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if str(args.mode) == "process":
        library = build_real_observation_process_library(
            final_tim_dir=args.final_tim_dir,
            initial_tim_dir=args.initial_tim_dir,
            excise_tim_dir=args.excise_tim_dir,
            target_pulsars=list(args.target_pulsars) if args.target_pulsars else None,
            rounding_digits=int(args.rounding_digits),
            time_bin_days=float(args.time_bin_days),
        )
    else:
        library = build_real_observation_history_library(
            args.tim_dir,
            target_pulsars=list(args.target_pulsars) if args.target_pulsars else None,
            rounding_digits=int(args.rounding_digits),
            time_bin_days=float(args.time_bin_days),
        )
    (output_dir / "real_observation_history_library.json").write_text(
        json.dumps(library, indent=2),
        encoding="utf-8",
    )
    (output_dir / "real_observation_history_summary.md").write_text(
        _render_summary(library),
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
