from __future__ import annotations

import json
from pathlib import Path

from pta_sbi_hgnn.reduced_real_data_asset import build_reduced_real_data_inference_asset


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def test_build_reduced_real_data_inference_asset_marks_public_release_not_ready(tmp_path: Path) -> None:
    final_path = tmp_path / "final.json"
    process_path = tmp_path / "process.json"
    config_path = tmp_path / "config.json"
    blocker_path = tmp_path / "blocker.md"
    output_dir = tmp_path / "out"

    _write_json(
        final_path,
        {
            "source": "final",
            "templates_by_pulsar": {
                "J1713+0747": {
                    "n_grouped_toas": 10,
                    "n_unique_epochs": 10,
                    "raw_span_days": 100.0,
                    "source_tim_path": "final.tim",
                }
            },
        },
    )
    _write_json(
        process_path,
        {
            "source": "process",
            "templates_by_pulsar": {
                "J1713+0747": {
                    "n_initial_raw_toas": 100,
                    "n_grouped_valid_toas": 80,
                    "n_grouped_excised_toas": 20,
                    "aggregate_cut_reason_counts": {"snr": 7},
                    "source_excise_tim_path": "excise.tim",
                }
            },
        },
    )
    _write_json(
        config_path,
        {
            "source": "config",
            "templates_by_pulsar": {
                "J1713+0747": {
                    "n_toa_files": 4,
                    "n_bad_toa": 5,
                    "n_bad_range": 1,
                    "bad_toa_reason_counts": {"rfi": 2},
                    "orphaned_rec": [],
                    "poor_febe": [],
                    "config_path": "config.yaml",
                }
            },
        },
    )
    blocker_path.write_text(
        "# Blocker\n\n## What Is Still Missing\n- Event-level backend / receiver state logs\n- Full QC pipeline intermediate metrics\n",
        encoding="utf-8",
    )

    manifest = build_reduced_real_data_inference_asset(
        final_library_path=final_path,
        process_library_path=process_path,
        config_library_path=config_path,
        blocker_summary_path=blocker_path,
        output_dir=output_dir,
    )

    assert manifest["n_common_pulsars"] == 1
    assert manifest["pulsars"][0]["pulsar_name"] == "J1713+0747"
    assert manifest["readiness"]["has_final_history_templates"] is True
    assert manifest["readiness"]["public_release_reduced_inference_ready"] is False
    assert "Event-level backend / receiver state logs" in manifest["missing_public_metadata"]
    assert (output_dir / "reduced_real_data_asset_manifest.json").exists()
    assert (output_dir / "reduced_real_data_asset_summary.md").exists()
