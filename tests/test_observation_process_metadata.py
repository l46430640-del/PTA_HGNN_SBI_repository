from __future__ import annotations

import json

from pta_sbi_hgnn.observation_process_metadata import (
    build_observation_process_config_library,
    parse_observation_process_config,
)


def test_parse_observation_process_config_extracts_ignore_and_changelog(tmp_path) -> None:
    yaml_path = tmp_path / "J1713+0747.nb.yaml"
    yaml_path.write_text(
        "\n".join(
            [
                "source: J1713+0747",
                "toas:",
                "- J1713+0747.430.PUPPI.15y.x.nb.tim",
                "- J1713+0747.L-wide.ASP.15y.x.nb.tim",
                "intermediate-results:",
                "  excised-tim: /nanograv/share/excise/J1713+0747.nb_excise.tim",
                "ignore:",
                "  orphaned-rec:",
                "  - 430_PUPPI",
                "  poor-febe:",
                "  - 1.5GHz_YUPPI",
                "  snr-cut: 8",
                "  bad-toa:",
                "  - [foo, 1, 0, rfi]",
                "  - [bar, 2, 0, snr]",
                "  bad-range:",
                "  - [57984, 58447, PUPPI]",
                "changelog:",
                "- '2021-01-16 anne.archibald CURATE: Excised all AO files during the bad-LO time'",
                "- '2021-09-22 joe.swiggum READY_FOR: v1.0'",
            ]
        ),
        encoding="utf-8",
    )
    parsed = parse_observation_process_config(yaml_path)
    assert parsed["n_toa_files"] == 2
    assert parsed["n_bad_toa"] == 2
    assert parsed["n_bad_range"] == 1
    assert parsed["bad_toa_reason_counts"]["rfi"] == 1
    assert parsed["bad_toa_reason_counts"]["snr"] == 1
    assert parsed["changelog_tag_counts"]["CURATE"] == 1
    assert parsed["changelog_tag_counts"]["READY_FOR"] == 1


def test_build_observation_process_config_library_filters_target_pulsars(tmp_path) -> None:
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    (config_dir / "J1713+0747.nb.yaml").write_text("source: J1713+0747\n", encoding="utf-8")
    (config_dir / "J1909-3744.nb.yaml").write_text("source: J1909-3744\n", encoding="utf-8")
    library = build_observation_process_config_library(config_dir, target_pulsars=["J1713+0747"])
    assert list(library["templates_by_pulsar"]) == ["J1713+0747"]
    json.dumps(library)
