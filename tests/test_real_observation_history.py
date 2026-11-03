from __future__ import annotations

import json

from pta_sbi_hgnn.real_observation_history import (
    build_real_observation_history_library,
    build_real_observation_process_library,
    parse_tempo2_tim_file,
)


def test_parse_tempo2_tim_file_extracts_basic_metadata(tmp_path) -> None:
    tim_path = tmp_path / "J1713+0747_PINT_20220309.nb.tim"
    tim_path.write_text(
        "\n".join(
            [
                "FORMAT 1",
                "58000.000 1400.0 58000.123456 0.1 arecibo -format Tempo2 -fe L-wide -be ASP -f L-wide_ASP -bw 4",
                "58001.000 820.0 58001.123456 0.2 arecibo -format Tempo2 -fe 820 -be PUPPI -f Rcvr_800_GUPPI -bw 12.5",
            ]
        ),
        encoding="utf-8",
    )
    entries = parse_tempo2_tim_file(tim_path)
    assert len(entries) == 2
    assert entries[0]["frontend"] == "L-wide"
    assert entries[0]["backend"] == "ASP"
    assert entries[1]["frontend_backend"] == "Rcvr_800_GUPPI"


def test_build_real_observation_history_library_groups_toas(tmp_path) -> None:
    tim_dir = tmp_path / "tim"
    tim_dir.mkdir()
    tim_path = tim_dir / "J1713+0747_PINT_20220309.nb.tim"
    tim_path.write_text(
        "\n".join(
            [
                "FORMAT 1",
                "58000.000 1400.0 58000.123410 0.1 arecibo -format Tempo2 -fe L-wide -be ASP -f L-wide_ASP -bw 4",
                "58000.000 1398.0 58000.123419 0.1 arecibo -format Tempo2 -fe L-wide -be ASP -f L-wide_ASP -bw 4",
                "58010.000 820.0 58010.223410 0.2 arecibo -format Tempo2 -fe 820 -be PUPPI -f Rcvr_800_GUPPI -bw 12.5",
            ]
        ),
        encoding="utf-8",
    )
    library = build_real_observation_history_library(tim_dir, target_pulsars=["J1713+0747"], rounding_digits=4)
    template = library["templates_by_pulsar"]["J1713+0747"]
    assert template["n_grouped_toas"] == 2
    assert template["n_unique_epochs"] == 2
    assert len(template["normalized_toa_mjd"]) == 2
    assert template["raw_span_days"] > 0.0
    json.dumps(library)


def test_build_real_observation_process_library_extracts_valid_probabilities(tmp_path) -> None:
    root = tmp_path
    final_dir = root / "final"
    initial_dir = root / "initial"
    excise_dir = root / "excise"
    final_dir.mkdir()
    initial_dir.mkdir()
    excise_dir.mkdir()

    (final_dir / "J1713+0747_PINT_20220309.nb.tim").write_text(
        "\n".join(
            [
                "FORMAT 1",
                "f0 1400.0 58000.1000 0.1 ao -fe L-wide -be ASP -f L-wide_ASP -bw 4",
                "f1 1400.0 58010.1000 0.1 ao -fe L-wide -be ASP -f L-wide_ASP -bw 4",
            ]
        ),
        encoding="utf-8",
    )
    (initial_dir / "J1713+0747.L-wide.ASP.15y.x.nb.tim").write_text(
        "\n".join(
            [
                "FORMAT 1",
                "f0 1400.0 58000.1000 0.1 ao -fe L-wide -be ASP -f L-wide_ASP -bw 4",
                "f1 1404.0 58000.1001 0.1 ao -fe L-wide -be ASP -f L-wide_ASP -bw 4",
                "f2 1400.0 58010.1000 0.1 ao -fe L-wide -be ASP -f L-wide_ASP -bw 4",
            ]
        ),
        encoding="utf-8",
    )
    (excise_dir / "J1713+0747.nb_excise.tim").write_text(
        "\n".join(
            [
                "FORMAT 1",
                "f0 1400.0 58000.1000 0.1 ao -fe L-wide -be ASP -f L-wide_ASP -bw 4",
                "f1 1404.0 58000.1001 0.1 ao -fe L-wide -be ASP -f L-wide_ASP -bw 4 -cut epochdrop",
                "f2 1400.0 58010.1000 0.1 ao -fe L-wide -be ASP -f L-wide_ASP -bw 4",
            ]
        ),
        encoding="utf-8",
    )

    library = build_real_observation_process_library(
        final_tim_dir=final_dir,
        initial_tim_dir=initial_dir,
        excise_tim_dir=excise_dir,
        target_pulsars=["J1713+0747"],
        time_bin_days=30.0,
    )
    template = library["templates_by_pulsar"]["J1713+0747"]
    assert template["n_initial_raw_toas"] == 3
    assert template["n_excise_rows"] == 3
    assert template["n_final_clean_toas"] == 2
    assert len(template["valid_probabilities"]) == 1
    assert 0.0 < float(template["valid_probabilities"][0]) < 1.0
    assert template["aggregate_cut_reason_counts"]["epochdrop"] == 1
    json.dumps(library)
