from pathlib import Path

import pytest

from pta_sbi_hgnn.manuscript_figure_redesign import (
    generate_manuscript_figure_redesign_package,
    load_metric_bundle,
    required_input_paths,
    validate_input_paths,
)


def test_validate_input_paths_reports_missing_asset(tmp_path: Path) -> None:
    paths = {"missing": tmp_path / "does_not_exist.png"}

    with pytest.raises(FileNotFoundError, match="Missing manuscript-figure input assets"):
        validate_input_paths(paths)


def test_metric_bundle_keeps_expected_scientific_ordering() -> None:
    metrics = load_metric_bundle(required_input_paths())

    assert metrics["raw_vs_effective"]["raw_median_max_abs_z"] > metrics["raw_vs_effective"]["effective_median_max_abs_z"]
    assert (
        metrics["information_geometry"]["m_eff_precision_alignment"]
        > metrics["information_geometry"]["phi_eff_precision_alignment"]
    )
    assert metrics["powerlaw"]["baseline_gamma_cp"] == pytest.approx(13.0 / 3.0, abs=1e-6)
    assert metrics["powerlaw"]["d_gamma_cp_d_beta"] > 0.0


def test_generate_manuscript_figure_redesign_package(tmp_path: Path) -> None:
    payload = generate_manuscript_figure_redesign_package(output_dir=tmp_path)

    for key in (
        "conceptual_workflow",
        "raw_vs_effective_money_plot",
        "unlock_powerlaw_synthesis",
        "summary",
        "results",
    ):
        assert Path(payload["outputs"][key]).exists()
    assert "no retraining" in payload["claim_scope"]
