from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from pta_sbi_hgnn.config import load_config, save_config
from pta_sbi_hgnn.pipeline import run_pipeline



def test_pipeline_runs_and_writes_physical_diagnostics(small_config, tmp_path):
    config_path = tmp_path / "prototype.yaml"
    save_config(small_config, config_path)

    result = run_pipeline(config_path)
    output_path = Path(result["output_path"])

    assert output_path.exists()
    assert result["cosmology"]["growth_factor"].shape == (small_config.redshift.n_bins,)
    assert result["lss_field"]["total_delta"].shape == (result["metadata"]["n_pixels"],)
    assert result["pta_response"]["background_dual_polarization_response"]["plus"].shape[0] == small_config.frequency.n_bins
    assert result["pta_response"]["total_cross_power"].shape == (
        small_config.frequency.n_bins,
        len(small_config.pulsars),
        len(small_config.pulsars),
    )
    assert "hellings_downs" in result["pta_response"]["diagnostics"]
    assert "anisotropy" in result["pta_response"]["diagnostics"]
    assert "mapping_stability" in result["pta_response"]["diagnostics"]["anisotropy"]
    assert "rank_consistency" in result["pta_response"]["diagnostics"]["anisotropy"]
    assert result["pta_response"]["diagnostics"]["anisotropy"]["systematics_separability"] is not None
    assert "cl_cross_model" in result["lss_field"]
    assert "chirp_mass_msun" in result["population"]["diagnostics"]
    assert float(np.sum(result["split"]["background_power_total"])) > 0.0
    assert float(np.sum(result["split"]["background_total"])) > 0.0

    payload = json.loads(output_path.read_text(encoding="utf-8"))
    assert "cosmology" in payload
    assert "pta_response" in payload
    assert "diagnostics" in payload["pta_response"]
    assert "hellings_downs" in payload["pta_response"]["diagnostics"]
    assert payload["metadata"]["n_pulsars"] == len(small_config.pulsars)
    assert float(np.sum(payload["split"]["background_power_total"])) > 0.0



def test_representative_pipeline_run_keeps_both_foreground_and_background_budgets(tmp_path):
    config = load_config("configs/prototype.yaml")
    run_config = replace(
        config,
        output=replace(config.output, directory=str(tmp_path / "outputs"), filename="representative.json"),
    )

    result = run_pipeline(run_config)

    assert float(np.sum(result["split"]["foreground_total"])) > 0.0
    assert float(np.sum(result["split"]["background_total"])) > 0.0
    assert float(np.sum(result["split"]["background_power_total"])) > 0.0
    assert np.all(np.asarray(result["split"]["diagnostics"]["background_power_fraction_total"], dtype=float) >= 0.25 - 1.0e-12)



def test_population_control_runs_keep_both_foreground_and_background_power_budgets(tmp_path):
    config = load_config("configs/prototype.yaml")
    base_output = tmp_path / "outputs"
    variants = {
        "beta_low": replace(config, population=replace(config.population, beta=1.8)),
        "beta_high": replace(config, population=replace(config.population, beta=3.2)),
        "mbh_low": replace(config, population=replace(config.population, M_BH_max=5.0e9)),
        "mbh_high": replace(config, population=replace(config.population, M_BH_max=2.0e10)),
        "phi_low": replace(config, population=replace(config.population, phi_star=60.0)),
        "phi_high": replace(config, population=replace(config.population, phi_star=240.0)),
    }

    for label, variant in variants.items():
        run_config = replace(
            variant,
            output=replace(variant.output, directory=str(base_output), filename=f"{label}.json"),
        )
        result = run_pipeline(run_config)
        background_power_total = float(np.sum(result["split"]["background_power_total"]))
        background_total = float(np.sum(result["split"]["background_total"]))
        foreground_total = float(np.sum(result["split"]["foreground_total"]))

        assert background_power_total > 0.0, label
        assert background_total > 0.0, label
        assert foreground_total > 0.0, label
