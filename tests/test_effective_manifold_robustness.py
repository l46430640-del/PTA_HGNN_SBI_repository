from __future__ import annotations

import json

import numpy as np

from pta_sbi_hgnn.config import PrototypeConfig
from pta_sbi_hgnn.effective_manifold_robustness import (
    build_higher_resolution_config,
    build_kernel_perturbation_configs,
    summarize_effective_direction_score_sensitivity,
    summarize_grid_resolution_response,
    summarize_kernel_perturbation_response,
)


def _entry(metric: str, value: float) -> dict:
    return {"summary": {metric: value}}


def _scans() -> dict:
    baseline = {
        "integrated_strain_power": 10.0,
        "high_frequency_fraction": 2.0,
        "bright_source_dominance": 4.0,
    }
    return {
        "grid": {"frequency_bins": 4, "redshift_bins": 3, "mass_bins": 4, "sky_nside": 4},
        "baseline": {
            "summary": baseline,
            "diagnostics": {
                "second_moment_per_frequency": [1.0, 2.0],
                "fourth_moment_per_frequency": [0.5, 0.25],
            },
        },
        "beta": [_entry("high_frequency_fraction", 3.0), _entry("high_frequency_fraction", 1.0)],
        "phi_eff": [_entry("integrated_strain_power", 8.0), _entry("integrated_strain_power", 12.0)],
        "m_eff": [_entry("bright_source_dominance", 3.0), _entry("bright_source_dominance", 5.0)],
    }


def test_higher_resolution_config_increases_forward_grid_resolution() -> None:
    config = PrototypeConfig()
    high = build_higher_resolution_config(config)
    assert high.frequency.n_bins >= 8
    assert high.redshift.n_bins >= 6
    assert high.mass.n_bins >= 8
    assert high.sky.nside >= 8


def test_grid_resolution_summary_accepts_stable_response_signs() -> None:
    summary = summarize_grid_resolution_response(_scans(), _scans())
    assert summary["passes_acceptance"] is True
    assert summary["comparisons"]["beta"]["passes_sign_stability"] is True
    assert summary["comparisons"]["phi_eff"]["passes_sign_stability"] is True
    assert summary["comparisons"]["m_eff"]["passes_sign_stability"] is True
    assert summary["comparisons"]["phi_eff"]["reference_endpoint_ratio"]["low"] == 0.8
    assert summary["comparisons"]["phi_eff"]["reference_endpoint_ratio"]["high"] == 1.2


def test_grid_resolution_summary_rejects_beta_sign_flip() -> None:
    reference = _scans()
    high = _scans()
    high["beta"] = [_entry("high_frequency_fraction", 1.0), _entry("high_frequency_fraction", 3.0)]
    summary = summarize_grid_resolution_response(reference, high)
    assert summary["passes_acceptance"] is False
    assert summary["comparisons"]["beta"]["passes_sign_stability"] is False


def test_score_sensitivity_uses_synthetic_direction_assets(tmp_path) -> None:
    phi_path = tmp_path / "phi.json"
    direction_path = tmp_path / "direction.json"
    phi_path.write_text(
        json.dumps(
            {
                "scores": [
                    {
                        "angle_deg": -45.0,
                        "phi_weight": 2**-0.5,
                        "beta_weight": -(2**-0.5),
                        "total_score": 0.2,
                        "benchmark_nmae": 0.1,
                        "benchmark_r": 0.9,
                        "external_nmae": 0.1,
                        "external_coverage_90": 0.9,
                        "external_mean_abs_z": 0.7,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    direction_path.write_text(
        json.dumps(
            {
                "m_eff": {
                    "geometry": {
                        "m_eff_angle_deg": 75.5,
                        "baseline_best_angle_deg": 75.5,
                        "supportfix_best_angle_deg": 75.5,
                    },
                    "directional_scan": {
                        "baseline_key_metrics": {},
                        "supportfix_key_metrics": {},
                    },
                }
            }
        ),
        encoding="utf-8",
    )
    summary = summarize_effective_direction_score_sensitivity(
        phi_search_results_path=phi_path,
        effective_direction_results_path=direction_path,
    )
    assert "phi_eff" in summary
    assert "m_eff" in summary
    assert np.isclose(summary["m_eff"]["adopted_weights"]["phi_weight"], 0.2500595212499293)
    assert np.isclose(summary["m_eff"]["adopted_weights"]["logm_weight"], 0.9682304662797262)


def test_kernel_perturbation_configs_are_forward_only_population_variants() -> None:
    variants = build_kernel_perturbation_configs(PrototypeConfig())
    assert "reference" in variants
    assert variants["scatter_boost_off"].population.epsilon0 == 0.0
    assert variants["high_mass_cutoff_low"].population.M_BH_max < variants["reference"].population.M_BH_max
    assert variants["chirp_mass_scale_high"].population.chirp_mass_fraction > variants["reference"].population.chirp_mass_fraction


def test_kernel_perturbation_summary_accepts_stable_dummy_scans() -> None:
    scans = {"reference": _scans(), "variant": _scans()}
    summary = summarize_kernel_perturbation_response(scans)
    assert summary["passes_acceptance"] is True
    assert summary["failed_perturbations"] == []
