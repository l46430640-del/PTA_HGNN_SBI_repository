from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from pta_sbi_hgnn.config import ConfigError, OutputConfig, load_config
from pta_sbi_hgnn.pipeline import run_pipeline



def test_prototype_config_parses_cosmology_and_runs(tmp_path):
    config = load_config("configs/prototype.yaml")
    assert isinstance(config.cosmology.h, float)
    assert isinstance(config.cosmology.omega_m, float)
    assert isinstance(config.frequency.min_hz, float)
    assert isinstance(config.population.chirp_mass_fraction, float)
    assert isinstance(config.white_noise.sigma_toa, float)
    assert isinstance(config.red_noise.A_red, float)
    assert isinstance(config.dm_noise.A_dm, float)
    assert isinstance(config.dm_noise.A_dm_slow, float)
    assert isinstance(config.dm_noise.dm_event_amplitude_seconds, float)
    assert isinstance(config.timing_model.fit_proper_motion_terms, bool)
    assert isinstance(config.timing_model.fit_binary_orbital_terms, bool)
    assert isinstance(config.timing_model.fit_binary_period_drift_terms, bool)
    assert isinstance(config.timing_model.fit_binary_annual_sideband_terms, bool)
    assert isinstance(config.timing_model.joint_array_fit_enabled, bool)
    assert isinstance(config.timing_model.astrometric_correlation_strength, float)
    assert isinstance(config.timing_model.spin_correlation_strength, float)
    assert isinstance(config.timing_model.mismatch_astrometric_frequency_bias_fraction, float)
    assert isinstance(config.timing_model.mismatch_basis_contamination_fraction, float)
    assert isinstance(config.timing_model.prior_strength, float)
    assert isinstance(config.timing_model.mismatch_drop_dm_annual_probability, float)
    assert isinstance(config.common_mode_systematics.ephemeris_planet_drift_fraction, float)
    assert isinstance(config.common_mode_systematics.backend_era_overlap_fraction, float)
    assert isinstance(config.common_mode_systematics.band_common_chromatic_drift_amplitude_seconds, float)
    assert isinstance(config.common_mode_systematics.ephemeris_velocity_A_red, float)
    assert isinstance(config.common_mode_systematics.ephemeris_acceleration_A_red, float)
    assert isinstance(config.common_mode_systematics.ephemeris_uranus_amplitude_seconds, float)
    assert isinstance(config.common_mode_systematics.ephemeris_neptune_amplitude_seconds, float)
    assert isinstance(config.common_mode_systematics.ephemeris_ssb_breathing_amplitude_seconds, float)
    assert isinstance(config.common_mode_systematics.ephemeris_planet_harmonic_ratio, float)
    assert isinstance(config.common_mode_systematics.backend_drift_amplitude_seconds, float)
    assert isinstance(config.common_mode_systematics.backend_segment_drift_amplitude_seconds, float)
    assert isinstance(config.common_mode_systematics.backend_band_event_amplitude_seconds, float)
    assert isinstance(config.common_mode_systematics.backend_crossband_coupling_fraction, float)
    assert isinstance(config.common_mode_systematics.backend_history_regularization_years, float)
    assert isinstance(config.common_mode_systematics.band_common_chromatic_enabled, bool)
    assert isinstance(config.common_mode_systematics.band_common_chromatic_amplitude_seconds, float)
    assert isinstance(config.common_mode_systematics.band_common_chromatic_spectral_index, float)
    assert isinstance(config.common_mode_systematics.visibility_sampling_irregularity_power, float)
    assert isinstance(config.common_mode_systematics.backend_enabled, bool)

    run_config = replace(
        config,
        output=OutputConfig(directory=str(tmp_path / "prototype_output"), filename="prototype.json"),
    )
    result = run_pipeline(run_config)
    assert Path(result["output_path"]).exists()
    assert result["metadata"]["n_pixels"] > 0
    assert result["pta_response"]["total_cross_power"].shape[0] == config.frequency.n_bins
    assert "cosmology" in result
    assert "growth_factor" in result["cosmology"]
    assert "residual_v1" in result
    assert len(result["residual_v1"]["prefit"]["total_prefit"]) == len(config.pulsars)



def test_invalid_config_fails_fast_with_readable_message(tmp_path):
    path = tmp_path / "invalid.yaml"
    payload = {
        "cosmology": {"backend": "flat_lcdm", "h": 0.67, "omega_m": 0.315, "omega_b": 0.049, "sigma8": 0.81, "n_s": 0.965},
        "frequency": {"min_hz": "not-a-number", "max_hz": 1.0e-8, "n_bins": 4},
        "redshift": {"min_z": 0.1, "max_z": 1.0, "n_bins": 3},
        "mass": {"min_msun": 1.0e8, "max_msun": 1.0e10, "n_bins": 3},
        "pulsars": [{"name": "P1", "lon_deg": 10.0, "lat_deg": 0.0}],
    }
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")

    with pytest.raises(ConfigError, match="frequency.min_hz"):
        load_config(path)



def test_invalid_cosmology_is_rejected(tmp_path):
    path = tmp_path / "bad_cosmology.yaml"
    payload = {
        "cosmology": {"backend": "flat_lcdm", "h": 0.67, "omega_m": 0.2, "omega_b": 0.3, "sigma8": 0.81, "n_s": 0.965},
        "frequency": {"min_hz": 1.0e-9, "max_hz": 1.0e-8, "n_bins": 4},
        "redshift": {"min_z": 0.1, "max_z": 1.0, "n_bins": 3},
        "mass": {"min_msun": 1.0e8, "max_msun": 1.0e10, "n_bins": 3},
        "pulsars": [{"name": "P1", "lon_deg": 10.0, "lat_deg": 0.0}],
    }
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")

    with pytest.raises(ConfigError, match="cosmology.omega_b"):
        load_config(path)



def test_invalid_pulsar_direction_is_rejected(tmp_path):
    path = tmp_path / "bad_pulsar.yaml"
    payload = {
        "cosmology": {"backend": "flat_lcdm", "h": 0.67, "omega_m": 0.315, "omega_b": 0.049, "sigma8": 0.81, "n_s": 0.965},
        "frequency": {"min_hz": 1.0e-9, "max_hz": 1.0e-8, "n_bins": 4},
        "redshift": {"min_z": 0.1, "max_z": 1.0, "n_bins": 3},
        "mass": {"min_msun": 1.0e8, "max_msun": 1.0e10, "n_bins": 3},
        "pulsars": [{"name": "P1", "lon_deg": 361.0, "lat_deg": 91.0}],
    }
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")

    with pytest.raises(ConfigError, match=r"pulsars\[0\]\.lon_deg"):
        load_config(path)


def test_invalid_observation_mask_realism_strength_is_rejected(tmp_path):
    path = tmp_path / "bad_observation_realism.yaml"
    payload = {
        "observation": {
            "pulsar_quality_state_strength": 1.2,
        },
        "pulsars": [{"name": "P1", "lon_deg": 10.0, "lat_deg": 0.0}],
    }
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")

    with pytest.raises(ConfigError, match="observation.pulsar_quality_state_strength"):
        load_config(path)


def test_real_history_library_path_is_accepted(tmp_path):
    path = tmp_path / "observation_real_history.yaml"
    payload = {
        "observation": {
            "real_history_library_path": str(tmp_path / "library.json"),
        },
        "pulsars": [{"name": "P1", "lon_deg": 10.0, "lat_deg": 0.0}],
    }
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")

    config = load_config(path)
    assert config.observation.real_history_library_path.endswith("library.json")



def test_red_noise_modes_cannot_exceed_residual_basis(tmp_path):
    path = tmp_path / "bad_red_noise.yaml"
    payload = {
        "residual_basis": {"n_frequencies": 4},
        "red_noise": {"A_red": 3.0e-14, "gamma_red": 4.0, "n_red_modes": 5},
        "pulsars": [{"name": "P1", "lon_deg": 10.0, "lat_deg": 0.0}],
    }
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")

    with pytest.raises(ConfigError, match="red_noise.n_red_modes"):
        load_config(path)


def test_dm_noise_modes_cannot_exceed_residual_basis(tmp_path):
    path = tmp_path / "bad_dm_noise.yaml"
    payload = {
        "residual_basis": {"n_frequencies": 4},
        "red_noise": {"A_red": 0.0, "gamma_red": 4.0, "n_red_modes": 4},
        "common_mode_systematics": {
            "clock_enabled": False,
            "clock_A_red": 0.0,
            "clock_gamma_red": 4.0,
            "clock_n_modes": 4,
            "ephemeris_enabled": False,
            "ephemeris_A_red": 0.0,
            "ephemeris_gamma_red": 4.0,
            "ephemeris_n_modes": 4,
            "ephemeris_velocity_A_red": 0.0,
            "ephemeris_velocity_gamma_red": 4.0,
            "ephemeris_velocity_n_modes": 4,
            "ephemeris_acceleration_A_red": 0.0,
            "ephemeris_acceleration_gamma_red": 4.0,
            "ephemeris_acceleration_n_modes": 4,
            "backend_enabled": False,
            "backend_A_red": 0.0,
            "backend_gamma_red": 4.0,
            "backend_n_modes": 4,
        },
        "dm_noise": {"enabled": True, "A_dm": 1.0e-14, "gamma_dm": 2.5, "n_dm_modes": 5},
        "pulsars": [{"name": "P1", "lon_deg": 10.0, "lat_deg": 0.0}],
    }
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")

    with pytest.raises(ConfigError, match="dm_noise.n_dm_modes"):
        load_config(path)


def test_dm_noise_multiscale_modes_are_independently_validated(tmp_path):
    path = tmp_path / "bad_dm_noise_multiscale.yaml"
    payload = {
        "residual_basis": {"n_frequencies": 6},
        "red_noise": {"A_red": 0.0, "gamma_red": 4.0, "n_red_modes": 6},
        "common_mode_systematics": {
            "clock_enabled": False,
            "clock_A_red": 0.0,
            "clock_gamma_red": 4.0,
            "clock_n_modes": 6,
            "ephemeris_enabled": False,
            "ephemeris_A_red": 0.0,
            "ephemeris_gamma_red": 4.0,
            "ephemeris_n_modes": 6,
            "ephemeris_velocity_A_red": 0.0,
            "ephemeris_velocity_gamma_red": 4.0,
            "ephemeris_velocity_n_modes": 6,
            "ephemeris_acceleration_A_red": 0.0,
            "ephemeris_acceleration_gamma_red": 4.0,
            "ephemeris_acceleration_n_modes": 6,
            "backend_enabled": False,
            "backend_A_red": 0.0,
            "backend_gamma_red": 4.0,
            "backend_n_modes": 6,
        },
        "dm_noise": {
            "enabled": True,
            "A_dm": 1.0e-14,
            "gamma_dm": 2.5,
            "n_dm_modes": 6,
            "A_dm_slow": 8.0e-15,
            "gamma_dm_slow": 3.2,
            "n_dm_modes_slow": 7,
        },
        "pulsars": [{"name": "P1", "lon_deg": 10.0, "lat_deg": 0.0}],
    }
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")

    with pytest.raises(ConfigError, match="dm_noise.n_dm_modes_slow"):
        load_config(path)
