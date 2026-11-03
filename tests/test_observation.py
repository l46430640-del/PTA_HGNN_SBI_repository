from __future__ import annotations

from dataclasses import replace
import json

import numpy as np

from pta_sbi_hgnn.config import PrototypeConfig
from pta_sbi_hgnn.observation import (
    _build_observation_history_valid_mask,
    _apply_structured_observation_realism,
    _subsample_indices,
    generate_observation_schedule,
)
from pta_sbi_hgnn.types import PulsarMetadata


def test_subsample_indices_preserves_minimum_keep() -> None:
    rng = np.random.default_rng(2026)
    kept = _subsample_indices(12, keep_probability=0.2, min_keep=5, rng=rng)
    assert kept.size >= 5
    assert np.all(np.diff(kept) >= 0)
    assert kept.min() >= 0
    assert kept.max() < 12


def test_subsample_indices_returns_all_when_keep_probability_is_one() -> None:
    rng = np.random.default_rng(2026)
    kept = _subsample_indices(7, keep_probability=1.0, min_keep=4, rng=rng)
    assert np.array_equal(kept, np.arange(7, dtype=int))


def test_structured_observation_realism_is_default_off() -> None:
    rng = np.random.default_rng(2026)
    config = PrototypeConfig()
    pulsar = PulsarMetadata(
        name="P0",
        lon_deg=0.0,
        lat_deg=0.0,
        direction_unit_vector=np.asarray([1.0, 0.0, 0.0], dtype=float),
        distance_kpc=1.0,
        distance_seconds=1.0,
        index=0,
    )
    toa_mjd = np.asarray([1.0, 2.0, 2.0, 3.0, 4.0], dtype=float)
    observing_frequency_mhz = np.asarray([700.0, 700.0, 1400.0, 1400.0, 3100.0], dtype=float)
    nominal_band_center_mhz = observing_frequency_mhz.copy()
    out = _apply_structured_observation_realism(
        toa_mjd,
        observing_frequency_mhz,
        nominal_band_center_mhz,
        pulsar=pulsar,
        config=config,
        rng=rng,
    )
    assert np.array_equal(out[0], toa_mjd)
    assert np.array_equal(out[1], observing_frequency_mhz)
    assert np.array_equal(out[2], nominal_band_center_mhz)


def test_structured_observation_realism_preserves_minimum_observations() -> None:
    rng = np.random.default_rng(2027)
    config = replace(
        PrototypeConfig(),
        observation=replace(
            PrototypeConfig().observation,
            min_observations=4,
            pulsar_quality_state_strength=0.8,
            epoch_block_outage_rate=0.8,
            epoch_block_length_scale=4.0,
            band_coupling_strength=0.8,
            history_persistence_strength=0.8,
        ),
    )
    pulsar = PulsarMetadata(
        name="P0",
        lon_deg=0.0,
        lat_deg=0.0,
        direction_unit_vector=np.asarray([1.0, 0.0, 0.0], dtype=float),
        distance_kpc=1.0,
        distance_seconds=1.0,
        index=0,
    )
    toa_mjd = np.asarray([1.0, 2.0, 2.0, 3.0, 4.0, 4.0, 5.0, 6.0], dtype=float)
    observing_frequency_mhz = np.asarray([700.0, 700.0, 1400.0, 1400.0, 3100.0, 700.0, 1400.0, 3100.0], dtype=float)
    nominal_band_center_mhz = observing_frequency_mhz.copy()
    out = _apply_structured_observation_realism(
        toa_mjd,
        observing_frequency_mhz,
        nominal_band_center_mhz,
        pulsar=pulsar,
        config=config,
        rng=rng,
    )
    assert out[0].size >= 4
    assert out[1].size == out[0].size
    assert out[2].size == out[0].size


def test_observation_history_valid_mask_preserves_minimum_valid_observations() -> None:
    rng = np.random.default_rng(2028)
    base = PrototypeConfig()
    config = replace(
        base,
        observation=replace(
            base.observation,
            min_observations=4,
            pulsar_quality_state_strength=0.7,
            epoch_block_outage_rate=0.7,
            epoch_block_length_scale=3.0,
            band_coupling_strength=0.7,
            history_persistence_strength=0.7,
        ),
    )
    pulsar = PulsarMetadata(
        name="P0",
        lon_deg=0.0,
        lat_deg=0.0,
        direction_unit_vector=np.asarray([1.0, 0.0, 0.0], dtype=float),
        distance_kpc=1.0,
        distance_seconds=1.0,
        index=0,
    )
    toa_mjd = np.asarray([1.0, 2.0, 2.0, 3.0, 4.0, 4.0, 5.0, 6.0], dtype=float)
    nominal_band_center_mhz = np.asarray([700.0, 700.0, 1400.0, 1400.0, 3100.0, 700.0, 1400.0, 3100.0], dtype=float)
    shared_context = {
        "campaign_windows": [(2.0, 5.0, 0.8)],
        "era_edges_mjd": np.asarray([1.0, 3.0, 5.0, 6.0], dtype=float),
        "era_band_keep": np.asarray([[1.0, 0.8, 0.6], [0.9, 0.7, 0.5], [0.8, 0.6, 0.4]], dtype=float),
    }
    mask = _build_observation_history_valid_mask(
        toa_mjd,
        nominal_band_center_mhz,
        pulsar=pulsar,
        config=config,
        rng=rng,
        shared_context=shared_context,
    )
    assert mask.shape == toa_mjd.shape
    assert int(np.sum(mask)) >= 4


def test_generate_observation_schedule_can_use_real_history_template(tmp_path) -> None:
    library_path = tmp_path / "real_history_library.json"
    library_path.write_text(
        json.dumps(
            {
                "source": "unit-test",
                "templates_by_pulsar": {
                    "P0": {
                        "normalized_toa_mjd": [0.0, 0.25, 1.0],
                        "observing_frequency_mhz": [820.0, 1400.0, 2300.0],
                        "nominal_band_center_mhz": [820.0, 1400.0, 2300.0],
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    base = PrototypeConfig()
    config = replace(
        base,
        observation=replace(
            base.observation,
            start_mjd=57000.0,
            end_mjd=58000.0,
            real_history_library_path=str(library_path),
        ),
    )
    pulsar = PulsarMetadata(
        name="P0",
        lon_deg=0.0,
        lat_deg=0.0,
        direction_unit_vector=np.asarray([1.0, 0.0, 0.0], dtype=float),
        distance_kpc=1.0,
        distance_seconds=1.0,
        index=0,
    )
    schedule = generate_observation_schedule(
        pulsar,
        config,
        np.random.default_rng(2030),
        shared_history_context={
            "real_templates_by_name": json.loads(library_path.read_text(encoding="utf-8"))["templates_by_pulsar"],
        },
    )
    assert schedule.toa_mjd.shape[0] == 3
    assert np.all(schedule.toa_valid_mask)
    assert np.isclose(schedule.toa_mjd[0], 57000.0)
    assert np.isclose(schedule.toa_mjd[-1], 58000.0)


def test_generate_observation_schedule_can_use_real_process_template_valid_probabilities(tmp_path) -> None:
    library_path = tmp_path / "real_process_library.json"
    library_path.write_text(
        json.dumps(
            {
                "source": "unit-test-process",
                "templates_by_pulsar": {
                    "P0": {
                        "normalized_toa_mjd": [0.0, 0.5, 1.0],
                        "observing_frequency_mhz": [820.0, 1400.0, 2300.0],
                        "nominal_band_center_mhz": [820.0, 1400.0, 2300.0],
                        "valid_probabilities": [0.0, 0.2, 1.0],
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    base = PrototypeConfig()
    config = replace(
        base,
        observation=replace(
            base.observation,
            start_mjd=57000.0,
            end_mjd=58000.0,
            min_observations=1,
            real_history_library_path=str(library_path),
        ),
    )
    pulsar = PulsarMetadata(
        name="P0",
        lon_deg=0.0,
        lat_deg=0.0,
        direction_unit_vector=np.asarray([1.0, 0.0, 0.0], dtype=float),
        distance_kpc=1.0,
        distance_seconds=1.0,
        index=0,
    )
    schedule = generate_observation_schedule(
        pulsar,
        config,
        np.random.default_rng(2031),
        shared_history_context={
            "real_templates_by_name": json.loads(library_path.read_text(encoding="utf-8"))["templates_by_pulsar"],
        },
    )
    assert schedule.toa_mjd.shape[0] == 3
    assert schedule.toa_valid_mask.shape[0] == 3
    assert bool(schedule.toa_valid_mask[-1]) is True
    assert int(np.sum(schedule.toa_valid_mask)) >= 1
