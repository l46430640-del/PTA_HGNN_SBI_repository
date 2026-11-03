from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable
import shutil

import numpy as np
import yaml

from .config import PrototypeConfig, load_config
from .dataset import _as_config, _core_parameter_names, _core_parameter_vector, _string_array, _write_json
from .pipeline import residual_cross_statistic, run_pipeline
from .pta_response import hellings_downs_matrix


@dataclass(frozen=True)
class ResidualSampleSpec:
    sample_id: str
    seed: int
    population_overrides: dict[str, float] = None  # type: ignore[assignment]
    lss_overrides: dict[str, float] = None  # type: ignore[assignment]
    background_overrides: dict[str, float] = None  # type: ignore[assignment]
    split_overrides: dict[str, float] = None  # type: ignore[assignment]
    white_noise_overrides: dict[str, float] = None  # type: ignore[assignment]
    red_noise_overrides: dict[str, float] = None  # type: ignore[assignment]
    note: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "population_overrides", dict(self.population_overrides or {}))
        object.__setattr__(self, "lss_overrides", dict(self.lss_overrides or {}))
        object.__setattr__(self, "background_overrides", dict(self.background_overrides or {}))
        object.__setattr__(self, "split_overrides", dict(self.split_overrides or {}))
        object.__setattr__(self, "white_noise_overrides", dict(self.white_noise_overrides or {}))
        object.__setattr__(self, "red_noise_overrides", dict(self.red_noise_overrides or {}))


_COMPONENT_PATHS: dict[str, tuple[str, str, str]] = {
    "gw_background_earth_prefit": ("gw_residuals", "prefit", "gw_background_earth_prefit"),
    "gw_background_pulsar_prefit": ("gw_residuals", "prefit", "gw_background_pulsar_prefit"),
    "gw_foreground_earth_prefit": ("gw_residuals", "prefit", "gw_foreground_earth_prefit"),
    "gw_foreground_pulsar_prefit": ("gw_residuals", "prefit", "gw_foreground_pulsar_prefit"),
    "gw_total_prefit": ("gw_residuals", "prefit", "gw_total_prefit"),
    "gw_background_earth_postfit": ("gw_residuals", "postfit", "gw_background_earth_postfit"),
    "gw_background_pulsar_postfit": ("gw_residuals", "postfit", "gw_background_pulsar_postfit"),
    "gw_foreground_earth_postfit": ("gw_residuals", "postfit", "gw_foreground_earth_postfit"),
    "gw_foreground_pulsar_postfit": ("gw_residuals", "postfit", "gw_foreground_pulsar_postfit"),
    "gw_total_postfit": ("gw_residuals", "postfit", "gw_total_postfit"),
    "white_noise_prefit": ("residual_v1", "prefit", "white_noise_prefit"),
    "red_noise_prefit": ("residual_v1", "prefit", "red_noise_prefit"),
    "dm_noise_prefit": ("residual_v1", "prefit", "dm_noise_prefit"),
    "clock_noise_prefit": ("residual_v1", "prefit", "clock_noise_prefit"),
    "ephemeris_noise_prefit": ("residual_v1", "prefit", "ephemeris_noise_prefit"),
    "backend_noise_prefit": ("residual_v1", "prefit", "backend_noise_prefit"),
    "common_mode_noise_prefit": ("residual_v1", "prefit", "common_mode_noise_prefit"),
    "noise_total_prefit": ("residual_v1", "prefit", "noise_total_prefit"),
    "total_prefit": ("residual_v1", "prefit", "total_prefit"),
    "white_noise_postfit": ("residual_v1", "postfit", "white_noise_postfit"),
    "red_noise_postfit": ("residual_v1", "postfit", "red_noise_postfit"),
    "dm_noise_postfit": ("residual_v1", "postfit", "dm_noise_postfit"),
    "clock_noise_postfit": ("residual_v1", "postfit", "clock_noise_postfit"),
    "ephemeris_noise_postfit": ("residual_v1", "postfit", "ephemeris_noise_postfit"),
    "backend_noise_postfit": ("residual_v1", "postfit", "backend_noise_postfit"),
    "common_mode_noise_postfit": ("residual_v1", "postfit", "common_mode_noise_postfit"),
    "noise_total_postfit": ("residual_v1", "postfit", "noise_total_postfit"),
    "total_postfit": ("residual_v1", "postfit", "total_postfit"),
}


_REQUIRED_COMPARISON_SAMPLE_IDS = (
    "baseline_seed0",
    "beta_low",
    "beta_high",
    "mbh_low",
    "mbh_high",
    "bbh_low",
    "bbh_high",
    "phi_low",
    "phi_high",
    "hd_control",
    "no_noise_gw_control",
)


_CONTROL_REALIZATION_COUNT = 16

_PILOT_DATASET_VERSION = "residual_v1_pilot"
_PILOT_DATASET_FILENAME = "residual_v1_pilot_dataset.npz"
_PILOT_DEFAULT_SAMPLE_COUNT = 256
_PILOT_DEFAULT_AUDIT_SIZE = 24
_PILOT_ANCHOR_SHRINK = 0.08
_PILOT_LHS_OVERSAMPLE_FACTOR = 4
_PILOT_LHS_BATCH_SIZE = 256
_PILOT_REFERENCE_OUTPUT_DIR = Path("outputs/residual_v1_small_mbhshotfix_wsl")
_PILOT_PARAMETER_SPECS: dict[str, dict[str, float | str]] = {
    "M_BH_max": {"lower": 6.0e9, "upper": 1.8e10, "scale": "log"},
    "beta": {"lower": 1.8, "upper": 3.1, "scale": "linear"},
    "gamma": {"lower": 0.4, "upper": 1.6, "scale": "linear"},
    "b_BH": {"lower": 0.25, "upper": 2.2, "scale": "linear"},
    "phi_star": {"lower": 70.0, "upper": 220.0, "scale": "log"},
}
_PILOT_REJECTION_RULES: tuple[dict[str, Any], ...] = (
    {
        "rule_id": "mass_phi_upper_corner",
        "type": "static_parameter_space",
        "description": "Reject transformed-space samples with simultaneously high M_BH_max and high phi_star (u_M_BH_max > 0.86 and u_phi_star > 0.86) to avoid the most extreme high-mass/high-occupancy corner during the pre-production pilot.",
        "thresholds": {"M_BH_max_unit_min": 0.86, "phi_star_unit_min": 0.86},
    },
    {
        "rule_id": "dense_lowbeta_lowgamma_corner",
        "type": "static_parameter_space",
        "description": "Reject transformed-space samples with high phi_star but jointly low beta and low gamma (u_phi_star > 0.75, u_beta < 0.25, u_gamma < 0.25) to avoid the densest low-beta/low-gamma foreground corner during the pilot batch.",
        "thresholds": {"phi_star_unit_min": 0.75, "beta_unit_max": 0.25, "gamma_unit_max": 0.25},
    },
)


def default_residual_v1_small_sample_specs(base_seed: int = 12345) -> list[ResidualSampleSpec]:
    comparison_seed = base_seed + 100
    return [
        ResidualSampleSpec(
            sample_id="baseline_seed0",
            seed=base_seed,
            note="Baseline residual-v1 sample.",
        ),
        ResidualSampleSpec(
            sample_id="baseline_seed1",
            seed=base_seed + 1,
            note="Baseline repeat with shifted random seed.",
        ),
        ResidualSampleSpec(
            sample_id="baseline_seed2",
            seed=base_seed + 2,
            note="Baseline repeat with shifted random seed.",
        ),
        ResidualSampleSpec(
            sample_id="baseline_seed3",
            seed=base_seed + 3,
            note="Baseline repeat with shifted random seed.",
        ),
        ResidualSampleSpec(
            sample_id="phi_low",
            seed=comparison_seed,
            population_overrides={"phi_star": 60.0},
            note="Lower merger-rate normalization control.",
        ),
        ResidualSampleSpec(
            sample_id="phi_high",
            seed=comparison_seed,
            population_overrides={"phi_star": 240.0},
            note="Higher merger-rate normalization control.",
        ),
        ResidualSampleSpec(
            sample_id="beta_low",
            seed=comparison_seed + 1,
            population_overrides={"beta": 1.8},
            note="Lower residence-time index control.",
        ),
        ResidualSampleSpec(
            sample_id="beta_high",
            seed=comparison_seed + 1,
            population_overrides={"beta": 3.2},
            note="Higher residence-time index control.",
        ),
        ResidualSampleSpec(
            sample_id="mbh_low",
            seed=comparison_seed + 2,
            population_overrides={"M_BH_max": 5.0e9},
            note="Lower SMBHB mass cutoff.",
        ),
        ResidualSampleSpec(
            sample_id="mbh_high",
            seed=comparison_seed + 2,
            population_overrides={"M_BH_max": 2.0e10},
            note="Higher SMBHB mass cutoff.",
        ),
        ResidualSampleSpec(
            sample_id="bbh_low",
            seed=comparison_seed + 3,
            population_overrides={"b_BH": 0.2},
            note="Weaker LSS clustering bias control.",
        ),
        ResidualSampleSpec(
            sample_id="bbh_high",
            seed=comparison_seed + 3,
            population_overrides={"b_BH": 2.4},
            note="Stronger LSS clustering bias control.",
        ),
        ResidualSampleSpec(
            sample_id="hd_control",
            seed=comparison_seed + 4,
            population_overrides={"b_BH": 0.0},
            lss_overrides={"amplitude": 0.0},
            background_overrides={"gaussian_fraction": 0.0},
            split_overrides={"foreground_threshold": 1.0, "effective_source_count_threshold": 0.0},
            white_noise_overrides={"sigma_toa": 1.0e-30, "equad": 0.0},
            red_noise_overrides={"A_red": 0.0},
            note="Near-isotropic, all-background, effectively noiseless Earth-term control.",
        ),
        ResidualSampleSpec(
            sample_id="no_noise_gw_control",
            seed=comparison_seed + 5,
            white_noise_overrides={"sigma_toa": 1.0e-30, "equad": 0.0},
            red_noise_overrides={"A_red": 0.0},
            note="Effectively noiseless GW control used to isolate Earth+pulsar residual physics.",
        ),
    ]


def _build_sample_config(
    base_config: PrototypeConfig,
    output_dir: Path,
    spec: ResidualSampleSpec,
    *,
    run_output_dir: Path | None = None,
) -> PrototypeConfig:
    population = replace(base_config.population, **spec.population_overrides)
    lss = replace(base_config.lss, **spec.lss_overrides)
    background = replace(base_config.background, **spec.background_overrides)
    split = replace(base_config.split, **spec.split_overrides)
    white_noise = replace(base_config.white_noise, **spec.white_noise_overrides)
    red_noise = replace(base_config.red_noise, **spec.red_noise_overrides)
    target_run_dir = output_dir / "runs" if run_output_dir is None else Path(run_output_dir)
    output = replace(base_config.output, directory=str(target_run_dir), filename=f"{spec.sample_id}.json")
    return replace(
        base_config,
        seed=spec.seed,
        population=population,
        lss=lss,
        background=background,
        split=split,
        white_noise=white_noise,
        red_noise=red_noise,
        output=output,
    )


def _runtime_environment() -> dict[str, Any]:
    healpy_imported = False
    healpy_version: str | None = None
    healpy_error: str | None = None
    try:
        import healpy as hp  # type: ignore

        healpy_imported = True
        healpy_version = str(hp.__version__)
    except Exception as exc:  # pragma: no cover - exercised only when healpy is absent
        healpy_error = repr(exc)

    release = platform.release().lower()
    version = platform.version().lower()
    wsl_detected = bool(os.environ.get("WSL_DISTRO_NAME")) or "microsoft" in release or "microsoft" in version
    return {
        "python_executable": sys.executable,
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "system": platform.system(),
        "release": platform.release(),
        "cwd": str(Path.cwd()),
        "wsl_detected": wsl_detected,
        "healpy_imported": healpy_imported,
        "healpy_version": healpy_version,
        "healpy_import_error": healpy_error,
    }


def _pack_schedule_payload(payload: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    nominal_counts = np.asarray([int(item["n_toas"]) for item in payload], dtype=int)
    counts = np.asarray([int(item.get("n_valid_toas", item["n_toas"])) for item in payload], dtype=int)
    max_toas = int(nominal_counts.max()) if nominal_counts.size else 0
    toa_mjd = np.full((len(payload), max_toas), np.nan, dtype=float)
    toa_seconds = np.full((len(payload), max_toas), np.nan, dtype=float)
    observing_frequency_mhz = np.full((len(payload), max_toas), np.nan, dtype=float)
    valid_mask = np.zeros((len(payload), max_toas), dtype=bool)
    mean_cadence_days = np.zeros(len(payload), dtype=float)
    target_mean_cadence_days = np.zeros(len(payload), dtype=float)
    span_days = np.zeros(len(payload), dtype=float)
    min_observations = np.zeros(len(payload), dtype=int)

    for index, item in enumerate(payload):
        n_toas = nominal_counts[index]
        toa_mjd[index, :n_toas] = np.asarray(item["toa_mjd"], dtype=float)
        toa_seconds[index, :n_toas] = np.asarray(item["toa_seconds"], dtype=float)
        observing_frequency_mhz[index, :n_toas] = np.asarray(item["observing_frequency_mhz"], dtype=float)
        item_mask = np.asarray(item.get("toa_valid_mask", np.ones(n_toas, dtype=bool)), dtype=bool)
        if item_mask.shape != (n_toas,):
            raise ValueError("Observation schedule valid mask does not match nominal TOA count.")
        valid_mask[index, :n_toas] = item_mask
        mean_cadence_days[index] = float(item["mean_cadence_days"])
        target_mean_cadence_days[index] = float(item.get("target_mean_cadence_days", item["mean_cadence_days"]))
        span_days[index] = float(item["span_days"])
        min_observations[index] = int(item.get("min_observations", counts[index]))

    return {
        "toa_counts": counts,
        "toa_nominal_counts": nominal_counts,
        "toa_mjd": toa_mjd,
        "toa_seconds": toa_seconds,
        "observing_frequency_mhz": observing_frequency_mhz,
        "toa_valid_mask": valid_mask,
        "mean_cadence_days": mean_cadence_days,
        "target_mean_cadence_days": target_mean_cadence_days,
        "span_days": span_days,
        "min_observations": min_observations,
    }


def _pack_component_payload(payload: list[dict[str, Any]], nominal_counts: np.ndarray) -> np.ndarray:
    max_toas = int(nominal_counts.max()) if nominal_counts.size else 0
    residuals = np.zeros((len(payload), max_toas), dtype=float)
    for index, item in enumerate(payload):
        n_toas = int(nominal_counts[index])
        values = np.asarray(item["residual_seconds"], dtype=float)
        if values.shape != (n_toas,):
            raise ValueError("Residual payload does not match schedule length.")
        residuals[index, :n_toas] = values
    return residuals


def _pack_pulsar_payload(payload: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    return {
        "pulsar_names": _string_array([str(item["name"]) for item in payload]),
        "pulsar_index": np.asarray([int(item["index"]) for item in payload], dtype=int),
        "pulsar_lon_deg": np.asarray([float(item["lon_deg"]) for item in payload], dtype=float),
        "pulsar_lat_deg": np.asarray([float(item["lat_deg"]) for item in payload], dtype=float),
        "pulsar_direction_unit_vector": np.asarray(
            [np.asarray(item["direction_unit_vector"], dtype=float) for item in payload],
            dtype=float,
        ),
        "pulsar_distance_kpc": np.asarray([float(item["distance_kpc"]) for item in payload], dtype=float),
        "pulsar_distance_seconds": np.asarray([float(item["distance_seconds"]) for item in payload], dtype=float),
    }


def _pad_matrix(sample: np.ndarray, target_width: int, *, pad_value: float) -> np.ndarray:
    if sample.shape[1] == target_width:
        return sample.astype(float if np.issubdtype(sample.dtype, np.floating) else sample.dtype, copy=True)
    pad_width = target_width - sample.shape[1]
    if pad_width < 0:
        raise ValueError("target_width must be >= current sample width.")
    return np.pad(sample, ((0, 0), (0, pad_width)), mode="constant", constant_values=pad_value)


def _pad_mask(sample: np.ndarray, target_width: int) -> np.ndarray:
    if sample.shape[1] == target_width:
        return sample.astype(bool, copy=True)
    pad_width = target_width - sample.shape[1]
    if pad_width < 0:
        raise ValueError("target_width must be >= current mask width.")
    return np.pad(sample.astype(bool), ((0, 0), (0, pad_width)), mode="constant", constant_values=False)


def _pad_int_matrix(sample: np.ndarray, target_width: int) -> np.ndarray:
    if sample.shape[1] == target_width:
        return sample.astype(int, copy=True)
    pad_width = target_width - sample.shape[1]
    if pad_width < 0:
        raise ValueError("target_width must be >= current sample width.")
    return np.pad(sample.astype(int), ((0, 0), (0, pad_width)), mode="constant", constant_values=0)


def _sample_index_map(sample_ids: np.ndarray) -> dict[str, int]:
    return {str(sample_id): index for index, sample_id in enumerate(sample_ids.tolist())}


def _load_dataset_npz(dataset_path: Path) -> dict[str, np.ndarray]:
    with np.load(dataset_path, allow_pickle=False) as handle:
        return {key: handle[key] for key in handle.files}


def _component_sample(dataset: dict[str, np.ndarray], key: str, sample_index: int) -> np.ndarray:
    return np.asarray(dataset[key][sample_index], dtype=float)


def _component_sum(dataset: dict[str, np.ndarray], sample_index: int, keys: list[str]) -> np.ndarray:
    total = np.zeros_like(dataset[keys[0]][sample_index], dtype=float)
    for key in keys:
        total += np.asarray(dataset[key][sample_index], dtype=float)
    return total


def _flatten_valid(values: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    segments = [values[index, valid_mask[index]] for index in range(values.shape[0])]
    if not segments:
        return np.zeros(0, dtype=float)
    non_empty = [segment for segment in segments if segment.size]
    if not non_empty:
        return np.zeros(0, dtype=float)
    return np.concatenate(non_empty, axis=0)


def _pulsar_rms(values: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    rms = np.zeros(values.shape[0], dtype=float)
    for index in range(values.shape[0]):
        series = values[index, valid_mask[index]]
        if series.size == 0:
            continue
        rms[index] = float(np.sqrt(np.mean(series**2)))
    return rms

def _rms(values: np.ndarray) -> float:
    if values.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(values**2)))



def _weighted_mean(values: np.ndarray, weights: np.ndarray) -> float:
    samples = np.asarray(values, dtype=float)
    sample_weights = np.asarray(weights, dtype=float)
    if samples.size == 0:
        return 0.0
    positive = np.isfinite(samples) & np.isfinite(sample_weights) & (sample_weights > 0.0)
    if np.any(positive):
        return float(np.sum(samples[positive] * sample_weights[positive]) / max(np.sum(sample_weights[positive]), 1.0e-30))
    finite = np.isfinite(samples)
    if not np.any(finite):
        return 0.0
    return float(np.mean(samples[finite]))



def _safe_correlation(x: np.ndarray, y: np.ndarray) -> float:
    x_std = float(np.std(x))
    y_std = float(np.std(y))
    if x.size < 2 or x_std <= 1.0e-30 or y_std <= 1.0e-30:
        return 1.0
    return float(np.corrcoef(x, y)[0, 1])


def _cross_statistic(values: np.ndarray, toa_seconds: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    return residual_cross_statistic(values, toa_seconds, valid_mask)



def _load_config_snapshots(output_path: Path) -> list[dict[str, Any]]:
    snapshot_path = output_path / "config_snapshots.json"
    with snapshot_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, list):
        raise ValueError(f"Config snapshot payload must be a list: {snapshot_path}")
    return [dict(item) for item in payload]



def _config_from_snapshot(snapshot: dict[str, Any]) -> PrototypeConfig:
    with tempfile.TemporaryDirectory() as temp_dir:
        config_path = Path(temp_dir) / "residual_validation_snapshot.yaml"
        with config_path.open("w", encoding="utf-8") as handle:
            yaml.safe_dump(snapshot, handle, sort_keys=False)
        return load_config(config_path)



def _result_component_payload(result: dict[str, Any], key: str) -> list[dict[str, Any]]:
    root, stage, name = _COMPONENT_PATHS[key]
    payload = result[root][stage][name]
    if not isinstance(payload, list):
        raise ValueError(f"Unexpected residual payload type for component {key!r}.")
    return payload



def _result_component_matrix(
    result: dict[str, Any],
    keys: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    schedule = _pack_schedule_payload(result["residual_backbone"]["observation_schedules"])
    total = np.zeros((len(schedule["toa_nominal_counts"]), schedule["toa_seconds"].shape[1]), dtype=float)
    for key in keys:
        total += _pack_component_payload(_result_component_payload(result, key), schedule["toa_nominal_counts"])
    return total, np.asarray(schedule["toa_seconds"], dtype=float), np.asarray(schedule["toa_valid_mask"], dtype=bool)



def _multi_realization_control_metrics(
    snapshot: dict[str, Any],
    component_keys: list[str],
    hd_template: np.ndarray,
    *,
    n_realizations: int = _CONTROL_REALIZATION_COUNT,
) -> dict[str, Any]:
    base_config = _config_from_snapshot(snapshot)
    matrices: list[np.ndarray] = []
    fitted_amplitudes: list[float] = []
    offdiag_correlations: list[float] = []
    offdiag_scatters: list[float] = []
    mean_auto_powers: list[float] = []
    seeds: list[int] = []

    with tempfile.TemporaryDirectory() as temp_dir:
        temp_output_dir = Path(temp_dir)
        for realization_index in range(n_realizations):
            seed = int(base_config.seed + realization_index)
            run_config = replace(
                base_config,
                seed=seed,
                output=replace(
                    base_config.output,
                    directory=str(temp_output_dir),
                    filename=f"control_realization_{realization_index}.json",
                ),
            )
            result = run_pipeline(run_config)
            values, toa_seconds, valid_mask = _result_component_matrix(result, component_keys)
            matrix = _cross_statistic(values, toa_seconds, valid_mask)
            metrics = _matrix_hd_metrics(matrix, hd_template)
            matrices.append(matrix)
            fitted_amplitudes.append(float(metrics["fitted_amplitude"]))
            offdiag_correlations.append(float(metrics["offdiag_correlation"]))
            offdiag_scatters.append(float(metrics["offdiag_residual_scatter"]))
            mean_auto_powers.append(float(metrics["mean_auto_power"]))
            seeds.append(seed)

    mean_matrix = np.mean(np.stack(matrices, axis=0), axis=0)
    summary = _matrix_hd_metrics(mean_matrix, hd_template)
    summary.update(
        {
            "n_realizations": int(n_realizations),
            "seed_sequence": seeds,
            "fitted_amplitude_realization_mean": float(np.mean(fitted_amplitudes)),
            "fitted_amplitude_realization_std": float(np.std(fitted_amplitudes)),
            "offdiag_correlation_realization_mean": float(np.mean(offdiag_correlations)),
            "offdiag_correlation_realization_std": float(np.std(offdiag_correlations)),
            "offdiag_residual_scatter_realization_mean": float(np.mean(offdiag_scatters)),
            "offdiag_residual_scatter_realization_std": float(np.std(offdiag_scatters)),
            "mean_auto_power_realization_mean": float(np.mean(mean_auto_powers)),
            "mean_auto_power_realization_std": float(np.std(mean_auto_powers)),
        }
    )
    return summary


def _matrix_hd_metrics(matrix: np.ndarray, hd_template: np.ndarray) -> dict[str, float]:
    mask = ~np.eye(matrix.shape[0], dtype=bool)
    measured = matrix[mask]
    template = hd_template[mask]
    numerator = float(np.sum(measured * template))
    denominator = float(np.sum(template**2))
    amplitude = numerator / max(denominator, 1.0e-30)
    model = amplitude * hd_template
    model_values = model[mask]
    residual = measured - model_values
    model_rms = float(np.sqrt(np.mean(model_values**2))) if model_values.size else 0.0
    residual_scatter = float(np.sqrt(np.mean(residual**2))) / max(model_rms, 1.0e-30)
    return {
        "fitted_amplitude": amplitude,
        "offdiag_correlation": _safe_correlation(measured, model_values),
        "offdiag_residual_scatter": residual_scatter,
        "offdiag_rms": float(np.sqrt(np.mean(measured**2))) if measured.size else 0.0,
        "mean_auto_power": float(np.mean(np.diag(matrix))) if matrix.size else 0.0,
    }


def _polynomial_leakage_fraction(
    toa_seconds: np.ndarray,
    values: np.ndarray,
    valid_mask: np.ndarray,
    *,
    order: int = 2,
) -> float:
    fractions: list[float] = []
    for index in range(values.shape[0]):
        mask = valid_mask[index]
        t = toa_seconds[index, mask]
        y = values[index, mask]
        if y.size <= order or np.linalg.norm(y) <= 1.0e-30:
            continue
        centered = t - float(np.mean(t))
        scale = max(float(np.std(centered)), 1.0)
        x = centered / scale
        design = np.column_stack([x**power for power in range(order + 1)])
        coefficients, *_ = np.linalg.lstsq(design, y, rcond=None)
        fitted = design @ coefficients
        fractions.append(float(np.linalg.norm(fitted)) / max(float(np.linalg.norm(y)), 1.0e-30))
    if not fractions:
        return 0.0
    return float(np.mean(fractions))


def _component_closure_max_abs(total: np.ndarray, components: list[np.ndarray], valid_mask: np.ndarray) -> float:
    reference = np.zeros_like(total, dtype=float)
    for component in components:
        reference += component
    residual = (total - reference)[valid_mask]
    if residual.size == 0:
        return 0.0
    return float(np.max(np.abs(residual)))


def _foreground_dominance_metrics(dataset: dict[str, np.ndarray], sample_index: int) -> dict[str, float]:
    valid_mask = dataset["toa_valid_mask"][sample_index].astype(bool)
    foreground_total = _component_sum(
        dataset,
        sample_index,
        ["gw_foreground_earth_postfit", "gw_foreground_pulsar_postfit"],
    )
    gw_total = _component_sample(dataset, "gw_total_postfit", sample_index)
    foreground_flat = _flatten_valid(foreground_total, valid_mask)
    gw_flat = _flatten_valid(gw_total, valid_mask)
    pulsar_rms = _pulsar_rms(foreground_total, valid_mask)
    foreground_rms = _rms(foreground_flat)

    split_foreground_map = (
        np.asarray(dataset["split_foreground_mean_map"][sample_index], dtype=float)
        if "split_foreground_mean_map" in dataset
        else np.zeros((1, 1), dtype=float)
    )
    split_foreground_total = (
        np.asarray(dataset["split_foreground_total"][sample_index], dtype=float)
        if "split_foreground_total" in dataset
        else np.zeros(split_foreground_map.shape[0], dtype=float)
    )
    split_background_total = (
        np.asarray(dataset["split_background_total"][sample_index], dtype=float)
        if "split_background_total" in dataset
        else np.zeros(split_foreground_map.shape[0], dtype=float)
    )
    split_foreground_power_total = (
        np.asarray(dataset["split_foreground_power_total"][sample_index], dtype=float)
        if "split_foreground_power_total" in dataset
        else np.zeros(split_foreground_total.shape, dtype=float)
    )
    split_foreground_fourth_total = (
        np.asarray(dataset["split_foreground_fourth_total"][sample_index], dtype=float)
        if "split_foreground_fourth_total" in dataset
        else np.zeros(split_foreground_total.shape, dtype=float)
    )
    split_flat = split_foreground_map.reshape(-1)
    expected_foreground_total = float(np.sum(split_foreground_total))
    expected_gw_total = expected_foreground_total + float(np.sum(split_background_total))
    expected_peak_fraction = float(np.max(split_flat)) / max(float(np.sum(split_flat)), 1.0e-30) if split_flat.size else 0.0
    expected_inverse_neff = float(np.sum(split_flat**2)) / max(float(np.sum(split_flat)) ** 2, 1.0e-30) if split_flat.size else 0.0
    active_frequency_fraction = (
        float(np.count_nonzero(split_foreground_total > 0.0)) / float(split_foreground_total.size)
        if split_foreground_total.size
        else 0.0
    )
    foreground_power_total = np.clip(split_foreground_power_total, 0.0, None)
    foreground_fourth_total = np.clip(split_foreground_fourth_total, 0.0, None)
    expected_foreground_power_total = float(np.sum(foreground_power_total))
    expected_foreground_fourth_total = float(np.sum(foreground_fourth_total))
    expected_power_peak_fraction = (
        float(np.max(foreground_power_total)) / max(expected_foreground_power_total, 1.0e-30)
        if foreground_power_total.size
        else 0.0
    )
    expected_high_to_low_power_ratio = (
        float(foreground_power_total[-1]) / max(float(foreground_power_total[0]), 1.0e-30)
        if foreground_power_total.size >= 2
        else 0.0
    )
    expected_power_inverse_neff_per_frequency = np.divide(
        foreground_fourth_total,
        np.maximum(foreground_power_total**2, 1.0e-30),
    )
    expected_power_weighted_inverse_neff = _weighted_mean(
        expected_power_inverse_neff_per_frequency,
        foreground_power_total,
    )
    realized_foreground_source_count = (
        float(np.asarray(dataset["sample_foreground_source_count"], dtype=float)[sample_index])
        if "sample_foreground_source_count" in dataset
        else 0.0
    )

    return {
        "foreground_rms": foreground_rms,
        "gw_total_rms": _rms(gw_flat),
        "foreground_fraction_of_gw_rms": foreground_rms / max(_rms(gw_flat), 1.0e-30),
        "foreground_peak_to_rms": float(np.max(np.abs(foreground_flat))) / max(foreground_rms, 1.0e-30)
        if foreground_flat.size
        else 0.0,
        "foreground_max_pulsar_rms_over_mean": float(np.max(pulsar_rms)) / max(float(np.mean(pulsar_rms)), 1.0e-30)
        if pulsar_rms.size
        else 0.0,
        "foreground_excess_kurtosis": _excess_kurtosis(foreground_flat),
        "realized_foreground_source_count": realized_foreground_source_count,
        "expected_foreground_total": expected_foreground_total,
        "expected_foreground_fraction_of_gw_mean": expected_foreground_total / max(expected_gw_total, 1.0e-30),
        "expected_peak_fraction": expected_peak_fraction,
        "expected_inverse_neff": expected_inverse_neff,
        "expected_active_frequency_fraction": active_frequency_fraction,
        "expected_foreground_power_total": expected_foreground_power_total,
        "expected_foreground_fourth_total": expected_foreground_fourth_total,
        "expected_power_peak_fraction": expected_power_peak_fraction,
        "expected_high_to_low_power_ratio": expected_high_to_low_power_ratio,
        "expected_power_weighted_inverse_neff": expected_power_weighted_inverse_neff,
    }


def _excess_kurtosis(values: np.ndarray) -> float:
    if values.size < 4:
        return 0.0
    centered = values - float(np.mean(values))
    variance = float(np.mean(centered**2))
    if variance <= 1.0e-30:
        return 0.0
    fourth = float(np.mean(centered**4))
    return fourth / max(variance**2, 1.0e-30) - 3.0


def _common_red_amplitude_metric(dataset: dict[str, np.ndarray], sample_index: int, key: str) -> dict[str, float]:
    valid_mask = dataset["toa_valid_mask"][sample_index].astype(bool)
    toa_seconds = np.asarray(dataset["toa_seconds"][sample_index], dtype=float)
    matrix = _cross_statistic(_component_sample(dataset, key, sample_index), toa_seconds, valid_mask)
    hd_template = np.asarray(dataset["hd_template_matrix"], dtype=float)
    return _matrix_hd_metrics(matrix, hd_template)



def _background_anisotropy_metrics(dataset: dict[str, np.ndarray], sample_index: int) -> dict[str, float]:
    if "background_cross_power" not in dataset:
        fallback = _common_red_amplitude_metric(dataset, sample_index, "gw_background_earth_postfit")
        return {
            "hd_scatter_weighted_mean": float(fallback["offdiag_residual_scatter"]),
            "offdiag_rms_weighted_mean": float(fallback["offdiag_rms"]),
            "fitted_amplitude_weighted_mean": float(fallback["fitted_amplitude"]),
            "anisotropy_contrast_weighted_mean": 0.0,
            "n_frequency_bins": 1.0,
        }

    hd_template = np.asarray(dataset["hd_template_matrix"], dtype=float)
    background_cross_power = np.asarray(dataset["background_cross_power"][sample_index], dtype=float)
    weights = (
        np.asarray(dataset["split_background_power_total"][sample_index], dtype=float)
        if "split_background_power_total" in dataset
        else np.ones(background_cross_power.shape[0], dtype=float)
    )
    scatters: list[float] = []
    offdiag_rms: list[float] = []
    fitted_amplitudes: list[float] = []
    for matrix in background_cross_power:
        metrics = _matrix_hd_metrics(np.asarray(matrix, dtype=float), hd_template)
        scatters.append(float(metrics["offdiag_residual_scatter"]))
        offdiag_rms.append(float(metrics["offdiag_rms"]))
        fitted_amplitudes.append(float(metrics["fitted_amplitude"]))

    anisotropy_contrast = (
        np.asarray(dataset["anisotropy_contrast_per_frequency"][sample_index], dtype=float)
        if "anisotropy_contrast_per_frequency" in dataset
        else np.zeros(background_cross_power.shape[0], dtype=float)
    )
    scatter_array = np.asarray(scatters, dtype=float)
    rms_array = np.asarray(offdiag_rms, dtype=float)
    amplitude_array = np.asarray(fitted_amplitudes, dtype=float)
    return {
        "hd_scatter_weighted_mean": _weighted_mean(scatter_array, weights),
        "offdiag_rms_weighted_mean": _weighted_mean(rms_array, weights),
        "fitted_amplitude_weighted_mean": _weighted_mean(amplitude_array, weights),
        "anisotropy_contrast_weighted_mean": _weighted_mean(anisotropy_contrast, weights),
        "n_frequency_bins": float(scatter_array.size),
    }


def _load_reference_validation_summary(output_path: Path) -> dict[str, Any] | None:
    reference_path = output_path.parent / "residual_v1_small" / "validation_summary.json"
    if output_path.name == "residual_v1_small" or not reference_path.exists():
        return None
    with reference_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    return payload if isinstance(payload, dict) else None


def _comparison_metric(reference: float, current: float, *, higher_is_better: bool) -> dict[str, float | bool]:
    delta = current - reference
    improved = delta > 0.0 if higher_is_better else delta < 0.0
    return {
        "reference": float(reference),
        "current": float(current),
        "delta": float(delta),
        "improved": bool(improved),
    }



def _pilot_parameter_names() -> tuple[str, ...]:
    return tuple(_PILOT_PARAMETER_SPECS.keys())



def _pilot_parameter_value_from_unit(name: str, unit_value: float) -> float:
    spec = _PILOT_PARAMETER_SPECS[name]
    lower = float(spec["lower"])
    upper = float(spec["upper"])
    clipped = float(np.clip(unit_value, 0.0, 1.0))
    if str(spec["scale"]) == "log":
        log_lower = float(np.log10(lower))
        log_upper = float(np.log10(upper))
        return float(10.0 ** (log_lower + clipped * (log_upper - log_lower)))
    return float(lower + clipped * (upper - lower))



def _pilot_parameter_unit_from_value(name: str, value: float) -> float:
    spec = _PILOT_PARAMETER_SPECS[name]
    lower = float(spec["lower"])
    upper = float(spec["upper"])
    if str(spec["scale"]) == "log":
        log_lower = float(np.log10(lower))
        log_upper = float(np.log10(upper))
        return float((np.log10(value) - log_lower) / max(log_upper - log_lower, 1.0e-30))
    return float((value - lower) / max(upper - lower, 1.0e-30))



def _pilot_population_overrides(unit_point: np.ndarray) -> dict[str, float]:
    return {
        name: _pilot_parameter_value_from_unit(name, float(unit_point[index]))
        for index, name in enumerate(_pilot_parameter_names())
    }



def _pilot_unit_coordinates(unit_point: np.ndarray) -> dict[str, float]:
    return {name: float(unit_point[index]) for index, name in enumerate(_pilot_parameter_names())}



def _pilot_rejection_rule_matches(unit_point: np.ndarray) -> list[str]:
    coordinates = _pilot_unit_coordinates(unit_point)
    matched: list[str] = []
    if coordinates["M_BH_max"] > 0.86 and coordinates["phi_star"] > 0.86:
        matched.append("mass_phi_upper_corner")
    if coordinates["phi_star"] > 0.75 and coordinates["beta"] < 0.25 and coordinates["gamma"] < 0.25:
        matched.append("dense_lowbeta_lowgamma_corner")
    return matched



def _lhs_unit_batch(n_samples: int, n_dimensions: int, rng: np.random.Generator) -> np.ndarray:
    design = (np.arange(n_samples, dtype=float)[:, None] + rng.random((n_samples, n_dimensions))) / float(n_samples)
    for dimension in range(n_dimensions):
        rng.shuffle(design[:, dimension])
    return design



def _pairwise_min_distance(points: np.ndarray) -> float:
    samples = np.asarray(points, dtype=float)
    if samples.shape[0] < 2:
        return 0.0
    deltas = samples[:, None, :] - samples[None, :, :]
    distance_matrix = np.sqrt(np.sum(deltas**2, axis=2))
    upper_mask = np.triu(np.ones(distance_matrix.shape, dtype=bool), k=1)
    if not np.any(upper_mask):
        return 0.0
    return float(np.min(distance_matrix[upper_mask]))



def _greedy_maximin_subset(candidates: np.ndarray, n_select: int, initial_points: np.ndarray | None = None) -> np.ndarray:
    candidate_points = np.asarray(candidates, dtype=float)
    if candidate_points.ndim != 2:
        raise ValueError("Candidate points must have shape (n_samples, n_dimensions).")
    if n_select < 0:
        raise ValueError("n_select must be non-negative.")
    if candidate_points.shape[0] < n_select:
        raise ValueError("Not enough candidate points to select the requested maximin subset.")
    if n_select == 0:
        return np.zeros((0, candidate_points.shape[1]), dtype=float)

    available = np.ones(candidate_points.shape[0], dtype=bool)
    if initial_points is not None and np.asarray(initial_points).size:
        initial_array = np.asarray(initial_points, dtype=float)
        distance_to_selected = np.min(
            np.linalg.norm(candidate_points[:, None, :] - initial_array[None, :, :], axis=2),
            axis=1,
        )
    else:
        distance_to_selected = np.full(candidate_points.shape[0], np.inf, dtype=float)

    selected: list[np.ndarray] = []
    for _ in range(n_select):
        available_indices = np.flatnonzero(available)
        if available_indices.size == 0:
            raise ValueError("Candidate pool was exhausted during maximin selection.")
        best_available_index = int(available_indices[np.argmax(distance_to_selected[available_indices])])
        chosen = candidate_points[best_available_index]
        selected.append(chosen.copy())
        available[best_available_index] = False
        new_distance = np.linalg.norm(candidate_points - chosen[None, :], axis=1)
        distance_to_selected = np.minimum(distance_to_selected, new_distance)
    return np.asarray(selected, dtype=float)



def _pilot_anchor_unit_points() -> tuple[list[str], np.ndarray]:
    center = np.full(len(_pilot_parameter_names()), 0.5, dtype=float)
    sample_ids: list[str] = []
    points: list[np.ndarray] = []
    for dimension, name in enumerate(_pilot_parameter_names()):
        low = center.copy()
        low[dimension] = _PILOT_ANCHOR_SHRINK
        if _pilot_rejection_rule_matches(low):
            raise ValueError(f"Pilot low anchor for {name!r} violates the configured rejection rules.")
        sample_ids.append(f"pilot_anchor_{name}_low")
        points.append(low)

        high = center.copy()
        high[dimension] = 1.0 - _PILOT_ANCHOR_SHRINK
        if _pilot_rejection_rule_matches(high):
            raise ValueError(f"Pilot high anchor for {name!r} violates the configured rejection rules.")
        sample_ids.append(f"pilot_anchor_{name}_high")
        points.append(high)

    return sample_ids, np.asarray(points, dtype=float)



def _build_residual_v1_pilot_sample_specs(
    base_config: PrototypeConfig,
    *,
    n_samples: int = _PILOT_DEFAULT_SAMPLE_COUNT,
) -> tuple[list[ResidualSampleSpec], dict[str, Any], dict[str, dict[str, Any]]]:
    anchor_ids, anchor_points = _pilot_anchor_unit_points()
    if n_samples < len(anchor_ids):
        raise ValueError(
            f"Pilot sample count {n_samples} is smaller than the required anchor count {len(anchor_ids)}."
        )

    n_lhs_samples = n_samples - len(anchor_ids)
    rng = np.random.default_rng(int(base_config.seed) + 20260409)
    candidate_pool_target = max(n_lhs_samples * _PILOT_LHS_OVERSAMPLE_FACTOR, n_lhs_samples + _PILOT_LHS_BATCH_SIZE)
    candidate_pool: list[np.ndarray] = []
    candidate_attempts = 0
    rejected_candidates = 0
    rejection_counts = {rule["rule_id"]: 0 for rule in _PILOT_REJECTION_RULES}

    while len(candidate_pool) < candidate_pool_target:
        batch_size = max(_PILOT_LHS_BATCH_SIZE, n_lhs_samples, 1)
        batch = _lhs_unit_batch(batch_size, len(_pilot_parameter_names()), rng)
        for unit_point in batch:
            candidate_attempts += 1
            matched_rules = _pilot_rejection_rule_matches(unit_point)
            if matched_rules:
                rejected_candidates += 1
                for rule_id in matched_rules:
                    rejection_counts[rule_id] += 1
                continue
            candidate_pool.append(np.asarray(unit_point, dtype=float))
            if len(candidate_pool) >= candidate_pool_target:
                break
        if candidate_attempts > max(candidate_pool_target * 32, 8192) and len(candidate_pool) < n_lhs_samples:
            raise ValueError("Unable to build a sufficient accepted pilot candidate pool under the current rejection rules.")

    selected_lhs = _greedy_maximin_subset(np.asarray(candidate_pool, dtype=float), n_lhs_samples, anchor_points)
    all_unit_points = (
        np.vstack([anchor_points, selected_lhs]) if selected_lhs.size else np.asarray(anchor_points, dtype=float)
    )

    sample_specs: list[ResidualSampleSpec] = []
    sample_metadata_by_id: dict[str, dict[str, Any]] = {}

    for index, (sample_id, unit_point) in enumerate(zip(anchor_ids, anchor_points, strict=True)):
        overrides = _pilot_population_overrides(unit_point)
        sample_specs.append(
            ResidualSampleSpec(
                sample_id=sample_id,
                seed=int(base_config.seed + index),
                population_overrides=overrides,
                note="Pilot boundary anchor sample for residual v1 pre-production QC.",
            )
        )
        sample_metadata_by_id[sample_id] = {
            "sampling_source": "anchor",
            "pilot_unit_coordinates": _pilot_unit_coordinates(unit_point),
            "pilot_sampled_parameters": overrides,
        }

    for lhs_index, unit_point in enumerate(selected_lhs):
        sample_id = f"pilot_lhs_{lhs_index:03d}"
        overrides = _pilot_population_overrides(unit_point)
        sample_specs.append(
            ResidualSampleSpec(
                sample_id=sample_id,
                seed=int(base_config.seed + len(anchor_ids) + lhs_index),
                population_overrides=overrides,
                note="Pilot transformed-space LHS sample for residual v1 pre-production QC.",
            )
        )
        sample_metadata_by_id[sample_id] = {
            "sampling_source": "lhs_maximin",
            "pilot_unit_coordinates": _pilot_unit_coordinates(unit_point),
            "pilot_sampled_parameters": overrides,
        }

    sampling_design = {
        "dataset_version": _PILOT_DATASET_VERSION,
        "sampling_method": "transformed-space oversampled LHS candidate pool with greedy maximin subset selection, plus shrunken boundary anchors and two parameter-space hard rejection rules",
        "n_samples_requested": int(n_samples),
        "n_anchor_samples": int(len(anchor_ids)),
        "n_lhs_samples": int(n_lhs_samples),
        "anchor_shrink_fraction": float(_PILOT_ANCHOR_SHRINK),
        "parameter_specifications": _PILOT_PARAMETER_SPECS,
        "rejection_rules": list(_PILOT_REJECTION_RULES),
        "candidate_generation": {
            "candidate_attempts": int(candidate_attempts),
            "accepted_candidates_before_selection": int(len(candidate_pool)),
            "rejected_candidates": int(rejected_candidates),
            "rejection_ratio": float(rejected_candidates) / max(float(candidate_attempts), 1.0),
        },
        "rejection_counts_by_rule": rejection_counts,
        "selected_design_min_distance": _pairwise_min_distance(all_unit_points),
        "selected_lhs_min_distance": _pairwise_min_distance(selected_lhs),
    }
    return sample_specs, sampling_design, sample_metadata_by_id



def _load_json_payload(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)



def _stat_summary(values: np.ndarray) -> dict[str, float]:
    samples = np.asarray(values, dtype=float)
    if samples.size == 0:
        return {
            "min": 0.0,
            "p05": 0.0,
            "median": 0.0,
            "mean": 0.0,
            "p95": 0.0,
            "max": 0.0,
            "std": 0.0,
        }
    return {
        "min": float(np.min(samples)),
        "p05": float(np.percentile(samples, 5.0)),
        "median": float(np.median(samples)),
        "mean": float(np.mean(samples)),
        "p95": float(np.percentile(samples, 95.0)),
        "max": float(np.max(samples)),
        "std": float(np.std(samples)),
    }



def _collect_pilot_metric_payloads(dataset: dict[str, np.ndarray]) -> tuple[list[dict[str, float]], list[dict[str, float]]]:
    foreground_payloads: list[dict[str, float]] = []
    anisotropy_payloads: list[dict[str, float]] = []
    for sample_index in range(int(dataset["core_parameters"].shape[0])):
        foreground_payloads.append(_foreground_dominance_metrics(dataset, sample_index))
        anisotropy_payloads.append(_background_anisotropy_metrics(dataset, sample_index))
    return foreground_payloads, anisotropy_payloads



def _metric_array(payloads: list[dict[str, float]], key: str) -> np.ndarray:
    return np.asarray([float(payload[key]) for payload in payloads], dtype=float)



def _pilot_sample_physics_check(
    dataset: dict[str, np.ndarray],
    sample_index: int,
    foreground_metrics: dict[str, float],
    anisotropy_metrics: dict[str, float],
) -> dict[str, Any]:
    valid_mask = dataset["toa_valid_mask"][sample_index].astype(bool)
    leakage_prefit = _polynomial_leakage_fraction(
        np.asarray(dataset["toa_seconds"][sample_index], dtype=float),
        _component_sample(dataset, "total_prefit", sample_index),
        valid_mask,
    )
    leakage_postfit = _polynomial_leakage_fraction(
        np.asarray(dataset["toa_seconds"][sample_index], dtype=float),
        _component_sample(dataset, "total_postfit", sample_index),
        valid_mask,
    )
    gw_closure = _component_closure_max_abs(
        _component_sample(dataset, "gw_total_postfit", sample_index),
        [
            _component_sample(dataset, "gw_background_earth_postfit", sample_index),
            _component_sample(dataset, "gw_background_pulsar_postfit", sample_index),
            _component_sample(dataset, "gw_foreground_earth_postfit", sample_index),
            _component_sample(dataset, "gw_foreground_pulsar_postfit", sample_index),
        ],
        valid_mask,
    )
    total_closure = _component_closure_max_abs(
        _component_sample(dataset, "total_postfit", sample_index),
        [
            _component_sample(dataset, "gw_total_postfit", sample_index),
            _component_sample(dataset, "white_noise_postfit", sample_index),
            _component_sample(dataset, "red_noise_postfit", sample_index),
            _component_sample(dataset, "dm_noise_postfit", sample_index),
            _component_sample(dataset, "clock_noise_postfit", sample_index),
            _component_sample(dataset, "ephemeris_noise_postfit", sample_index),
        ],
        valid_mask,
    )
    amplitude_scale = max(
        float(np.max(np.abs(_component_sample(dataset, "total_postfit", sample_index)[valid_mask]))),
        1.0e-30,
    )
    closure_tolerance = max(1.0e-18, 1.0e-10 * amplitude_scale)

    foreground_values = np.asarray(
        [
            foreground_metrics["expected_foreground_total"],
            foreground_metrics["expected_foreground_fraction_of_gw_mean"],
            foreground_metrics["expected_active_frequency_fraction"],
            foreground_metrics["expected_foreground_fourth_total"],
            foreground_metrics["expected_power_weighted_inverse_neff"],
            foreground_metrics["expected_high_to_low_power_ratio"],
        ],
        dtype=float,
    )
    anisotropy_values = np.asarray(
        [
            anisotropy_metrics["hd_scatter_weighted_mean"],
            anisotropy_metrics["offdiag_rms_weighted_mean"],
            anisotropy_metrics["fitted_amplitude_weighted_mean"],
            anisotropy_metrics["anisotropy_contrast_weighted_mean"],
            anisotropy_metrics["n_frequency_bins"],
        ],
        dtype=float,
    )
    checks = {
        "timing_fit_improves": leakage_postfit < leakage_prefit,
        "gw_component_closure": gw_closure <= closure_tolerance,
        "total_component_closure": total_closure <= closure_tolerance,
        "foreground_metric_sanity": bool(
            np.all(np.isfinite(foreground_values))
            and foreground_metrics["expected_foreground_total"] >= 0.0
            and 0.0 <= foreground_metrics["expected_foreground_fraction_of_gw_mean"] <= 1.0 + 1.0e-9
            and 0.0 <= foreground_metrics["expected_active_frequency_fraction"] <= 1.0 + 1.0e-9
            and foreground_metrics["expected_foreground_fourth_total"] >= 0.0
            and foreground_metrics["expected_power_weighted_inverse_neff"] >= 0.0
            and foreground_metrics["expected_high_to_low_power_ratio"] >= 0.0
        ),
        "anisotropy_metric_sanity": bool(
            np.all(np.isfinite(anisotropy_values))
            and anisotropy_metrics["hd_scatter_weighted_mean"] >= 0.0
            and anisotropy_metrics["offdiag_rms_weighted_mean"] >= 0.0
            and anisotropy_metrics["n_frequency_bins"] >= 1.0
        ),
    }
    return {
        "passed": bool(all(checks.values())),
        "checks": checks,
        "polynomial_leakage_prefit": leakage_prefit,
        "polynomial_leakage_postfit": leakage_postfit,
        "gw_component_sum_closure_max_abs": gw_closure,
        "total_component_sum_closure_max_abs": total_closure,
        "closure_tolerance": closure_tolerance,
        "expected_foreground_total": float(foreground_metrics["expected_foreground_total"]),
        "expected_foreground_fourth_total": float(foreground_metrics["expected_foreground_fourth_total"]),
        "expected_power_weighted_inverse_neff": float(foreground_metrics["expected_power_weighted_inverse_neff"]),
        "anisotropy_contrast_weighted_mean": float(anisotropy_metrics["anisotropy_contrast_weighted_mean"]),
    }



def _pilot_metric_drift_summary(pilot_values: np.ndarray, reference_values: np.ndarray) -> dict[str, Any]:
    pilot = np.asarray(pilot_values, dtype=float)
    reference = np.asarray(reference_values, dtype=float)
    reference_std = max(float(np.std(reference)), 1.0e-30)
    outside_reference_minmax = float(np.mean((pilot < np.min(reference)) | (pilot > np.max(reference)))) if pilot.size else 0.0
    return {
        "pilot": _stat_summary(pilot),
        "reference": _stat_summary(reference),
        "median_shift_over_reference_std": float(np.median(pilot) - np.median(reference)) / reference_std if pilot.size else 0.0,
        "outside_reference_minmax_fraction": outside_reference_minmax,
    }



def validate_residual_v1_small_dataset(output_dir: str | Path) -> dict[str, Any]:
    output_path = Path(output_dir)
    dataset_path = output_path / "residual_v1_small_dataset.npz"
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {dataset_path}")

    dataset = _load_dataset_npz(dataset_path)
    config_snapshots = _load_config_snapshots(output_path)
    sample_ids = dataset["sample_ids"]
    index_map = _sample_index_map(sample_ids)
    missing_required = [sample_id for sample_id in _REQUIRED_COMPARISON_SAMPLE_IDS if sample_id not in index_map]
    if missing_required:
        raise ValueError(f"Dataset is missing required residual validation samples: {missing_required}")

    hd_template = np.asarray(dataset["hd_template_matrix"], dtype=float)
    sample_sky_schemes = [str(item) for item in dataset["sample_sky_scheme"].tolist()]
    sample_background_modes = (
        [str(item) for item in dataset["sample_background_pulsar_term_mode"].tolist()]
        if "sample_background_pulsar_term_mode" in dataset
        else []
    )
    runtime = {
        "python_executable": str(dataset["runtime_python_executable"][0]),
        "python_version": str(dataset["runtime_python_version"][0]),
        "platform": str(dataset["runtime_platform"][0]),
        "system": str(dataset["runtime_system"][0]),
        "release": str(dataset["runtime_release"][0]),
        "cwd": str(dataset["runtime_cwd"][0]),
        "wsl_detected": bool(dataset["runtime_wsl_detected"][0]),
        "healpy_imported": bool(dataset["runtime_healpy_imported"][0]),
        "healpy_version": None if str(dataset["runtime_healpy_version"][0]) == "" else str(dataset["runtime_healpy_version"][0]),
        "healpy_import_error": None
        if str(dataset["runtime_healpy_import_error"][0]) == ""
        else str(dataset["runtime_healpy_import_error"][0]),
    }

    runtime_check = {
        "passed": runtime["healpy_imported"]
        and runtime["wsl_detected"]
        and all(item == "healpy" for item in sample_sky_schemes)
        and (not sample_background_modes or all(item == "shared_sky_delayed_realization" for item in sample_background_modes)),
        "python_executable": runtime["python_executable"],
        "python_version": runtime["python_version"],
        "wsl_detected": runtime["wsl_detected"],
        "healpy_imported": runtime["healpy_imported"],
        "healpy_version": runtime["healpy_version"],
        "sample_sky_schemes": sample_sky_schemes,
        "sample_background_pulsar_term_modes": sample_background_modes,
        "note": "通过运行时 Python 信息、每个样本写出的 sky_scheme，以及背景 pulsar-term realization mode 联合确认是否走了 WSL + HEALPix shared-sky 路线。",
    }

    hd_control_index = index_map["hd_control"]
    hd_control_metrics = _multi_realization_control_metrics(
        config_snapshots[hd_control_index],
        ["gw_background_earth_postfit"],
        hd_template,
    )
    earth_term_hd_trend = {
        "passed": hd_control_metrics["offdiag_correlation"] > 0.5 and hd_control_metrics["fitted_amplitude"] > 0.0,
        "sample_id": "hd_control",
        **hd_control_metrics,
        "note": "使用真实 TOA 上的公共重叠时间窗线性插值统计量，并对 control 配置做多 realization 平均后再与 HD 模板比较。",
    }

    no_noise_index = index_map["no_noise_gw_control"]
    earth_only_metrics = _multi_realization_control_metrics(
        config_snapshots[no_noise_index],
        ["gw_background_earth_postfit", "gw_foreground_earth_postfit"],
        hd_template,
    )
    full_gw_metrics = _multi_realization_control_metrics(
        config_snapshots[no_noise_index],
        ["gw_total_postfit"],
        hd_template,
    )
    pulsar_term_decoherence = {
        "passed": full_gw_metrics["offdiag_correlation"] < earth_only_metrics["offdiag_correlation"]
        and full_gw_metrics["mean_auto_power"] > 0.5 * earth_only_metrics["mean_auto_power"],
        "sample_id": "no_noise_gw_control",
        "earth_only": earth_only_metrics,
        "earth_plus_pulsar": full_gw_metrics,
        "note": "Earth-only 与 Earth+pulsar 两个 control 都改为多 realization 平均，避免单次抽样主导去相关结论。",
    }

    baseline_index = index_map["baseline_seed0"]
    baseline_mask = dataset["toa_valid_mask"][baseline_index].astype(bool)
    leakage_prefit = _polynomial_leakage_fraction(
        np.asarray(dataset["toa_seconds"][baseline_index], dtype=float),
        _component_sample(dataset, "total_prefit", baseline_index),
        baseline_mask,
    )
    leakage_postfit = _polynomial_leakage_fraction(
        np.asarray(dataset["toa_seconds"][baseline_index], dtype=float),
        _component_sample(dataset, "total_postfit", baseline_index),
        baseline_mask,
    )
    gw_closure = _component_closure_max_abs(
        _component_sample(dataset, "gw_total_postfit", baseline_index),
        [
            _component_sample(dataset, "gw_background_earth_postfit", baseline_index),
            _component_sample(dataset, "gw_background_pulsar_postfit", baseline_index),
            _component_sample(dataset, "gw_foreground_earth_postfit", baseline_index),
            _component_sample(dataset, "gw_foreground_pulsar_postfit", baseline_index),
        ],
        baseline_mask,
    )
    total_closure = _component_closure_max_abs(
        _component_sample(dataset, "total_postfit", baseline_index),
        [
            _component_sample(dataset, "gw_total_postfit", baseline_index),
            _component_sample(dataset, "white_noise_postfit", baseline_index),
            _component_sample(dataset, "red_noise_postfit", baseline_index),
            _component_sample(dataset, "dm_noise_postfit", baseline_index),
            _component_sample(dataset, "clock_noise_postfit", baseline_index),
            _component_sample(dataset, "ephemeris_noise_postfit", baseline_index),
        ],
        baseline_mask,
    )
    amplitude_scale = max(
        float(np.max(np.abs(_component_sample(dataset, "total_postfit", baseline_index)[baseline_mask]))),
        1.0e-30,
    )
    closure_tolerance = max(1.0e-18, 1.0e-10 * amplitude_scale)
    timing_fit_and_closure = {
        "passed": leakage_postfit < leakage_prefit and gw_closure <= closure_tolerance and total_closure <= closure_tolerance,
        "sample_id": "baseline_seed0",
        "polynomial_leakage_prefit": leakage_prefit,
        "polynomial_leakage_postfit": leakage_postfit,
        "gw_component_sum_closure_max_abs": gw_closure,
        "total_component_sum_closure_max_abs": total_closure,
        "closure_tolerance": closure_tolerance,
        "note": "多项式污染压低采用对总 residual 的直接多项式拟合比例；closure 检验为严格样本级求和。",
    }

    beta_low_metrics = _foreground_dominance_metrics(dataset, index_map["beta_low"])
    beta_high_metrics = _foreground_dominance_metrics(dataset, index_map["beta_high"])
    beta_high_frequency_or_foreground = {
        "passed": beta_high_metrics["expected_high_to_low_power_ratio"] < beta_low_metrics["expected_high_to_low_power_ratio"],
        "low_sample_id": "beta_low",
        "high_sample_id": "beta_high",
        "low_metrics": beta_low_metrics,
        "high_metrics": beta_high_metrics,
        "note": "采用 split-level foreground power 的 high/low ratio 作为更稳定的 residual-level beta proxy；beta 增大时高频相对功率应下降。",
    }

    mbh_low_metrics = _foreground_dominance_metrics(dataset, index_map["mbh_low"])
    mbh_high_metrics = _foreground_dominance_metrics(dataset, index_map["mbh_high"])
    mbh_bright_source_dominance = {
        "passed": mbh_high_metrics["expected_foreground_fourth_total"] > mbh_low_metrics["expected_foreground_fourth_total"]
        and mbh_high_metrics["expected_power_weighted_inverse_neff"]
        > mbh_low_metrics["expected_power_weighted_inverse_neff"],
        "low_sample_id": "mbh_low",
        "high_sample_id": "mbh_high",
        "low_metrics": mbh_low_metrics,
        "high_metrics": mbh_high_metrics,
        "note": "关键检查改为优先采用 split-level foreground shot-noise 二/四阶矩：要求 high-M_BH,max 同时提升 foreground fourth-moment total 与按 foreground power 加权的 inverse-Neff，从而直接追踪 bright-source tail dominance，而不再主要依赖一阶 mean-map。",
    }

    bbh_low_metrics = _background_anisotropy_metrics(dataset, index_map["bbh_low"])
    bbh_high_metrics = _background_anisotropy_metrics(dataset, index_map["bbh_high"])
    bbh_anisotropy = {
        "passed": bbh_high_metrics["anisotropy_contrast_weighted_mean"]
        > bbh_low_metrics["anisotropy_contrast_weighted_mean"]
        or bbh_high_metrics["hd_scatter_weighted_mean"] > bbh_low_metrics["hd_scatter_weighted_mean"],
        "low_sample_id": "bbh_low",
        "high_sample_id": "bbh_high",
        "low_metrics": bbh_low_metrics,
        "high_metrics": bbh_high_metrics,
        "note": "优先比较 background Earth-term response 的按频率加权 anisotropy contrast；若旧数据集缺少该导出量，则退回到加权 HD scatter 诊断。这样可以降低对单个 residual realization fitted amplitude 的耦合。",
    }

    phi_low_metrics = _foreground_dominance_metrics(dataset, index_map["phi_low"])
    phi_high_metrics = _foreground_dominance_metrics(dataset, index_map["phi_high"])
    phi_common_red_amplitude = {
        "passed": phi_high_metrics["expected_foreground_total"] > phi_low_metrics["expected_foreground_total"]
        and phi_high_metrics["expected_active_frequency_fraction"] >= phi_low_metrics["expected_active_frequency_fraction"],
        "low_sample_id": "phi_low",
        "high_sample_id": "phi_high",
        "low_metrics": phi_low_metrics,
        "high_metrics": phi_high_metrics,
        "note": "采用 split-level expected foreground total 与 active-frequency fraction 作为 merger-rate normalization 对 foreground occupancy 的稳定 proxy，避免单次空 catalog realization 退化。",
    }

    checks = {
        "runtime_healpy_route": runtime_check,
        "earth_term_hd_trend": earth_term_hd_trend,
        "pulsar_term_decoherence": pulsar_term_decoherence,
        "timing_fit_and_closure": timing_fit_and_closure,
        "beta_high_frequency_or_foreground": beta_high_frequency_or_foreground,
        "mbh_bright_source_dominance": mbh_bright_source_dominance,
        "bbh_anisotropy_vs_hd_scatter": bbh_anisotropy,
        "phi_common_red_amplitude": phi_common_red_amplitude,
    }
    physics_check_keys = (
        "earth_term_hd_trend",
        "pulsar_term_decoherence",
        "timing_fit_and_closure",
        "beta_high_frequency_or_foreground",
        "mbh_bright_source_dominance",
        "bbh_anisotropy_vs_hd_scatter",
        "phi_common_red_amplitude",
    )

    physics_passed = all(checks[key]["passed"] for key in physics_check_keys)
    overall_passed = bool(physics_passed and runtime_check["passed"])

    reference_summary = _load_reference_validation_summary(output_path)
    comparison_to_reference: dict[str, Any] | None = None
    if reference_summary is not None and isinstance(reference_summary.get("checks"), dict):
        reference_checks = reference_summary["checks"]
        reference_pulsar_term = reference_checks.get("pulsar_term_decoherence", {})
        reference_earth_term = reference_checks.get("earth_term_hd_trend", {})
        reference_beta = reference_checks.get("beta_high_frequency_or_foreground", {})
        reference_mbh = reference_checks.get("mbh_bright_source_dominance", {})
        reference_bbh = reference_checks.get("bbh_anisotropy_vs_hd_scatter", {})
        reference_phi = reference_checks.get("phi_common_red_amplitude", {})
        reference_pass_count = sum(bool(reference_checks.get(key, {}).get("passed", False)) for key in physics_check_keys)
        current_pass_count = sum(bool(checks[key]["passed"]) for key in physics_check_keys)
        reference_mbh_delta = float(
            reference_mbh.get("high_metrics", {}).get(
                "expected_power_weighted_inverse_neff",
                reference_mbh.get("high_metrics", {}).get(
                    "expected_peak_fraction",
                    reference_mbh.get("high_metrics", {}).get("foreground_peak_to_rms", 0.0),
                ),
            )
        ) - float(
            reference_mbh.get("low_metrics", {}).get(
                "expected_power_weighted_inverse_neff",
                reference_mbh.get("low_metrics", {}).get(
                    "expected_peak_fraction",
                    reference_mbh.get("low_metrics", {}).get("foreground_peak_to_rms", 0.0),
                ),
            )
        )
        current_mbh_delta = float(
            mbh_high_metrics["expected_power_weighted_inverse_neff"]
            - mbh_low_metrics["expected_power_weighted_inverse_neff"]
        )
        reference_bbh_delta = float(
            reference_bbh.get("high_metrics", {}).get(
                "anisotropy_contrast_weighted_mean",
                reference_bbh.get("high_metrics", {}).get("offdiag_residual_scatter", 0.0),
            )
        ) - float(
            reference_bbh.get("low_metrics", {}).get(
                "anisotropy_contrast_weighted_mean",
                reference_bbh.get("low_metrics", {}).get("offdiag_residual_scatter", 0.0),
            )
        )
        current_bbh_delta = float(
            bbh_high_metrics["anisotropy_contrast_weighted_mean"]
            - bbh_low_metrics["anisotropy_contrast_weighted_mean"]
        )
        reference_phi_delta = float(
            reference_phi.get("high_metrics", {}).get(
                "expected_foreground_total",
                reference_phi.get("high_metrics", {}).get("offdiag_rms", 0.0),
            )
        ) - float(
            reference_phi.get("low_metrics", {}).get(
                "expected_foreground_total",
                reference_phi.get("low_metrics", {}).get("offdiag_rms", 0.0),
            )
        )
        current_phi_delta = float(phi_high_metrics["expected_foreground_total"] - phi_low_metrics["expected_foreground_total"])
        comparison_to_reference = {
            "reference_output_directory": reference_summary.get(
                "output_directory",
                str((output_path.parent / "residual_v1_small").as_posix()),
            ),
            "reference_dataset_version": reference_summary.get("dataset_version", "residual_v1_small"),
            "reference_physics_passed": bool(reference_summary.get("physics_passed", False)),
            "current_physics_passed": physics_passed,
            "physics_pass_count": {
                "reference": int(reference_pass_count),
                "current": int(current_pass_count),
                "delta": int(current_pass_count - reference_pass_count),
            },
            "earth_term_hd_trend": _comparison_metric(
                float(reference_earth_term.get("offdiag_correlation", 0.0)),
                float(earth_term_hd_trend["offdiag_correlation"]),
                higher_is_better=True,
            ),
            "pulsar_term_decoherence": _comparison_metric(
                float(reference_pulsar_term.get("earth_plus_pulsar", {}).get("offdiag_correlation", 0.0))
                - float(reference_pulsar_term.get("earth_only", {}).get("offdiag_correlation", 0.0)),
                float(full_gw_metrics["offdiag_correlation"] - earth_only_metrics["offdiag_correlation"]),
                higher_is_better=False,
            ),
            "beta_high_frequency_or_foreground": _comparison_metric(
                float(reference_beta.get("high_metrics", {}).get("expected_high_to_low_power_ratio", 0.0))
                - float(reference_beta.get("low_metrics", {}).get("expected_high_to_low_power_ratio", 0.0)),
                float(
                    beta_high_metrics["expected_high_to_low_power_ratio"]
                    - beta_low_metrics["expected_high_to_low_power_ratio"]
                ),
                higher_is_better=False,
            ),
            "mbh_bright_source_dominance": _comparison_metric(
                reference_mbh_delta,
                current_mbh_delta,
                higher_is_better=True,
            ),
            "bbh_anisotropy_vs_hd_scatter": _comparison_metric(
                reference_bbh_delta,
                current_bbh_delta,
                higher_is_better=True,
            ),
            "phi_common_red_amplitude": _comparison_metric(
                reference_phi_delta,
                current_phi_delta,
                higher_is_better=True,
            ),
        }

    if comparison_to_reference is not None:
        if bool(comparison_to_reference["pulsar_term_decoherence"]["improved"]) and physics_passed:
            recommendation = {
                "action": "sharedsky_upgrade_validated",
                "justification": "The shared-sky delayed pulsar-term upgrade improves the targeted Earth+pulsar coherence behavior and the current small residual dataset passes the tracked residual-level physics checks.",
            }
        elif bool(comparison_to_reference["pulsar_term_decoherence"]["improved"]):
            recommendation = {
                "action": "sharedsky_upgrade_partially_validated",
                "justification": "The shared-sky delayed pulsar-term upgrade improves the targeted common-vs-pulsar residual behavior relative to outputs/residual_v1_small, but some residual-level trend checks still fail in this small validation round.",
            }
        else:
            recommendation = {
                "action": "sharedsky_upgrade_did_not_fix_core_issue",
                "justification": "Compared with outputs/residual_v1_small, the shared-sky delayed pulsar-term upgrade does not improve the targeted residual-level coherence metric enough to claim the core issue is resolved.",
            }
    elif physics_passed:
        recommendation = {
            "action": "do_not_upgrade_now",
            "justification": "Residual v1 small dataset reproduces the main residual-level physical trends expected in this round, so the highest-value next step is to use or expand this validated version rather than immediately modify physics code.",
        }
    else:
        recommendation = {
            "action": "investigate_residual_level_failures_after_sharedsky_upgrade",
            "justification": "This output includes the shared-sky delayed pulsar-term implementation, but the tracked residual-level checks are still not all passing and require follow-up diagnosis rather than reverting to the legacy independent-realization model.",
        }

    summary = {
        "dataset_version": "residual_v1_small",
        "output_directory": output_path,
        "dataset_path": dataset_path,
        "dataset_index_path": output_path / "dataset_index.json",
        "run_environment_path": output_path / "run_environment.json",
        "n_samples": int(dataset["core_parameters"].shape[0]),
        "sample_ids": sample_ids.tolist(),
        "checks": checks,
        "comparison_to_reference": comparison_to_reference,
        "physics_passed": physics_passed,
        "overall_passed": overall_passed,
        "recommendation": recommendation,
        "caveats": [
            "Residual-level cross statistic 已改为基于真实 TOA 公共重叠时间窗的线性插值时间平均统计量；它比 index truncation 更物理，但仍属于轻量近似而非最优异步 PTA 频域估计器。",
            "hd_control 与 no_noise_gw_control 已改为多 realization 平均；当前默认 16 个 realization，以降低 WSL + HEALPix 路线下 control 统计量被小样本偶然性翻转的风险。",
            "beta 验证现优先使用 split-level foreground power 的 high/low ratio；M_BH,max 验证继续优先使用 split-level foreground shot-noise 二/四阶矩（foreground fourth moment 与 power-weighted inverse-Neff）；phi_star 仍使用 split-level expected foreground occupancy。realized post-fit foreground residual 保留为补充诊断，但不再作为这些检查的唯一判据。",
        ],
    }

    summary_path = _write_json(output_path / "validation_summary.json", summary)

    report_lines = [
        "# residual v1 small dataset validation",
        "",
        f"- dataset: `{dataset_path.as_posix()}`",
        f"- n_samples: {int(dataset['core_parameters'].shape[0])}",
        f"- physics_passed: {physics_passed}",
        f"- overall_passed: {overall_passed}",
        "",
        "## Runtime / HEALPix route",
        f"- python_executable: `{runtime['python_executable']}`",
        f"- healpy_imported: {runtime['healpy_imported']}",
        f"- healpy_version: {runtime['healpy_version']}",
        f"- wsl_detected: {runtime['wsl_detected']}",
        f"- sky_schemes: {', '.join(sample_sky_schemes)}",
        f"- background_pulsar_term_modes: {', '.join(sample_background_modes) if sample_background_modes else 'n/a'}",
        "",
        "## Residual-level checks",
        (
            "- Earth-term HD trend: passed="
            f"{earth_term_hd_trend['passed']}, corr={earth_term_hd_trend['offdiag_correlation']:.4f}, "
            f"amp={earth_term_hd_trend['fitted_amplitude']:.6e}, scatter={earth_term_hd_trend['offdiag_residual_scatter']:.4f}, "
            f"n_realizations={earth_term_hd_trend['n_realizations']}"
        ),
        (
            "- Pulsar-term decoherence: passed="
            f"{pulsar_term_decoherence['passed']}, earth_corr={earth_only_metrics['offdiag_correlation']:.4f}, "
            f"full_corr={full_gw_metrics['offdiag_correlation']:.4f}, "
            f"earth_auto={earth_only_metrics['mean_auto_power']:.6e}, full_auto={full_gw_metrics['mean_auto_power']:.6e}, "
            f"n_realizations={earth_only_metrics['n_realizations']}"
        ),
        (
            "- Timing fit and closure: passed="
            f"{timing_fit_and_closure['passed']}, leakage_prefit={leakage_prefit:.4f}, "
            f"leakage_postfit={leakage_postfit:.4f}, gw_closure={gw_closure:.6e}, total_closure={total_closure:.6e}"
        ),
        (
            "- beta trend: passed="
            f"{beta_high_frequency_or_foreground['passed']}, hl_power_ratio_low={beta_low_metrics['expected_high_to_low_power_ratio']:.6e}, "
            f"hl_power_ratio_high={beta_high_metrics['expected_high_to_low_power_ratio']:.6e}, "
            f"fg_dom_low={beta_low_metrics['foreground_fraction_of_gw_rms']:.6e}, fg_dom_high={beta_high_metrics['foreground_fraction_of_gw_rms']:.6e}"
        ),
        (
            "- M_BH,max bright-source dominance: passed="
            f"{mbh_bright_source_dominance['passed']}, fg_fourth_low={mbh_low_metrics['expected_foreground_fourth_total']:.6e}, "
            f"fg_fourth_high={mbh_high_metrics['expected_foreground_fourth_total']:.6e}, "
            f"pw_inv_neff_low={mbh_low_metrics['expected_power_weighted_inverse_neff']:.6e}, "
            f"pw_inv_neff_high={mbh_high_metrics['expected_power_weighted_inverse_neff']:.6e}, "
            f"fg_power_low={mbh_low_metrics['expected_foreground_power_total']:.6e}, "
            f"fg_power_high={mbh_high_metrics['expected_foreground_power_total']:.6e}, "
            f"realized_fg_count_low={mbh_low_metrics['realized_foreground_source_count']:.0f}, "
            f"realized_fg_count_high={mbh_high_metrics['realized_foreground_source_count']:.0f}"
        ),
        (
            "- b_BH response anisotropy: passed="
            f"{bbh_anisotropy['passed']}, contrast_low={bbh_low_metrics['anisotropy_contrast_weighted_mean']:.6e}, "
            f"contrast_high={bbh_high_metrics['anisotropy_contrast_weighted_mean']:.6e}, "
            f"weighted_scatter_low={bbh_low_metrics['hd_scatter_weighted_mean']:.6e}, "
            f"weighted_scatter_high={bbh_high_metrics['hd_scatter_weighted_mean']:.6e}"
        ),
        (
            "- phi_star foreground occupancy: passed="
            f"{phi_common_red_amplitude['passed']}, expected_fg_total_low={phi_low_metrics['expected_foreground_total']:.6e}, "
            f"expected_fg_total_high={phi_high_metrics['expected_foreground_total']:.6e}, "
            f"active_freq_low={phi_low_metrics['expected_active_frequency_fraction']:.6e}, "
            f"active_freq_high={phi_high_metrics['expected_active_frequency_fraction']:.6e}"
        ),
        "",
        "## Recommendation",
        f"- action: {recommendation['action']}",
        f"- justification: {recommendation['justification']}",
    ]
    if comparison_to_reference is not None:
        report_lines.extend(
            [
                "",
                "## Comparison to reference residual_v1_small",
                f"- reference_output_directory: {comparison_to_reference['reference_output_directory']}",
                "- physics_pass_count: "
                f"reference={comparison_to_reference['physics_pass_count']['reference']}, "
                f"current={comparison_to_reference['physics_pass_count']['current']}, "
                f"delta={comparison_to_reference['physics_pass_count']['delta']}",
                "- earth_term_hd_trend offdiag correlation: "
                f"reference={comparison_to_reference['earth_term_hd_trend']['reference']:.4f}, "
                f"current={comparison_to_reference['earth_term_hd_trend']['current']:.4f}, "
                f"delta={comparison_to_reference['earth_term_hd_trend']['delta']:.4f}",
                "- pulsar_term_decoherence (full_corr - earth_corr): "
                f"reference={comparison_to_reference['pulsar_term_decoherence']['reference']:.4f}, "
                f"current={comparison_to_reference['pulsar_term_decoherence']['current']:.4f}, "
                f"delta={comparison_to_reference['pulsar_term_decoherence']['delta']:.4f}, "
                f"improved={comparison_to_reference['pulsar_term_decoherence']['improved']}",
                "- beta trend proxy (high-low expected foreground power ratio): "
                f"reference={comparison_to_reference['beta_high_frequency_or_foreground']['reference']:.6e}, "
                f"current={comparison_to_reference['beta_high_frequency_or_foreground']['current']:.6e}, "
                f"delta={comparison_to_reference['beta_high_frequency_or_foreground']['delta']:.6e}",
                "- M_BH,max trend proxy (high-low power-weighted inverse Neff): "
                f"reference={comparison_to_reference['mbh_bright_source_dominance']['reference']:.6e}, "
                f"current={comparison_to_reference['mbh_bright_source_dominance']['current']:.6e}, "
                f"delta={comparison_to_reference['mbh_bright_source_dominance']['delta']:.6e}",
                "- b_BH trend proxy (high-low response anisotropy contrast): "
                f"reference={comparison_to_reference['bbh_anisotropy_vs_hd_scatter']['reference']:.6e}, "
                f"current={comparison_to_reference['bbh_anisotropy_vs_hd_scatter']['current']:.6e}, "
                f"delta={comparison_to_reference['bbh_anisotropy_vs_hd_scatter']['delta']:.6e}",
                "- phi_star trend proxy (high-low expected foreground total): "
                f"reference={comparison_to_reference['phi_common_red_amplitude']['reference']:.6e}, "
                f"current={comparison_to_reference['phi_common_red_amplitude']['current']:.6e}, "
                f"delta={comparison_to_reference['phi_common_red_amplitude']['delta']:.6e}",
            ]
        )
    report_lines.extend(["", "## Caveats"])
    report_lines.extend(f"- {item}" for item in summary["caveats"])
    validation_report_path = output_path / "validation_report.md"
    validation_report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    summary["validation_summary_path"] = summary_path
    summary["validation_report_path"] = validation_report_path
    return summary


def validate_residual_v1_pilot_dataset(
    output_dir: str | Path,
    *,
    audit_sample_size: int = _PILOT_DEFAULT_AUDIT_SIZE,
) -> dict[str, Any]:
    output_path = Path(output_dir)
    dataset_path = output_path / _PILOT_DATASET_FILENAME
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {dataset_path}")

    dataset = _load_dataset_npz(dataset_path)
    dataset_index_path = output_path / "dataset_index.json"
    config_snapshot_path = output_path / "config_snapshots.json"
    run_environment_path = output_path / "run_environment.json"
    dataset_index = _load_json_payload(dataset_index_path)
    config_snapshots = _load_config_snapshots(output_path)
    sample_records = list(dataset_index.get("sample_records", [])) if isinstance(dataset_index, dict) else []
    sampling_design = dict(dataset_index.get("sampling_design", {})) if isinstance(dataset_index, dict) else {}
    sample_ids = [str(item) for item in dataset["sample_ids"].tolist()]
    n_samples = int(dataset["core_parameters"].shape[0])
    expected_n_samples = int(sampling_design.get("n_samples_requested", _PILOT_DEFAULT_SAMPLE_COUNT))

    sample_sky_schemes = [str(item) for item in dataset["sample_sky_scheme"].tolist()]
    sample_background_modes = (
        [str(item) for item in dataset["sample_background_pulsar_term_mode"].tolist()]
        if "sample_background_pulsar_term_mode" in dataset
        else []
    )
    runtime = {
        "python_executable": str(dataset["runtime_python_executable"][0]),
        "python_version": str(dataset["runtime_python_version"][0]),
        "platform": str(dataset["runtime_platform"][0]),
        "system": str(dataset["runtime_system"][0]),
        "release": str(dataset["runtime_release"][0]),
        "cwd": str(dataset["runtime_cwd"][0]),
        "wsl_detected": bool(dataset["runtime_wsl_detected"][0]),
        "healpy_imported": bool(dataset["runtime_healpy_imported"][0]),
        "healpy_version": None if str(dataset["runtime_healpy_version"][0]) == "" else str(dataset["runtime_healpy_version"][0]),
        "healpy_import_error": None
        if str(dataset["runtime_healpy_import_error"][0]) == ""
        else str(dataset["runtime_healpy_import_error"][0]),
    }
    runtime_check = {
        "passed": runtime["healpy_imported"]
        and runtime["wsl_detected"]
        and all(item == "healpy" for item in sample_sky_schemes)
        and (not sample_background_modes or all(item == "shared_sky_delayed_realization" for item in sample_background_modes)),
        **runtime,
        "sample_sky_schemes": sample_sky_schemes,
        "sample_background_pulsar_term_modes": sample_background_modes,
        "note": "通过运行时 Python 信息、每个样本写出的 sky_scheme，以及背景 pulsar-term realization mode 联合确认 pilot 是否走了 WSL + HEALPix shared-sky 路线。",
    }

    required_paths = {
        "dataset_path": dataset_path,
        "dataset_index_path": dataset_index_path,
        "config_snapshot_path": config_snapshot_path,
        "run_environment_path": run_environment_path,
    }
    required_file_sizes = {
        name: int(path.stat().st_size) if path.exists() else 0
        for name, path in required_paths.items()
    }
    missing_run_outputs: list[str] = []
    unreadable_run_outputs: list[str] = []
    incomplete_run_outputs: list[str] = []
    run_output_sizes: list[int] = []
    required_run_keys = (
        "metadata",
        "residual_backbone",
        "gw_residuals",
        "residual_v1",
        "split",
        "pta_response",
        "config_snapshot",
    )
    for record in sample_records:
        run_output_json = str(record.get("run_output_json", "")).strip()
        sample_id = str(record.get("sample_id", "unknown"))
        if not run_output_json:
            missing_run_outputs.append(sample_id)
            continue
        run_path = Path(run_output_json)
        if not run_path.exists():
            missing_run_outputs.append(sample_id)
            continue
        run_output_sizes.append(int(run_path.stat().st_size))
        try:
            payload = _load_json_payload(run_path)
        except Exception:
            unreadable_run_outputs.append(sample_id)
            continue
        if not isinstance(payload, dict) or any(key not in payload for key in required_run_keys):
            incomplete_run_outputs.append(sample_id)

    file_integrity = {
        "passed": all(size > 0 for size in required_file_sizes.values())
        and len(sample_records) == n_samples
        and not missing_run_outputs
        and not unreadable_run_outputs
        and not incomplete_run_outputs,
        "required_file_sizes_bytes": required_file_sizes,
        "run_output_count": int(len(sample_records)),
        "run_output_min_size_bytes": int(min(run_output_sizes)) if run_output_sizes else 0,
        "run_output_median_size_bytes": float(np.median(np.asarray(run_output_sizes, dtype=float))) if run_output_sizes else 0.0,
        "run_output_max_size_bytes": int(max(run_output_sizes)) if run_output_sizes else 0,
        "missing_run_outputs": missing_run_outputs,
        "unreadable_run_outputs": unreadable_run_outputs,
        "incomplete_run_outputs": incomplete_run_outputs,
    }

    required_dataset_fields = (
        "sample_ids",
        "sample_seeds",
        "sample_notes",
        "sample_sky_scheme",
        "sample_background_pulsar_term_mode",
        "sample_foreground_source_count",
        "core_parameter_names",
        "core_parameters",
        "toa_counts",
        "toa_seconds",
        "observing_frequency_mhz",
        "toa_valid_mask",
        "gw_total_postfit",
        "white_noise_postfit",
        "red_noise_postfit",
        "dm_noise_postfit",
        "total_postfit",
        "split_foreground_total",
        "split_background_total",
        "split_foreground_power_total",
        "split_foreground_fourth_total",
        "split_background_power_total",
        "background_cross_power",
        "anisotropy_contrast_per_frequency",
    )
    missing_dataset_fields = [key for key in required_dataset_fields if key not in dataset]
    sample_aligned_fields = tuple(key for key in required_dataset_fields if key != "core_parameter_names")
    shape_mismatches = {
        key: list(np.asarray(dataset[key]).shape)
        for key in sample_aligned_fields
        if key in dataset and np.asarray(dataset[key]).ndim >= 1 and np.asarray(dataset[key]).shape[0] != n_samples
    }
    field_consistency = {
        "passed": not missing_dataset_fields
        and not shape_mismatches
        and len(sample_ids) == len(set(sample_ids))
        and len(config_snapshots) == n_samples
        and len(sample_records) == n_samples,
        "missing_dataset_fields": missing_dataset_fields,
        "shape_mismatches": shape_mismatches,
        "unique_sample_ids": int(len(set(sample_ids))),
        "config_snapshot_count": int(len(config_snapshots)),
        "sample_record_count": int(len(sample_records)),
    }

    bad_sample_ids: list[str] = []
    for sample_index, sample_id in enumerate(sample_ids):
        valid_mask = np.asarray(dataset["toa_valid_mask"][sample_index], dtype=bool)
        total_postfit = np.asarray(dataset["total_postfit"][sample_index], dtype=float)
        core_vector = np.asarray(dataset["core_parameters"][sample_index], dtype=float)
        if (
            not np.any(valid_mask)
            or not np.all(np.isfinite(total_postfit[valid_mask]))
            or not np.all(np.isfinite(core_vector))
            or int(np.sum(valid_mask)) <= 0
        ):
            bad_sample_ids.append(sample_id)
    failure_sample_ids = sorted(set(missing_run_outputs + unreadable_run_outputs + incomplete_run_outputs))
    sample_reliability = {
        "passed": n_samples == expected_n_samples and not failure_sample_ids and not bad_sample_ids,
        "requested_sample_count": expected_n_samples,
        "produced_sample_count": n_samples,
        "failure_sample_count": int(len(failure_sample_ids)),
        "failure_sample_rate": float(len(failure_sample_ids)) / max(float(expected_n_samples), 1.0),
        "bad_sample_count": int(len(bad_sample_ids)),
        "bad_sample_rate": float(len(bad_sample_ids)) / max(float(n_samples), 1.0),
        "failure_sample_ids": failure_sample_ids,
        "bad_sample_ids": bad_sample_ids,
    }

    core_name_to_index = {str(name): index for index, name in enumerate(dataset["core_parameter_names"].tolist())}
    parameter_coverage: dict[str, Any] = {"parameters": {}}
    parameter_ranges_passed = True
    for name in _pilot_parameter_names():
        values = np.asarray(dataset["core_parameters"][:, core_name_to_index[name]], dtype=float)
        unit_values = np.asarray([_pilot_parameter_unit_from_value(name, float(value)) for value in values], dtype=float)
        bin_counts, _ = np.histogram(unit_values, bins=8, range=(0.0, 1.0))
        lower = float(_PILOT_PARAMETER_SPECS[name]["lower"])
        upper = float(_PILOT_PARAMETER_SPECS[name]["upper"])
        in_range = bool(np.all(values >= lower - 1.0e-12 * max(abs(lower), 1.0)) and np.all(values <= upper + 1.0e-12 * max(abs(upper), 1.0)))
        parameter_ranges_passed = parameter_ranges_passed and in_range
        parameter_coverage["parameters"][name] = {
            "scale": _PILOT_PARAMETER_SPECS[name]["scale"],
            "lower_bound": lower,
            "upper_bound": upper,
            "observed_min": float(np.min(values)),
            "observed_max": float(np.max(values)),
            "observed_unit_min": float(np.min(unit_values)),
            "observed_unit_max": float(np.max(unit_values)),
            "bin_counts_8": bin_counts.tolist(),
            "occupied_bins_8": int(np.count_nonzero(bin_counts)),
            "in_range": in_range,
        }
    parameter_coverage["passed"] = parameter_ranges_passed

    foreground_payloads, anisotropy_payloads = _collect_pilot_metric_payloads(dataset)
    occupancy_values = _metric_array(foreground_payloads, "expected_foreground_total")
    foreground_budget_values = _metric_array(foreground_payloads, "expected_foreground_fraction_of_gw_mean")
    background_budget_values = 1.0 - foreground_budget_values
    foreground_fourth_values = _metric_array(foreground_payloads, "expected_foreground_fourth_total")
    inverse_neff_values = _metric_array(foreground_payloads, "expected_power_weighted_inverse_neff")
    high_low_ratio_values = _metric_array(foreground_payloads, "expected_high_to_low_power_ratio")
    anisotropy_contrast_values = _metric_array(anisotropy_payloads, "anisotropy_contrast_weighted_mean")

    drift_summary: dict[str, Any] = {
        "reference_output_directory": str(_PILOT_REFERENCE_OUTPUT_DIR.as_posix()),
        "reference_available": False,
        "metrics": {},
        "alert_metrics": [],
    }
    if _PILOT_REFERENCE_OUTPUT_DIR.exists():
        reference_dataset_path = _PILOT_REFERENCE_OUTPUT_DIR / "residual_v1_small_dataset.npz"
        if reference_dataset_path.exists():
            reference_dataset = _load_dataset_npz(reference_dataset_path)
            reference_foreground_payloads, reference_anisotropy_payloads = _collect_pilot_metric_payloads(reference_dataset)
            reference_metrics = {
                "occupancy_expected_foreground_total": _metric_array(reference_foreground_payloads, "expected_foreground_total"),
                "foreground_budget_fraction": _metric_array(reference_foreground_payloads, "expected_foreground_fraction_of_gw_mean"),
                "background_budget_fraction": 1.0 - _metric_array(reference_foreground_payloads, "expected_foreground_fraction_of_gw_mean"),
                "expected_foreground_fourth_total": _metric_array(reference_foreground_payloads, "expected_foreground_fourth_total"),
                "expected_power_weighted_inverse_neff": _metric_array(reference_foreground_payloads, "expected_power_weighted_inverse_neff"),
                "expected_high_to_low_power_ratio": _metric_array(reference_foreground_payloads, "expected_high_to_low_power_ratio"),
                "anisotropy_contrast_weighted_mean": _metric_array(reference_anisotropy_payloads, "anisotropy_contrast_weighted_mean"),
            }
            pilot_metrics = {
                "occupancy_expected_foreground_total": occupancy_values,
                "foreground_budget_fraction": foreground_budget_values,
                "background_budget_fraction": background_budget_values,
                "expected_foreground_fourth_total": foreground_fourth_values,
                "expected_power_weighted_inverse_neff": inverse_neff_values,
                "expected_high_to_low_power_ratio": high_low_ratio_values,
                "anisotropy_contrast_weighted_mean": anisotropy_contrast_values,
            }
            drift_summary["reference_available"] = True
            for metric_name, pilot_values in pilot_metrics.items():
                metric_drift = _pilot_metric_drift_summary(pilot_values, reference_metrics[metric_name])
                drift_summary["metrics"][metric_name] = metric_drift
                if (
                    metric_drift["outside_reference_minmax_fraction"] > 0.9
                    and abs(metric_drift["median_shift_over_reference_std"]) > 10.0
                ):
                    drift_summary["alert_metrics"].append(metric_name)

    rejection_ratio = float(sampling_design.get("candidate_generation", {}).get("rejection_ratio", 0.0))
    sampling_rejection = {
        "passed": rejection_ratio <= 0.2,
        "n_anchor_samples": int(sampling_design.get("n_anchor_samples", 0)),
        "n_lhs_samples": int(sampling_design.get("n_lhs_samples", 0)),
        "candidate_attempts": int(sampling_design.get("candidate_generation", {}).get("candidate_attempts", 0)),
        "accepted_candidates_before_selection": int(
            sampling_design.get("candidate_generation", {}).get("accepted_candidates_before_selection", 0)
        ),
        "rejected_candidates": int(sampling_design.get("candidate_generation", {}).get("rejected_candidates", 0)),
        "rejection_ratio": rejection_ratio,
        "rejection_counts_by_rule": sampling_design.get("rejection_counts_by_rule", {}),
        "rejection_rules": sampling_design.get("rejection_rules", []),
    }

    audit_size = int(min(max(audit_sample_size, 1), n_samples))
    audit_rng = np.random.default_rng(expected_n_samples + 404)
    audit_indices = np.sort(audit_rng.choice(n_samples, size=audit_size, replace=False)) if n_samples else np.asarray([], dtype=int)
    audit_results: list[dict[str, Any]] = []
    for sample_index in audit_indices.tolist():
        audit_payload = _pilot_sample_physics_check(
            dataset,
            sample_index,
            foreground_payloads[sample_index],
            anisotropy_payloads[sample_index],
        )
        audit_results.append({"sample_id": sample_ids[sample_index], **audit_payload})
    audit_pass_count = sum(bool(item["passed"]) for item in audit_results)
    random_audit = {
        "passed": audit_pass_count == len(audit_results),
        "audit_sample_size": int(len(audit_results)),
        "audit_pass_count": int(audit_pass_count),
        "audit_pass_rate": float(audit_pass_count) / max(float(len(audit_results)), 1.0),
        "audit_sample_ids": [item["sample_id"] for item in audit_results],
        "sample_results": audit_results,
    }

    blocking_issues: list[str] = []
    if not runtime_check["passed"]:
        blocking_issues.append("Pilot did not run on the required WSL + healpy shared-sky route.")
    if not file_integrity["passed"]:
        blocking_issues.append("Pilot file integrity / completeness checks did not fully pass.")
    if not field_consistency["passed"]:
        blocking_issues.append("Pilot dataset fields or sample-aligned shapes are inconsistent.")
    if not sample_reliability["passed"]:
        blocking_issues.append("Pilot contains failed or bad samples, or did not reach the requested 256 samples.")
    if not parameter_coverage["passed"]:
        blocking_issues.append("Pilot sampled parameters left the frozen five-dimensional range.")
    if not sampling_rejection["passed"]:
        blocking_issues.append("Pilot rejection / resampling ratio is too high for a stable first-batch launch decision.")
    if not random_audit["passed"]:
        blocking_issues.append("Random-audit residual physics pass rate is below the pilot acceptance threshold.")
    if drift_summary["alert_metrics"]:
        blocking_issues.append(
            "Pilot shows catastrophic statistical drift relative to outputs/residual_v1_small_mbhshotfix_wsl on one or more tracked metrics."
        )

    overall_passed = not blocking_issues
    recommendation = {
        "action": "proceed_to_v1_batch_generation" if overall_passed else "block_v1_batch_generation",
        "justification": (
            "Pilot production and batch QC passed the required completeness, reliability, parameter-range, rejection-ratio, and random-audit residual physics checks."
            if overall_passed
            else "; ".join(blocking_issues)
        ),
    }

    summary = {
        "dataset_version": _PILOT_DATASET_VERSION,
        "output_directory": output_path,
        "dataset_path": dataset_path,
        "dataset_index_path": dataset_index_path,
        "run_environment_path": run_environment_path,
        "n_samples": n_samples,
        "expected_n_samples": expected_n_samples,
        "sample_ids": sample_ids,
        "sampling_design": sampling_design,
        "checks": {
            "runtime_healpy_route": runtime_check,
            "file_integrity": file_integrity,
            "field_consistency": field_consistency,
            "sample_reliability": sample_reliability,
            "parameter_coverage": parameter_coverage,
            "sampling_rejection": sampling_rejection,
            "random_audit_residual_physics": random_audit,
            "statistical_drift_vs_reference": drift_summary,
            "batch_metric_summary": {
                "occupancy_expected_foreground_total": _stat_summary(occupancy_values),
                "foreground_budget_fraction": _stat_summary(foreground_budget_values),
                "background_budget_fraction": _stat_summary(background_budget_values),
                "expected_foreground_fourth_total": _stat_summary(foreground_fourth_values),
                "expected_power_weighted_inverse_neff": _stat_summary(inverse_neff_values),
                "expected_high_to_low_power_ratio": _stat_summary(high_low_ratio_values),
                "anisotropy_contrast_weighted_mean": _stat_summary(anisotropy_contrast_values),
            },
        },
        "blocking_issues": blocking_issues,
        "overall_passed": overall_passed,
        "recommendation": recommendation,
        "caveats": [
            "Pilot 的两条硬拒绝规则为当前 residual v1 生产最小可行口径下的参数空间静态规则，不是新的物理模型成分。",
            "统计量漂移以 outputs/residual_v1_small_mbhshotfix_wsl 为参考，仅用于发现灾难性偏移；由于 pilot 覆盖的是冻结五维参数体积，漂移数字不应被解读为与 small 控制集同分布。",
            "随机抽审 residual physics pass rate 采用 validate_residual_v1_small_dataset 同类的 residual-level 量，但适配为 pilot 样本级 timing-fit/closure 与 split/anisotropy 诊断口径。",
        ],
    }
    summary_path = _write_json(output_path / "validation_summary.json", summary)

    report_lines = [
        "# residual v1 pilot batch QC",
        "",
        f"- dataset: `{dataset_path.as_posix()}`",
        f"- n_samples: {n_samples}",
        f"- expected_n_samples: {expected_n_samples}",
        f"- overall_passed: {overall_passed}",
        "",
        "## Runtime / HEALPix route",
        f"- python_executable: `{runtime['python_executable']}`",
        f"- healpy_imported: {runtime['healpy_imported']}",
        f"- healpy_version: {runtime['healpy_version']}",
        f"- wsl_detected: {runtime['wsl_detected']}",
        f"- sky_schemes: {', '.join(sample_sky_schemes)}",
        f"- background_pulsar_term_modes: {', '.join(sample_background_modes) if sample_background_modes else 'n/a'}",
        "",
        "## Production completeness / reliability",
        f"- file_integrity_passed: {file_integrity['passed']}",
        f"- field_consistency_passed: {field_consistency['passed']}",
        f"- failure_sample_rate: {sample_reliability['failure_sample_rate']:.6f}",
        f"- bad_sample_rate: {sample_reliability['bad_sample_rate']:.6f}",
        f"- run_output_size_bytes min/median/max: {file_integrity['run_output_min_size_bytes']}/{file_integrity['run_output_median_size_bytes']:.1f}/{file_integrity['run_output_max_size_bytes']}",
        "",
        "## Sampling design",
        f"- method: {sampling_design.get('sampling_method', 'n/a')}",
        f"- anchors: {sampling_rejection['n_anchor_samples']}",
        f"- lhs_samples: {sampling_rejection['n_lhs_samples']}",
        f"- candidate_attempts: {sampling_rejection['candidate_attempts']}",
        f"- rejected_candidates: {sampling_rejection['rejected_candidates']}",
        f"- rejection_ratio: {sampling_rejection['rejection_ratio']:.6f}",
        f"- rejection_counts_by_rule: {sampling_rejection['rejection_counts_by_rule']}",
        "",
        "## Parameter coverage",
    ]
    for name in _pilot_parameter_names():
        payload = parameter_coverage["parameters"][name]
        report_lines.append(
            f"- {name}: in_range={payload['in_range']}, min={payload['observed_min']:.6e}, max={payload['observed_max']:.6e}, unit_min={payload['observed_unit_min']:.3f}, unit_max={payload['observed_unit_max']:.3f}, occupied_bins_8={payload['occupied_bins_8']}, bin_counts_8={payload['bin_counts_8']}"
        )
    report_lines.extend(
        [
            "",
            "## Batch metric summary",
            f"- occupancy(expected_foreground_total) median={summary['checks']['batch_metric_summary']['occupancy_expected_foreground_total']['median']:.6e}, p05={summary['checks']['batch_metric_summary']['occupancy_expected_foreground_total']['p05']:.6e}, p95={summary['checks']['batch_metric_summary']['occupancy_expected_foreground_total']['p95']:.6e}",
            f"- foreground_budget_fraction median={summary['checks']['batch_metric_summary']['foreground_budget_fraction']['median']:.6e}, background_budget_fraction median={summary['checks']['batch_metric_summary']['background_budget_fraction']['median']:.6e}",
            f"- expected_foreground_fourth_total median={summary['checks']['batch_metric_summary']['expected_foreground_fourth_total']['median']:.6e}",
            f"- expected_power_weighted_inverse_neff median={summary['checks']['batch_metric_summary']['expected_power_weighted_inverse_neff']['median']:.6e}",
            f"- expected_high_to_low_power_ratio median={summary['checks']['batch_metric_summary']['expected_high_to_low_power_ratio']['median']:.6e}",
            f"- anisotropy_contrast_weighted_mean median={summary['checks']['batch_metric_summary']['anisotropy_contrast_weighted_mean']['median']:.6e}",
            "",
            "## Random audit residual physics",
            f"- audit_sample_size: {random_audit['audit_sample_size']}",
            f"- audit_pass_count: {random_audit['audit_pass_count']}",
            f"- audit_pass_rate: {random_audit['audit_pass_rate']:.6f}",
        ]
    )
    if drift_summary["reference_available"]:
        report_lines.extend(["", "## Statistical drift vs outputs/residual_v1_small_mbhshotfix_wsl"])
        for metric_name, payload in drift_summary["metrics"].items():
            report_lines.append(
                f"- {metric_name}: pilot_median={payload['pilot']['median']:.6e}, reference_median={payload['reference']['median']:.6e}, median_shift_over_reference_std={payload['median_shift_over_reference_std']:.4f}, outside_reference_minmax_fraction={payload['outside_reference_minmax_fraction']:.6f}"
            )
    report_lines.extend(
        [
            "",
            "## Recommendation",
            f"- action: {recommendation['action']}",
            f"- justification: {recommendation['justification']}",
            "",
            "## Caveats",
        ]
    )
    report_lines.extend(f"- {item}" for item in summary["caveats"])
    validation_report_path = output_path / "validation_report.md"
    validation_report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    summary["validation_summary_path"] = summary_path
    summary["validation_report_path"] = validation_report_path
    return summary



def _generate_residual_dataset(
    config_or_path: PrototypeConfig | str | Path,
    output_dir: str | Path,
    *,
    dataset_version: str,
    dataset_filename: str,
    sample_specs: list[ResidualSampleSpec],
    validate: bool,
    validate_fn: Callable[[str | Path], dict[str, Any]] | None,
    sample_metadata_by_id: dict[str, dict[str, Any]] | None = None,
    extra_index_payload: dict[str, Any] | None = None,
    persist_run_outputs: bool = True,
) -> dict[str, Any]:
    base_config = _as_config(config_or_path)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    if not sample_specs:
        raise ValueError("At least one ResidualSampleSpec is required to generate a dataset.")
    if not persist_run_outputs and validate:
        raise ValueError("validate=True requires persist_run_outputs=True because validation inspects per-sample run outputs.")

    runtime = _runtime_environment()
    runtime_path = _write_json(output_path / "run_environment.json", runtime)
    transient_run_dir: Path | None = None
    if not persist_run_outputs:
        transient_run_dir = Path(tempfile.mkdtemp(prefix="pta_residual_runs_"))

    sample_ids: list[str] = []
    sample_seeds: list[int] = []
    sample_notes: list[str] = []
    sample_sky_scheme: list[str] = []
    sample_background_pulsar_term_mode: list[str] = []
    sample_foreground_source_count: list[int] = []
    core_parameters: list[np.ndarray] = []
    config_snapshots: list[dict[str, Any]] = []
    sample_records: list[dict[str, Any]] = []
    schedule_samples: list[dict[str, np.ndarray]] = []
    pulsar_metadata_samples: list[dict[str, np.ndarray]] = []
    component_samples: dict[str, list[np.ndarray]] = {key: [] for key in _COMPONENT_PATHS}
    split_foreground_mean_map_samples: list[np.ndarray] = []
    split_foreground_total_samples: list[np.ndarray] = []
    split_foreground_power_total_samples: list[np.ndarray] = []
    split_foreground_fourth_total_samples: list[np.ndarray] = []
    split_background_total_samples: list[np.ndarray] = []
    split_background_power_total_samples: list[np.ndarray] = []
    background_cross_power_samples: list[np.ndarray] = []
    foreground_cross_power_samples: list[np.ndarray] = []
    anisotropy_contrast_per_frequency_samples: list[np.ndarray] = []

    pulsar_names: np.ndarray | None = None
    hd_template_matrix: np.ndarray | None = None
    pair_separation_deg: np.ndarray | None = None
    core_parameter_names = _string_array(_core_parameter_names())

    for config_index, spec in enumerate(sample_specs):
        sample_config = _build_sample_config(
            base_config,
            output_path,
            spec,
            run_output_dir=transient_run_dir,
        )
        result = run_pipeline(sample_config)

        schedule = _pack_schedule_payload(result["residual_backbone"]["observation_schedules"])
        pulsars = _pack_pulsar_payload(result["residual_backbone"]["pulsars"])
        current_pulsar_names = pulsars["pulsar_names"]
        current_hd_template = hellings_downs_matrix(np.asarray(pulsars["pulsar_direction_unit_vector"], dtype=float))
        current_pair_separation = np.asarray(result["pta_response"]["pair_separation_deg"], dtype=float)

        if pulsar_names is None:
            pulsar_names = current_pulsar_names
            hd_template_matrix = current_hd_template
            pair_separation_deg = current_pair_separation
        else:
            if not np.array_equal(current_pulsar_names, pulsar_names):
                raise ValueError("Residual dataset generation requires a consistent pulsar ordering across samples.")
            if not np.allclose(current_hd_template, hd_template_matrix):
                raise ValueError("Residual dataset generation requires a consistent HD template across samples.")
            if not np.allclose(current_pair_separation, pair_separation_deg):
                raise ValueError("Residual dataset generation requires a consistent pulsar pair-separation matrix.")

        for key, path in _COMPONENT_PATHS.items():
            payload = result[path[0]][path[1]][path[2]]
            component_samples[key].append(_pack_component_payload(payload, schedule["toa_nominal_counts"]))

        split_foreground_mean_map_samples.append(np.asarray(result["split"]["foreground_mean_map"], dtype=float))
        split_foreground_total_samples.append(np.asarray(result["split"]["foreground_total"], dtype=float))
        split_second_total_map = np.asarray(result["split"]["diagnostics"]["second_contribution_total_map"], dtype=float)
        split_fourth_total_map = np.asarray(result["split"]["diagnostics"]["fourth_contribution_total_map"], dtype=float)
        split_background_power_total = np.asarray(result["split"]["background_power_total"], dtype=float)
        split_background_fourth_map = np.asarray(result["split"]["background_fourth_moment_map"], dtype=float)
        split_foreground_power_total_samples.append(
            np.clip(np.sum(split_second_total_map, axis=1) - split_background_power_total, 0.0, None)
        )
        split_foreground_fourth_total_samples.append(
            np.clip(np.sum(split_fourth_total_map, axis=1) - np.sum(split_background_fourth_map, axis=1), 0.0, None)
        )
        split_background_total_samples.append(np.asarray(result["split"]["background_total"], dtype=float))
        split_background_power_total_samples.append(split_background_power_total)
        background_cross_power_samples.append(np.asarray(result["pta_response"]["background_cross_power"], dtype=float))
        foreground_cross_power_samples.append(np.asarray(result["pta_response"]["foreground_cross_power"], dtype=float))
        anisotropy_contrast_per_frequency_samples.append(
            np.asarray(result["pta_response"]["diagnostics"]["anisotropy"]["anisotropy_contrast_per_frequency"], dtype=float)
        )

        sample_ids.append(spec.sample_id)
        sample_seeds.append(sample_config.seed)
        sample_notes.append(spec.note)
        sample_sky_scheme.append(str(result["metadata"]["sky_scheme"]))
        sample_background_pulsar_term_mode.append(
            str(result["gw_residuals"]["diagnostics"]["background_sampler"].get("pulsar_term_realization_mode", ""))
        )
        sample_foreground_source_count.append(int(result["metadata"]["n_foreground_sources"]))
        core_parameters.append(_core_parameter_vector(sample_config))
        config_snapshots.append(result["config_snapshot"])
        schedule_samples.append(schedule)
        pulsar_metadata_samples.append(pulsars)
        sample_record = {
            "sample_id": spec.sample_id,
            "seed": sample_config.seed,
            "note": spec.note,
            "core_parameters": {
                name: value for name, value in zip(_core_parameter_names(), _core_parameter_vector(sample_config).tolist())
            },
            "sky_scheme": result["metadata"]["sky_scheme"],
            "background_pulsar_term_mode": sample_background_pulsar_term_mode[-1],
            "n_foreground_sources": int(result["metadata"]["n_foreground_sources"]),
            "run_output_json": result["output_path"] if persist_run_outputs else "",
            "run_output_persisted": bool(persist_run_outputs),
            "config_snapshot_index": config_index,
        }
        if sample_metadata_by_id is not None and spec.sample_id in sample_metadata_by_id:
            sample_record.update(sample_metadata_by_id[spec.sample_id])
        sample_records.append(sample_record)
        if not persist_run_outputs:
            run_output_path = Path(str(result["output_path"]))
            if run_output_path.exists():
                run_output_path.unlink()

    if pulsar_names is None or hd_template_matrix is None or pair_separation_deg is None:
        raise ValueError("Residual dataset generation produced no samples.")

    max_toas = max(int(sample["toa_nominal_counts"].max()) for sample in schedule_samples)

    dataset_arrays: dict[str, np.ndarray] = {
        "sample_ids": _string_array(sample_ids),
        "sample_seeds": np.asarray(sample_seeds, dtype=int),
        "sample_notes": _string_array(sample_notes),
        "sample_sky_scheme": _string_array(sample_sky_scheme),
        "sample_background_pulsar_term_mode": _string_array(sample_background_pulsar_term_mode),
        "sample_foreground_source_count": np.asarray(sample_foreground_source_count, dtype=int),
        "core_parameter_names": core_parameter_names,
        "core_parameters": np.stack(core_parameters, axis=0),
        "pulsar_names": pulsar_names.astype(pulsar_names.dtype, copy=True),
        "pulsar_index": np.stack([sample["pulsar_index"] for sample in pulsar_metadata_samples], axis=0),
        "pulsar_lon_deg": np.stack([sample["pulsar_lon_deg"] for sample in pulsar_metadata_samples], axis=0),
        "pulsar_lat_deg": np.stack([sample["pulsar_lat_deg"] for sample in pulsar_metadata_samples], axis=0),
        "pulsar_direction_unit_vector": np.stack(
            [sample["pulsar_direction_unit_vector"] for sample in pulsar_metadata_samples],
            axis=0,
        ),
        "pulsar_distance_kpc": np.stack([sample["pulsar_distance_kpc"] for sample in pulsar_metadata_samples], axis=0),
        "pulsar_distance_seconds": np.stack(
            [sample["pulsar_distance_seconds"] for sample in pulsar_metadata_samples],
            axis=0,
        ),
        "toa_counts": np.stack([sample["toa_counts"] for sample in schedule_samples], axis=0),
        "toa_nominal_counts": np.stack([sample["toa_nominal_counts"] for sample in schedule_samples], axis=0),
        "toa_mjd": np.stack([_pad_matrix(sample["toa_mjd"], max_toas, pad_value=np.nan) for sample in schedule_samples], axis=0),
        "toa_seconds": np.stack(
            [_pad_matrix(sample["toa_seconds"], max_toas, pad_value=np.nan) for sample in schedule_samples],
            axis=0,
        ),
        "observing_frequency_mhz": np.stack(
            [_pad_matrix(sample["observing_frequency_mhz"], max_toas, pad_value=np.nan) for sample in schedule_samples],
            axis=0,
        ),
        "toa_valid_mask": np.stack([_pad_mask(sample["toa_valid_mask"], max_toas) for sample in schedule_samples], axis=0),
        "mean_cadence_days": np.stack([sample["mean_cadence_days"] for sample in schedule_samples], axis=0),
        "target_mean_cadence_days": np.stack([sample["target_mean_cadence_days"] for sample in schedule_samples], axis=0),
        "span_days": np.stack([sample["span_days"] for sample in schedule_samples], axis=0),
        "min_observations": np.stack([sample["min_observations"] for sample in schedule_samples], axis=0),
        "hd_template_matrix": np.asarray(hd_template_matrix, dtype=float),
        "pair_separation_deg": np.asarray(pair_separation_deg, dtype=float),
        "split_foreground_mean_map": np.stack(split_foreground_mean_map_samples, axis=0),
        "split_foreground_total": np.stack(split_foreground_total_samples, axis=0),
        "split_foreground_power_total": np.stack(split_foreground_power_total_samples, axis=0),
        "split_foreground_fourth_total": np.stack(split_foreground_fourth_total_samples, axis=0),
        "split_background_total": np.stack(split_background_total_samples, axis=0),
        "split_background_power_total": np.stack(split_background_power_total_samples, axis=0),
        "background_cross_power": np.stack(background_cross_power_samples, axis=0),
        "foreground_cross_power": np.stack(foreground_cross_power_samples, axis=0),
        "anisotropy_contrast_per_frequency": np.stack(anisotropy_contrast_per_frequency_samples, axis=0),
        "runtime_python_executable": _string_array([str(runtime["python_executable"])]),
        "runtime_python_version": _string_array([str(runtime["python_version"])]),
        "runtime_platform": _string_array([str(runtime["platform"])]),
        "runtime_system": _string_array([str(runtime["system"])]),
        "runtime_release": _string_array([str(runtime["release"])]),
        "runtime_cwd": _string_array([str(runtime["cwd"])]),
        "runtime_wsl_detected": np.asarray([bool(runtime["wsl_detected"])]),
        "runtime_healpy_imported": np.asarray([bool(runtime["healpy_imported"])]),
        "runtime_healpy_version": _string_array(["" if runtime["healpy_version"] is None else str(runtime["healpy_version"])]),
        "runtime_healpy_import_error": _string_array(
            ["" if runtime["healpy_import_error"] is None else str(runtime["healpy_import_error"])]
        ),
    }

    for key, samples in component_samples.items():
        dataset_arrays[key] = np.stack([_pad_matrix(sample, max_toas, pad_value=0.0) for sample in samples], axis=0)

    dataset_path = output_path / dataset_filename
    np.savez_compressed(dataset_path, **dataset_arrays)

    config_snapshot_path = _write_json(output_path / "config_snapshots.json", config_snapshots)
    index_payload = {
        "dataset_version": dataset_version,
        "dataset_path": dataset_path,
        "run_environment_path": runtime_path,
        "n_samples": len(sample_records),
        "sample_records": sample_records,
        "config_snapshot_path": config_snapshot_path,
        "persist_run_outputs": bool(persist_run_outputs),
    }
    if extra_index_payload is not None:
        index_payload.update(extra_index_payload)
    index_path = _write_json(output_path / "dataset_index.json", index_payload)

    validation_summary_path: Path | None = None
    validation_report_path: Path | None = None
    if validate and validate_fn is not None:
        validation = validate_fn(output_path)
        validation_summary_path = validation["validation_summary_path"]
        validation_report_path = validation["validation_report_path"]

    if transient_run_dir is not None:
        shutil.rmtree(transient_run_dir, ignore_errors=True)

    return {
        "dataset_path": dataset_path,
        "dataset_index_path": index_path,
        "config_snapshots_path": config_snapshot_path,
        "run_environment_path": runtime_path,
        "validation_summary_path": validation_summary_path,
        "validation_report_path": validation_report_path,
        "n_samples": len(sample_records),
        "sample_ids": sample_ids,
    }



def generate_residual_v1_small_dataset(
    config_or_path: PrototypeConfig | str | Path,
    output_dir: str | Path = "outputs/residual_v1_small",
    sample_specs: list[ResidualSampleSpec] | None = None,
    *,
    validate: bool = True,
    persist_run_outputs: bool = True,
) -> dict[str, Any]:
    base_config = _as_config(config_or_path)
    specs = sample_specs or default_residual_v1_small_sample_specs(base_config.seed)
    return _generate_residual_dataset(
        config_or_path,
        output_dir,
        dataset_version="residual_v1_small",
        dataset_filename="residual_v1_small_dataset.npz",
        sample_specs=specs,
        validate=validate,
        validate_fn=validate_residual_v1_small_dataset,
        persist_run_outputs=persist_run_outputs,
    )



def generate_residual_v1_pilot_dataset(
    config_or_path: PrototypeConfig | str | Path,
    output_dir: str | Path = "outputs/residual_v1_pilot",
    *,
    n_samples: int = _PILOT_DEFAULT_SAMPLE_COUNT,
    validate: bool = True,
    persist_run_outputs: bool = True,
) -> dict[str, Any]:
    base_config = _as_config(config_or_path)
    sample_specs, sampling_design, sample_metadata_by_id = _build_residual_v1_pilot_sample_specs(
        base_config,
        n_samples=n_samples,
    )
    return _generate_residual_dataset(
        base_config,
        output_dir,
        dataset_version=_PILOT_DATASET_VERSION,
        dataset_filename=_PILOT_DATASET_FILENAME,
        sample_specs=sample_specs,
        validate=validate,
        validate_fn=validate_residual_v1_pilot_dataset,
        sample_metadata_by_id=sample_metadata_by_id,
        extra_index_payload={"sampling_design": sampling_design},
        persist_run_outputs=persist_run_outputs,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate and validate residual-v1 datasets.")
    parser.add_argument("--config", default="configs/prototype.yaml", help="Path to the base YAML config.")
    parser.add_argument(
        "--output",
        default="outputs/residual_v1_small",
        help="Output directory for residual dataset artifacts.",
    )
    parser.add_argument(
        "--pilot",
        action="store_true",
        help="Generate / validate the residual_v1_pilot batch instead of the residual_v1_small control set.",
    )
    parser.add_argument(
        "--pilot-samples",
        type=int,
        default=_PILOT_DEFAULT_SAMPLE_COUNT,
        help="Requested sample count for residual_v1_pilot generation.",
    )
    parser.add_argument(
        "--limit-samples",
        type=int,
        default=None,
        help="Optionally truncate the default sample list for smoke tests, or override the pilot sample count when --pilot is set.",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Skip generation and re-run validation for an existing residual dataset in the output directory.",
    )
    parser.add_argument(
        "--skip-validation",
        action="store_true",
        help="Generate the dataset artifacts without running the full residual validation suite.",
    )
    args = parser.parse_args(argv)

    output_dir = args.output
    if args.pilot and output_dir == "outputs/residual_v1_small":
        output_dir = "outputs/residual_v1_pilot"

    if args.validate_only:
        validation = (
            validate_residual_v1_pilot_dataset(output_dir)
            if args.pilot
            else validate_residual_v1_small_dataset(output_dir)
        )
        print(validation["validation_summary_path"])
        return 0

    if args.pilot:
        pilot_samples = args.limit_samples if args.limit_samples is not None else args.pilot_samples
        result = generate_residual_v1_pilot_dataset(
            args.config,
            output_dir,
            n_samples=pilot_samples,
            validate=not args.skip_validation,
        )
    else:
        specs: list[ResidualSampleSpec] | None = None
        if args.limit_samples is not None:
            base_config = _as_config(args.config)
            specs = default_residual_v1_small_sample_specs(base_config.seed)[: args.limit_samples]
        result = generate_residual_v1_small_dataset(
            args.config,
            output_dir,
            sample_specs=specs,
            validate=not args.skip_validation,
        )
    print(result["dataset_path"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
