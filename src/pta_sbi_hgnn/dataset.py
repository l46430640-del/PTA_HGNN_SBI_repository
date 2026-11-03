from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field, replace
import json
from pathlib import Path
from typing import Any

import numpy as np

from .config import PrototypeConfig, load_config
from .grid import unit_vector_from_lonlat
from .pipeline import run_pipeline
from .pta_response import hellings_downs_matrix


@dataclass(frozen=True)
class SampleSpec:
    sample_id: str
    seed: int
    population_overrides: dict[str, float] = field(default_factory=dict)
    lss_overrides: dict[str, float] = field(default_factory=dict)
    background_overrides: dict[str, float] = field(default_factory=dict)
    note: str = ""


def _as_config(config_or_path: PrototypeConfig | str | Path) -> PrototypeConfig:
    if isinstance(config_or_path, PrototypeConfig):
        return config_or_path
    return load_config(config_or_path)


def default_hgnn_v1_sample_specs(base_seed: int = 12345) -> list[SampleSpec]:
    comparison_seed = base_seed + 100
    return [
        SampleSpec(sample_id="baseline_seed0", seed=base_seed, note="Default baseline sample."),
        SampleSpec(sample_id="baseline_seed1", seed=base_seed + 1, note="Baseline repeat with shifted random seed."),
        SampleSpec(sample_id="baseline_seed2", seed=base_seed + 2, note="Baseline repeat with shifted random seed."),
        SampleSpec(
            sample_id="beta_low",
            seed=comparison_seed,
            population_overrides={"beta": 1.5},
            note="Lower residence-time index control.",
        ),
        SampleSpec(
            sample_id="beta_high",
            seed=comparison_seed,
            population_overrides={"beta": 2.9},
            note="Higher residence-time index control.",
        ),
        SampleSpec(
            sample_id="gamma_low",
            seed=comparison_seed,
            population_overrides={"gamma": 0.3},
            note="Weaker low-redshift merger-rate suppression.",
        ),
        SampleSpec(
            sample_id="gamma_high",
            seed=comparison_seed,
            population_overrides={"gamma": 1.7},
            note="Stronger low-redshift merger-rate suppression.",
        ),
        SampleSpec(
            sample_id="mbh_low",
            seed=comparison_seed,
            population_overrides={"M_BH_max": 5.0e9},
            note="Lower SMBHB mass cutoff.",
        ),
        SampleSpec(
            sample_id="mbh_high",
            seed=comparison_seed,
            population_overrides={"M_BH_max": 2.0e10},
            note="Higher SMBHB mass cutoff.",
        ),
        SampleSpec(
            sample_id="bbh_low",
            seed=comparison_seed,
            population_overrides={"b_BH": 0.4},
            note="Weaker LSS clustering bias.",
        ),
        SampleSpec(
            sample_id="bbh_high",
            seed=comparison_seed,
            population_overrides={"b_BH": 2.0},
            note="Stronger LSS clustering bias.",
        ),
        SampleSpec(
            sample_id="hd_reference",
            seed=comparison_seed,
            population_overrides={"b_BH": 0.0},
            lss_overrides={"amplitude": 0.0},
            background_overrides={"gaussian_fraction": 0.0},
            note="Near-isotropic Earth-term-only control for Hellings-Downs comparison.",
        ),
    ]


def _serialize(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, list):
        return [_serialize(item) for item in value]
    if isinstance(value, tuple):
        return [_serialize(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _serialize(item) for key, item in value.items()}
    return value


def _write_json(path: Path, payload: dict[str, Any] | list[Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(_serialize(payload), handle, indent=2, ensure_ascii=False)
    return path


def _string_array(values: list[str]) -> np.ndarray:
    if not values:
        return np.asarray([], dtype="<U1")
    width = max(len(value) for value in values)
    return np.asarray(values, dtype=f"<U{max(width, 1)}")


def _edge_index(n_nodes: int) -> np.ndarray:
    return np.asarray([(i, j) for i in range(n_nodes) for j in range(i + 1, n_nodes)], dtype=int)


def _pair_view(matrix: np.ndarray, edge_index: np.ndarray) -> np.ndarray:
    return matrix[..., edge_index[:, 0], edge_index[:, 1]]


def _build_node_features(config: PrototypeConfig) -> tuple[list[str], np.ndarray, np.ndarray]:
    names = [pulsar.name for pulsar in config.pulsars]
    lon_deg = np.array([pulsar.lon_deg for pulsar in config.pulsars], dtype=float)
    lat_deg = np.array([pulsar.lat_deg for pulsar in config.pulsars], dtype=float)
    directions = unit_vector_from_lonlat(lon_deg, lat_deg)
    node_features = np.column_stack([directions, lon_deg, lat_deg])
    return names, directions, node_features


def _core_parameter_names() -> list[str]:
    return ["phi_star", "epsilon0", "M_BH_max", "beta", "gamma", "b_BH"]


def _core_parameter_vector(config: PrototypeConfig) -> np.ndarray:
    return np.asarray(
        [
            config.population.phi_star,
            config.population.epsilon0,
            config.population.M_BH_max,
            config.population.beta,
            config.population.gamma,
            config.population.b_BH,
        ],
        dtype=float,
    )


def _build_sample_config(base_config: PrototypeConfig, output_dir: Path, spec: SampleSpec) -> PrototypeConfig:
    population = replace(base_config.population, **spec.population_overrides)
    lss = replace(base_config.lss, **spec.lss_overrides)
    background = replace(base_config.background, **spec.background_overrides)
    output = replace(base_config.output, directory=str(output_dir / "runs"), filename=f"{spec.sample_id}.json")
    return replace(
        base_config,
        seed=spec.seed,
        population=population,
        lss=lss,
        background=background,
        output=output,
    )


def _offdiag_mask(n_pulsars: int) -> np.ndarray:
    return ~np.eye(n_pulsars, dtype=bool)



def _safe_correlation(x: np.ndarray, y: np.ndarray) -> float:
    x_std = float(np.std(x))
    y_std = float(np.std(y))
    if x.size < 2 or x_std <= 1.0e-30 or y_std <= 1.0e-30:
        return 1.0
    return float(np.corrcoef(x, y)[0, 1])



def _fit_hd_metrics(cross_power: np.ndarray, hd_matrix: np.ndarray) -> dict[str, np.ndarray]:
    mask = _offdiag_mask(hd_matrix.shape[0])
    amplitudes: list[float] = []
    correlations: list[float] = []
    residuals: list[float] = []
    for freq_index in range(cross_power.shape[0]):
        measured = cross_power[freq_index]
        numerator = float(np.sum(measured[mask] * hd_matrix[mask]))
        denominator = float(np.sum(hd_matrix[mask] ** 2))
        amplitude = numerator / max(denominator, 1.0e-30)
        model = amplitude * hd_matrix
        residual = measured - model
        correlation = _safe_correlation(measured[mask], model[mask])
        residual_fraction = float(
            np.sqrt(np.mean(residual[mask] ** 2))
            / max(np.sqrt(np.mean(model[mask] ** 2)), 1.0e-30)
        )
        amplitudes.append(amplitude)
        correlations.append(correlation)
        residuals.append(residual_fraction)
    return {
        "fitted_amplitude_per_frequency": np.asarray(amplitudes, dtype=float),
        "offdiag_correlation_per_frequency": np.asarray(correlations, dtype=float),
        "offdiag_rms_fractional_residual_per_frequency": np.asarray(residuals, dtype=float),
    }

def _mean_offdiag_rms(cross_power: np.ndarray) -> float:
    mask = _offdiag_mask(cross_power.shape[-1])
    values = np.sqrt(np.mean(np.square(cross_power[:, mask]), axis=1))
    return float(np.mean(values))


def _high_to_low_offdiag_ratio(cross_power: np.ndarray) -> float:
    mask = _offdiag_mask(cross_power.shape[-1])
    low = float(np.sqrt(np.mean(np.square(cross_power[0, mask]))))
    high = float(np.sqrt(np.mean(np.square(cross_power[-1, mask]))))
    return high / max(low, 1.0e-30)


def _map_contrast(map_values: np.ndarray) -> float:
    mean_value = float(np.mean(map_values))
    if mean_value <= 1.0e-30:
        return 0.0
    return float(np.std(map_values) / mean_value)



def _sample_metric_summary(dataset: dict[str, np.ndarray], sample_index: int) -> dict[str, float]:
    foreground_map = dataset["foreground_mean_map"][sample_index]
    foreground_map_contrast = float(np.mean([_map_contrast(freq_map) for freq_map in foreground_map]))
    return {
        "mean_offdiag_rms_total_cross_power": _mean_offdiag_rms(dataset["total_cross_power"][sample_index]),
        "high_to_low_offdiag_rms_ratio": _high_to_low_offdiag_ratio(dataset["total_cross_power"][sample_index]),
        "mean_foreground_fraction": float(np.mean(dataset["split_foreground_fraction"][sample_index])),
        "mean_background_neff": float(np.mean(dataset["split_effective_source_count_background"][sample_index])),
        "mean_anisotropy_contrast": float(np.mean(dataset["anisotropy_contrast_per_frequency"][sample_index])),
        "mean_foreground_map_contrast": foreground_map_contrast,
        "mean_split_dominant_fraction": float(np.mean(dataset["split_dominant_fraction"][sample_index])),
    }


def _sample_index_map(sample_ids: np.ndarray) -> dict[str, int]:
    return {str(sample_id): index for index, sample_id in enumerate(sample_ids.tolist())}


def _load_dataset_npz(dataset_path: Path) -> dict[str, np.ndarray]:
    with np.load(dataset_path, allow_pickle=False) as handle:
        return {key: handle[key] for key in handle.files}


def validate_hgnn_v1_dataset(output_dir: str | Path) -> dict[str, Any]:
    output_path = Path(output_dir)
    dataset_path = output_path / "hgnn_v1_dataset.npz"
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {dataset_path}")

    dataset = _load_dataset_npz(dataset_path)
    sample_ids = dataset["sample_ids"]
    index_map = _sample_index_map(sample_ids)

    symmetry_residual = dataset["total_cross_power"] - np.swapaxes(dataset["total_cross_power"], -1, -2)
    max_abs_asymmetry = float(np.max(np.abs(symmetry_residual)))
    symmetry_passed = max_abs_asymmetry <= 1.0e-12

    component_residual = dataset["total_cross_power"] - (
        dataset["background_cross_power"] + dataset["foreground_cross_power"]
    )
    max_abs_component_residual = float(np.max(np.abs(component_residual)))
    component_scale = float(np.max(np.abs(dataset["total_cross_power"])))
    component_tolerance = max(1.0e-18, 1.0e-10 * component_scale)
    component_passed = max_abs_component_residual <= component_tolerance

    hd_reference_index = index_map.get("hd_reference")
    if hd_reference_index is None:
        hd_check = {
            "passed": False,
            "reason": "Required sample 'hd_reference' is missing.",
        }
    else:
        hd_metrics = _fit_hd_metrics(dataset["total_cross_power"][hd_reference_index], dataset["hd_template_matrix"])
        mean_corr = float(np.mean(hd_metrics["offdiag_correlation_per_frequency"]))
        max_residual = float(np.max(hd_metrics["offdiag_rms_fractional_residual_per_frequency"]))
        hd_passed = max_residual <= 5.0e-2
        hd_check = {
            "passed": hd_passed,
            "sample_id": "hd_reference",
            "mean_offdiag_correlation": mean_corr,
            "max_offdiag_rms_fractional_residual": max_residual,
            "fitted_amplitude_per_frequency": hd_metrics["fitted_amplitude_per_frequency"],
            "offdiag_correlation_per_frequency": hd_metrics["offdiag_correlation_per_frequency"],
            "offdiag_rms_fractional_residual_per_frequency": hd_metrics[
                "offdiag_rms_fractional_residual_per_frequency"
            ],
            "note": "v1 仅做 Earth-term-only、noiseless 条件下的定性 HD 一致性检查。",
        }

    def _pairwise_check(sample_low: str, sample_high: str, metric_key: str, expectation: str) -> dict[str, Any]:
        low_index = index_map.get(sample_low)
        high_index = index_map.get(sample_high)
        if low_index is None or high_index is None:
            return {
                "passed": False,
                "reason": f"Required samples '{sample_low}' and/or '{sample_high}' are missing.",
            }
        low_metrics = _sample_metric_summary(dataset, low_index)
        high_metrics = _sample_metric_summary(dataset, high_index)
        low_value = low_metrics[metric_key]
        high_value = high_metrics[metric_key]
        if expectation == "decrease":
            passed = low_value > high_value
        elif expectation == "increase":
            passed = high_value > low_value
        else:
            raise ValueError(f"Unknown expectation: {expectation}")
        return {
            "passed": passed,
            "metric": metric_key,
            "low_sample_id": sample_low,
            "high_sample_id": sample_high,
            "low_value": low_value,
            "high_value": high_value,
        }

    parameter_sensitivity = {
        "beta": {
            **_pairwise_check("beta_low", "beta_high", "high_to_low_offdiag_rms_ratio", "decrease"),
            "expected_behavior": "beta 增大时高频相对功率应被压低，因此高频/低频交叉功率 RMS 比值应下降。",
        },
        "gamma": {
            **_pairwise_check("gamma_low", "gamma_high", "mean_offdiag_rms_total_cross_power", "decrease"),
            "expected_behavior": "gamma 增大时高红移并合率更受抑制，总体交叉功率水平应下降。",
        },
        "M_BH_max": {
            **_pairwise_check("mbh_low", "mbh_high", "mean_offdiag_rms_total_cross_power", "increase"),
            "expected_behavior": "M_BH,max 增大应增强大质量尾部与强源贡献，因此总交叉功率 RMS 应上升。",
        },
        "b_BH": {
            **_pairwise_check("bbh_low", "bbh_high", "mean_foreground_map_contrast", "increase"),
            "expected_behavior": "b_BH 增大应增强 LSS 调制，因此前景天图对比度应上升。",
        },
    }

    baseline_index = index_map.get("baseline_seed0")
    if baseline_index is None:
        split_check = {
            "passed": False,
            "reason": "Required sample 'baseline_seed0' is missing.",
        }
    else:
        foreground_fraction = dataset["split_foreground_fraction"][baseline_index]
        dominant_fraction = dataset["split_dominant_fraction"][baseline_index]
        neff_background = dataset["split_effective_source_count_background"][baseline_index]
        low_foreground = float(np.mean(foreground_fraction[0]))
        high_foreground = float(np.mean(foreground_fraction[-1]))
        low_dominant = float(np.mean(dominant_fraction[0]))
        high_dominant = float(np.mean(dominant_fraction[-1]))
        low_neff = float(np.mean(neff_background[0]))
        high_neff = float(np.mean(neff_background[-1]))
        foreground_non_decreasing = high_foreground >= low_foreground - max(1.0e-6, 1.0e-2 * abs(low_foreground))
        split_passed = foreground_non_decreasing and high_neff < low_neff and high_dominant >= low_dominant
        split_check = {
            "passed": split_passed,
            "sample_id": "baseline_seed0",
            "mean_foreground_fraction_low_frequency": low_foreground,
            "mean_foreground_fraction_high_frequency": high_foreground,
            "mean_dominant_fraction_low_frequency": low_dominant,
            "mean_dominant_fraction_high_frequency": high_dominant,
            "mean_background_neff_low_frequency": low_neff,
            "mean_background_neff_high_frequency": high_neff,
            "expected_behavior": "高频端前景占比不下降，且背景有效源数更少、主导度更强。",
            "note": "若前景占比已接近饱和，则允许高低频前景占比近似持平。",
        }

    checks = {
        "cross_power_symmetry": {
            "passed": symmetry_passed,
            "max_abs_asymmetry": max_abs_asymmetry,
        },
        "component_balance": {
            "passed": component_passed,
            "max_abs_residual": max_abs_component_residual,
            "tolerance": component_tolerance,
        },
        "hellings_downs_reference": hd_check,
        "parameter_sensitivity": parameter_sensitivity,
        "split_frequency_trend": split_check,
    }

    overall_passed = bool(
        checks["cross_power_symmetry"]["passed"]
        and checks["component_balance"]["passed"]
        and checks["hellings_downs_reference"]["passed"]
        and all(item.get("passed", False) for item in checks["parameter_sensitivity"].values())
        and checks["split_frequency_trend"]["passed"]
    )

    summary = {
        "output_directory": output_path,
        "dataset_path": dataset_path,
        "dataset_index_path": output_path / "dataset_index.json",
        "n_samples": int(dataset["core_parameters"].shape[0]),
        "sample_ids": sample_ids.tolist(),
        "checks": checks,
        "overall_passed": overall_passed,
        "caveats": [
            "HGNN ideal training data v1 仅覆盖 Earth-term-only、noiseless、cross-power-based 模拟。",
            "HD 检验与参数敏感性检验均为 v1 级别的定性/半定量验证，不应外推为真实 PTA 观测充分替代。",
            "当前数据保留 simulator-latent-accessible 监督字段，可用于理想监督或辅助损失设计。",
        ],
    }

    summary_path = _write_json(output_path / "validation_summary.json", summary)
    report_lines = [
        "# HGNN ideal training data v1 validation",
        "",
        f"- dataset: `{dataset_path.as_posix()}`",
        f"- samples: {int(dataset['core_parameters'].shape[0])}",
        f"- overall_passed: {overall_passed}",
        "",
        "## Checks",
        f"- cross-power symmetry: passed={symmetry_passed}, max_abs_asymmetry={max_abs_asymmetry:.6e}",
        (
            "- component balance: passed="
            f"{component_passed}, max_abs_residual={max_abs_component_residual:.6e}, tolerance={component_tolerance:.6e}"
        ),
    ]
    if "sample_id" in hd_check:
        report_lines.extend(
            [
                (
                    "- HD reference: passed="
                    f"{hd_check['passed']}, sample={hd_check['sample_id']}, "
                    f"mean_corr={hd_check['mean_offdiag_correlation']:.4f}, "
                    f"max_rms_residual={hd_check['max_offdiag_rms_fractional_residual']:.4f}"
                )
            ]
        )
    else:
        report_lines.append(f"- HD reference: passed=False, reason={hd_check['reason']}")
    for key, item in parameter_sensitivity.items():
        if item.get("passed") is not None and "low_value" in item and "high_value" in item:
            report_lines.append(
                f"- {key}: passed={item['passed']}, low={item['low_value']:.6e}, high={item['high_value']:.6e}"
            )
        else:
            report_lines.append(f"- {key}: passed=False, reason={item['reason']}")
    if "sample_id" in split_check:
        report_lines.append(
            (
                "- split trend: passed="
                f"{split_check['passed']}, fg_low={split_check['mean_foreground_fraction_low_frequency']:.6e}, "
                f"fg_high={split_check['mean_foreground_fraction_high_frequency']:.6e}, "
                f"dom_low={split_check['mean_dominant_fraction_low_frequency']:.6e}, "
                f"dom_high={split_check['mean_dominant_fraction_high_frequency']:.6e}, "
                f"neff_low={split_check['mean_background_neff_low_frequency']:.6e}, "
                f"neff_high={split_check['mean_background_neff_high_frequency']:.6e}"
            )
        )
    else:
        report_lines.append(f"- split trend: passed=False, reason={split_check['reason']}")
    report_lines.extend(["", "## Caveats", ""] + [f"- {item}" for item in summary["caveats"]])
    validation_report_path = output_path / "validation_report.md"
    validation_report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    summary["validation_summary_path"] = summary_path
    summary["validation_report_path"] = validation_report_path
    return summary


def generate_hgnn_v1_dataset(
    config_or_path: PrototypeConfig | str | Path,
    output_dir: str | Path = "outputs/hgnn_v1",
    sample_specs: list[SampleSpec] | None = None,
) -> dict[str, Any]:
    base_config = _as_config(config_or_path)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    specs = sample_specs or default_hgnn_v1_sample_specs(base_config.seed)
    if not specs:
        raise ValueError("At least one SampleSpec is required to generate a dataset.")

    pulsar_names, node_directions, node_features = _build_node_features(base_config)
    hd_template_matrix = hellings_downs_matrix(node_directions)
    edge_index = _edge_index(len(pulsar_names))
    pair_separation_deg = np.degrees(
        np.arccos(np.clip(node_directions @ node_directions.T, -1.0, 1.0))
    )
    edge_separation_deg = _pair_view(pair_separation_deg, edge_index)
    edge_hd_template = _pair_view(hd_template_matrix, edge_index)

    sample_ids: list[str] = []
    sample_seeds: list[int] = []
    sample_notes: list[str] = []
    core_parameters: list[np.ndarray] = []
    total_cross_power: list[np.ndarray] = []
    background_cross_power: list[np.ndarray] = []
    foreground_cross_power: list[np.ndarray] = []
    total_auto_power: list[np.ndarray] = []
    background_auto_power: list[np.ndarray] = []
    foreground_auto_power: list[np.ndarray] = []
    background_mean_map: list[np.ndarray] = []
    foreground_mean_map: list[np.ndarray] = []
    split_effective_source_count_total: list[np.ndarray] = []
    split_effective_source_count_background: list[np.ndarray] = []
    split_dominant_fraction: list[np.ndarray] = []
    split_foreground_fraction: list[np.ndarray] = []
    lss_delta_shells: list[np.ndarray] = []
    lss_total_delta: list[np.ndarray] = []
    anisotropy_contrast_per_frequency: list[np.ndarray] = []
    hd_best_fit_amplitude_per_frequency: list[np.ndarray] = []
    cross_power_residual_to_hd_per_frequency: list[np.ndarray] = []
    total_cross_power_pairs: list[np.ndarray] = []
    background_cross_power_pairs: list[np.ndarray] = []
    foreground_cross_power_pairs: list[np.ndarray] = []
    config_snapshots: list[dict[str, Any]] = []
    sample_records: list[dict[str, Any]] = []
    reference_shape: tuple[int, ...] | None = None
    reference_frequency_grid: np.ndarray | None = None

    for config_index, spec in enumerate(specs):
        sample_config = _build_sample_config(base_config, output_path, spec)
        result = run_pipeline(sample_config)
        frequencies_hz = np.asarray(result["grids"]["frequencies_hz"], dtype=float)
        sample_total_cross = np.asarray(result["pta_response"]["total_cross_power"], dtype=float)
        sample_background_cross = np.asarray(result["pta_response"]["background_cross_power"], dtype=float)
        sample_foreground_cross = np.asarray(result["pta_response"]["foreground_cross_power"], dtype=float)

        if reference_shape is None:
            reference_shape = sample_total_cross.shape
            reference_frequency_grid = frequencies_hz
        else:
            if sample_total_cross.shape != reference_shape:
                raise ValueError(
                    f"Inconsistent cross-power shape for sample '{spec.sample_id}': {sample_total_cross.shape} != {reference_shape}"
                )
            if reference_frequency_grid is None or not np.allclose(frequencies_hz, reference_frequency_grid):
                raise ValueError(f"Inconsistent frequency grid for sample '{spec.sample_id}'.")

        sample_ids.append(spec.sample_id)
        sample_seeds.append(sample_config.seed)
        sample_notes.append(spec.note)
        core_parameters.append(_core_parameter_vector(sample_config))
        total_cross_power.append(sample_total_cross)
        background_cross_power.append(sample_background_cross)
        foreground_cross_power.append(sample_foreground_cross)
        total_auto_power.append(np.asarray(result["pta_response"]["total"], dtype=float))
        background_auto_power.append(np.asarray(result["pta_response"]["background"], dtype=float))
        foreground_auto_power.append(np.asarray(result["pta_response"]["foreground"], dtype=float))
        background_mean_map.append(np.asarray(result["split"]["background_mean_map"], dtype=float))
        foreground_mean_map.append(np.asarray(result["split"]["foreground_mean_map"], dtype=float))
        split_effective_source_count_total.append(
            np.asarray(result["split"]["effective_source_count_total"], dtype=float)
        )
        split_effective_source_count_background.append(
            np.asarray(result["split"]["effective_source_count_background"], dtype=float)
        )
        split_dominant_fraction.append(np.asarray(result["split"]["dominant_fraction"], dtype=float))
        split_foreground_fraction.append(np.asarray(result["split"]["foreground_fraction"], dtype=float))
        lss_delta_shells.append(np.asarray(result["lss_field"]["delta"], dtype=float))
        lss_total_delta.append(np.asarray(result["lss_field"]["total_delta"], dtype=float))
        anisotropy_contrast_per_frequency.append(
            np.asarray(
                result["pta_response"]["diagnostics"]["anisotropy"]["anisotropy_contrast_per_frequency"],
                dtype=float,
            )
        )
        hd_best_fit_amplitude_per_frequency.append(
            np.asarray(
                result["pta_response"]["diagnostics"]["anisotropy"]["hd_best_fit_amplitude_per_frequency"],
                dtype=float,
            )
        )
        cross_power_residual_to_hd_per_frequency.append(
            np.asarray(
                result["pta_response"]["diagnostics"]["anisotropy"]["cross_power_residual_to_hd_per_frequency"],
                dtype=float,
            )
        )
        total_cross_power_pairs.append(_pair_view(sample_total_cross, edge_index))
        background_cross_power_pairs.append(_pair_view(sample_background_cross, edge_index))
        foreground_cross_power_pairs.append(_pair_view(sample_foreground_cross, edge_index))
        config_snapshots.append(result["config_snapshot"])
        sample_records.append(
            {
                "sample_id": spec.sample_id,
                "seed": sample_config.seed,
                "note": spec.note,
                "core_parameters": {
                    name: value for name, value in zip(_core_parameter_names(), _core_parameter_vector(sample_config).tolist())
                },
                "run_output_json": result["output_path"],
                "config_snapshot_index": config_index,
            }
        )

    dataset_arrays = {
        "sample_ids": _string_array(sample_ids),
        "sample_seeds": np.asarray(sample_seeds, dtype=int),
        "sample_notes": _string_array(sample_notes),
        "core_parameter_names": _string_array(_core_parameter_names()),
        "core_parameters": np.stack(core_parameters, axis=0),
        "frequencies_hz": np.asarray(reference_frequency_grid, dtype=float),
        "pulsar_names": _string_array(pulsar_names),
        "node_features": node_features.astype(float),
        "node_directions": node_directions.astype(float),
        "edge_index": edge_index.astype(int),
        "edge_separation_deg": edge_separation_deg.astype(float),
        "hd_template_matrix": hd_template_matrix.astype(float),
        "hd_template_pairs": edge_hd_template.astype(float),
        "total_cross_power": np.stack(total_cross_power, axis=0),
        "background_cross_power": np.stack(background_cross_power, axis=0),
        "foreground_cross_power": np.stack(foreground_cross_power, axis=0),
        "total_cross_power_pairs": np.stack(total_cross_power_pairs, axis=0),
        "background_cross_power_pairs": np.stack(background_cross_power_pairs, axis=0),
        "foreground_cross_power_pairs": np.stack(foreground_cross_power_pairs, axis=0),
        "total_auto_power": np.stack(total_auto_power, axis=0),
        "background_auto_power": np.stack(background_auto_power, axis=0),
        "foreground_auto_power": np.stack(foreground_auto_power, axis=0),
        "background_mean_map": np.stack(background_mean_map, axis=0),
        "foreground_mean_map": np.stack(foreground_mean_map, axis=0),
        "split_effective_source_count_total": np.stack(split_effective_source_count_total, axis=0),
        "split_effective_source_count_background": np.stack(split_effective_source_count_background, axis=0),
        "split_dominant_fraction": np.stack(split_dominant_fraction, axis=0),
        "split_foreground_fraction": np.stack(split_foreground_fraction, axis=0),
        "lss_delta_shells": np.stack(lss_delta_shells, axis=0),
        "lss_total_delta": np.stack(lss_total_delta, axis=0),
        "anisotropy_contrast_per_frequency": np.stack(anisotropy_contrast_per_frequency, axis=0),
        "hd_best_fit_amplitude_per_frequency": np.stack(hd_best_fit_amplitude_per_frequency, axis=0),
        "cross_power_residual_to_hd_per_frequency": np.stack(cross_power_residual_to_hd_per_frequency, axis=0),
    }
    dataset_path = output_path / "hgnn_v1_dataset.npz"
    np.savez_compressed(dataset_path, **dataset_arrays)

    index_path = _write_json(
        output_path / "dataset_index.json",
        {
            "dataset_version": "hgnn_ideal_v1",
            "dataset_path": dataset_path,
            "n_samples": len(sample_records),
            "sample_records": sample_records,
            "config_snapshot_path": output_path / "config_snapshots.json",
        },
    )
    config_snapshot_path = _write_json(output_path / "config_snapshots.json", config_snapshots)
    validation = validate_hgnn_v1_dataset(output_path)

    return {
        "dataset_path": dataset_path,
        "dataset_index_path": index_path,
        "config_snapshots_path": config_snapshot_path,
        "validation_summary_path": validation["validation_summary_path"],
        "validation_report_path": validation["validation_report_path"],
        "n_samples": len(sample_records),
        "sample_ids": sample_ids,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate and validate HGNN ideal training data v1.")
    parser.add_argument("--config", default="configs/prototype.yaml", help="Path to the base YAML config.")
    parser.add_argument("--output", default="outputs/hgnn_v1", help="Output directory for dataset artifacts.")
    parser.add_argument(
        "--limit-samples",
        type=int,
        default=None,
        help="Optionally truncate the default sample list for smoke tests.",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Skip generation and re-run validation for an existing dataset in the output directory.",
    )
    args = parser.parse_args(argv)

    if args.validate_only:
        validation = validate_hgnn_v1_dataset(args.output)
        print(validation["validation_summary_path"])
        return 0

    specs = default_hgnn_v1_sample_specs() if args.limit_samples is None else default_hgnn_v1_sample_specs()[: args.limit_samples]
    result = generate_hgnn_v1_dataset(args.config, args.output, sample_specs=specs)
    print(result["dataset_path"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
