from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import sys
from typing import Any

import numpy as np

from .background_sampler import sample_background_map, sample_background_residuals
from .config import PrototypeConfig, load_config
from .cosmology import build_cosmology_backend
from .foreground_sampler import sample_foreground_catalog, sample_foreground_residuals
from .grid import build_grids
from .io import write_output
from .lss_field import generate_lss_field
from .modulation import apply_lss_modulation, summarize_lss_modulation
from .noise import sample_noise_residuals
from .observation import (
    build_observation_schedules,
    build_pulsar_metadata,
    build_residual_fourier_bases,
)
from .population_model import compute_population_terms
from .pta_response import (
    anisotropy_response_diagnostics,
    dual_polarization_response,
    isotropic_hd_diagnostic,
    pair_separation_matrix_deg,
    project_background_map,
    project_foreground_catalog,
    summarize_cross_power,
    tensor_antenna_patterns,
)
from .splitter import split_foreground_background
from .timing_model import build_timing_models, project_post_fit_component
from .types import (
    ObservationSchedule,
    PulsarMetadata,
    ResidualFourierBasis,
    ResidualTimeseries,
    TimingModelDesign,
)


def _spawn_named_rngs(seed: int, names: tuple[str, ...]) -> dict[str, np.random.Generator]:
    seed_sequence = np.random.SeedSequence(int(seed))
    children = seed_sequence.spawn(len(names))
    return {
        name: np.random.default_rng(child)
        for name, child in zip(names, children, strict=True)
    }



def _as_config(config_or_path: PrototypeConfig | str | Path) -> PrototypeConfig:
    if isinstance(config_or_path, PrototypeConfig):
        return config_or_path
    return load_config(config_or_path)



def _pulsar_payload(pulsars: list[PulsarMetadata]) -> list[dict[str, Any]]:
    return [
        {
            "name": pulsar.name,
            "index": pulsar.index,
            "lon_deg": pulsar.lon_deg,
            "lat_deg": pulsar.lat_deg,
            "direction_unit_vector": pulsar.direction_unit_vector,
            "distance_kpc": pulsar.distance_kpc,
            "distance_seconds": pulsar.distance_seconds,
        }
        for pulsar in pulsars
    ]



def _schedule_payload(schedules: list[ObservationSchedule]) -> list[dict[str, Any]]:
    return [
        {
            "pulsar_name": schedule.pulsar_name,
            "n_toas": int(schedule.toa_mjd.size),
            "n_valid_toas": int(np.sum(np.asarray(schedule.toa_valid_mask, dtype=bool))),
            "toa_mjd": schedule.toa_mjd,
            "toa_seconds": schedule.toa_seconds,
            "observing_frequency_mhz": schedule.observing_frequency_mhz,
            "toa_valid_mask": schedule.toa_valid_mask,
            "nominal_band_center_mhz": schedule.nominal_band_center_mhz,
            "nominal_band_count": schedule.nominal_band_count,
            "span_days": schedule.span_days,
            "mean_cadence_days": schedule.mean_cadence_days,
            "target_mean_cadence_days": schedule.target_mean_cadence_days,
            "cadence_jitter_fraction": schedule.cadence_jitter_fraction,
            "seasonal_gap_start_day": schedule.seasonal_gap_start_day,
            "seasonal_gap_duration_days": schedule.seasonal_gap_duration_days,
            "min_observations": schedule.min_observations,
        }
        for schedule in schedules
    ]



def _fourier_basis_payload(bases: list[ResidualFourierBasis]) -> list[dict[str, Any]]:
    return [
        {
            "pulsar_name": basis.pulsar_name,
            "n_frequencies": int(basis.frequencies_hz.size),
            "frequencies_hz": basis.frequencies_hz,
            "angular_frequencies_rad_s": basis.angular_frequencies_rad_s,
            "reference_time_seconds": basis.reference_time_seconds,
            "time_offsets_seconds": basis.time_offsets_seconds,
            "design_matrix": basis.design_matrix,
            "normalization": basis.normalization,
            "time_unit": basis.time_unit,
            "coefficient_order": basis.coefficient_order,
        }
        for basis in bases
    ]



def _timing_model_payload(models: list[TimingModelDesign]) -> list[dict[str, Any]]:
    return [
        {
            "pulsar_name": model.pulsar_name,
            "basis_labels": list(model.basis_labels),
            "physical_basis_labels": list(model.physical_basis_labels),
            "omitted_basis_labels": list(model.omitted_basis_labels),
            "shared_basis_labels": list(model.shared_basis_labels),
            "reference_time_seconds": model.reference_time_seconds,
            "design_matrix": model.design_matrix,
            "physical_design_matrix": model.physical_design_matrix,
            "normal_matrix": model.normal_matrix,
            "projector": model.projector,
            "fit_weight_diagonal": model.fit_weight_diagonal,
            "prior_precision_diagonal": model.prior_precision_diagonal,
            "prior_precision_matrix": model.prior_precision_matrix,
            "rank": model.rank,
            "rcond": model.rcond,
            "n_toas": int(model.design_matrix.shape[0]),
            "n_parameters": int(model.design_matrix.shape[1]),
        }
        for model in models
    ]



def _residual_timeseries_payload(series: list[ResidualTimeseries]) -> list[dict[str, Any]]:
    return [
        {
            "pulsar_name": item.pulsar_name,
            "n_toas": int(item.toa_mjd.size),
            "toa_mjd": item.toa_mjd,
            "toa_seconds": item.toa_seconds,
            "residual_seconds": item.residual_seconds,
        }
        for item in series
    ]



def _sum_residual_timeseries(*components: list[ResidualTimeseries]) -> list[ResidualTimeseries]:
    if not components:
        return []
    n_pulsars = len(components[0])
    summed: list[ResidualTimeseries] = []
    for index in range(n_pulsars):
        reference = components[0][index]
        total = np.zeros_like(reference.residual_seconds, dtype=float)
        for component in components:
            current = component[index]
            if current.pulsar_name != reference.pulsar_name:
                raise ValueError("Residual components are misaligned in pulsar order.")
            if not np.array_equal(current.toa_seconds, reference.toa_seconds):
                raise ValueError("Residual components must share the same TOA grid for addition.")
            total += current.residual_seconds
        summed.append(
            ResidualTimeseries(
                pulsar_name=reference.pulsar_name,
                toa_mjd=reference.toa_mjd,
                toa_seconds=reference.toa_seconds,
                residual_seconds=total,
            )
        )
    return summed



def _project_component_postfit(
    component: list[ResidualTimeseries],
    timing_models: list[TimingModelDesign],
) -> list[ResidualTimeseries]:
    projected_residuals = project_post_fit_component(component, timing_models)
    projected: list[ResidualTimeseries] = []
    for item, projected_residual in zip(component, projected_residuals, strict=True):
        projected.append(
            ResidualTimeseries(
                pulsar_name=item.pulsar_name,
                toa_mjd=item.toa_mjd,
                toa_seconds=item.toa_seconds,
                residual_seconds=projected_residual,
            )
        )
    return projected



def _piecewise_linear_product_integral(
    sample_times: np.ndarray,
    sample_values_i: np.ndarray,
    sample_values_j: np.ndarray,
) -> float:
    if sample_times.size <= 1:
        return 0.0

    total = 0.0
    for index in range(sample_times.size - 1):
        width = float(sample_times[index + 1] - sample_times[index])
        if width <= 0.0:
            continue
        vi0 = float(sample_values_i[index])
        vi1 = float(sample_values_i[index + 1])
        vj0 = float(sample_values_j[index])
        vj1 = float(sample_values_j[index + 1])
        dvi = vi1 - vi0
        dvj = vj1 - vj0
        total += width * (
            vi0 * vj0
            + 0.5 * (vi0 * dvj + vj0 * dvi)
            + (dvi * dvj) / 3.0
        )
    return total



def _time_averaged_auto_power(sample_times: np.ndarray, sample_values: np.ndarray) -> float:
    if sample_values.size == 0:
        return 0.0
    if sample_values.size == 1:
        return float(sample_values[0] ** 2)
    duration = float(sample_times[-1] - sample_times[0])
    if duration <= 0.0:
        return float(np.mean(sample_values**2))
    integral = _piecewise_linear_product_integral(sample_times, sample_values, sample_values)
    return float(integral / duration)



def _pairwise_interpolated_cross_power(
    sample_times_i: np.ndarray,
    sample_values_i: np.ndarray,
    sample_times_j: np.ndarray,
    sample_values_j: np.ndarray,
) -> float:
    if sample_values_i.size == 0 or sample_values_j.size == 0:
        return 0.0

    overlap_start = max(float(sample_times_i[0]), float(sample_times_j[0]))
    overlap_end = min(float(sample_times_i[-1]), float(sample_times_j[-1]))
    if overlap_end < overlap_start:
        return 0.0
    if overlap_end == overlap_start:
        return float(
            np.interp(overlap_start, sample_times_i, sample_values_i)
            * np.interp(overlap_start, sample_times_j, sample_values_j)
        )

    shared_grid = np.unique(
        np.concatenate(
            [
                sample_times_i[(sample_times_i >= overlap_start) & (sample_times_i <= overlap_end)],
                sample_times_j[(sample_times_j >= overlap_start) & (sample_times_j <= overlap_end)],
                np.asarray([overlap_start, overlap_end], dtype=float),
            ]
        )
    )
    if shared_grid.size == 1:
        return float(
            np.interp(shared_grid[0], sample_times_i, sample_values_i)
            * np.interp(shared_grid[0], sample_times_j, sample_values_j)
        )

    aligned_i = np.interp(shared_grid, sample_times_i, sample_values_i)
    aligned_j = np.interp(shared_grid, sample_times_j, sample_values_j)
    duration = max(float(shared_grid[-1] - shared_grid[0]), 1.0e-30)
    integral = _piecewise_linear_product_integral(shared_grid, aligned_i, aligned_j)
    return float(integral / duration)



def residual_cross_statistic(
    values: np.ndarray,
    toa_seconds: np.ndarray,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    toa_seconds = np.asarray(toa_seconds, dtype=float)
    if values.shape != toa_seconds.shape:
        raise ValueError("values and toa_seconds must share the same shape.")

    if valid_mask is None:
        valid_mask = np.ones_like(values, dtype=bool)
    else:
        valid_mask = np.asarray(valid_mask, dtype=bool)
        if valid_mask.shape != values.shape:
            raise ValueError("valid_mask must match values.shape.")

    n_pulsars = values.shape[0]
    statistic = np.zeros((n_pulsars, n_pulsars), dtype=float)
    series = [
        (
            toa_seconds[index, valid_mask[index]],
            values[index, valid_mask[index]],
        )
        for index in range(n_pulsars)
    ]
    for i in range(n_pulsars):
        sample_times_i, sample_values_i = series[i]
        statistic[i, i] = _time_averaged_auto_power(sample_times_i, sample_values_i)
        for j in range(i + 1, n_pulsars):
            sample_times_j, sample_values_j = series[j]
            value = _pairwise_interpolated_cross_power(
                sample_times_i,
                sample_values_i,
                sample_times_j,
                sample_values_j,
            )
            statistic[i, j] = value
            statistic[j, i] = value
    return statistic



def _residual_cross_statistic(component: list[ResidualTimeseries]) -> np.ndarray:
    n_pulsars = len(component)
    max_toas = max((item.residual_seconds.size for item in component), default=0)
    values = np.zeros((n_pulsars, max_toas), dtype=float)
    toa_seconds = np.zeros((n_pulsars, max_toas), dtype=float)
    valid_mask = np.zeros((n_pulsars, max_toas), dtype=bool)

    for index, item in enumerate(component):
        n_toas = item.residual_seconds.size
        values[index, :n_toas] = item.residual_seconds
        toa_seconds[index, :n_toas] = item.toa_seconds
        valid_mask[index, :n_toas] = True

    return residual_cross_statistic(values, toa_seconds, valid_mask)



def _component_sum_closure_max_abs(
    total_component: list[ResidualTimeseries],
    *components: list[ResidualTimeseries],
) -> np.ndarray:
    if not total_component:
        return np.zeros(1, dtype=float)

    max_abs = 0.0
    for bundled in zip(total_component, *components, strict=True):
        total = bundled[0]
        reference = np.zeros_like(total.residual_seconds, dtype=float)
        for item in bundled[1:]:
            reference += item.residual_seconds
        if reference.shape != total.residual_seconds.shape:
            raise ValueError("Residual components must share the same shape for closure checks.")
        max_abs = max(max_abs, float(np.max(np.abs(total.residual_seconds - reference))))
    return np.asarray([max_abs], dtype=float)



def _postfit_norm_ratio(
    prefit_component: list[ResidualTimeseries],
    postfit_component: list[ResidualTimeseries],
) -> np.ndarray:
    ratios: list[float] = []
    for prefit, postfit in zip(prefit_component, postfit_component, strict=True):
        numerator = float(np.linalg.norm(postfit.residual_seconds))
        denominator = max(float(np.linalg.norm(prefit.residual_seconds)), 1.0e-30)
        ratios.append(numerator / denominator)
    return np.asarray(ratios, dtype=float)



def run_pipeline(config_or_path: PrototypeConfig | str | Path) -> dict[str, Any]:
    config = _as_config(config_or_path)
    rng_streams = _spawn_named_rngs(
        config.seed,
        (
            "pulsar_metadata",
            "observation",
            "lss",
            "background_map",
            "foreground_catalog",
            "background_residuals",
            "intrinsic_noise",
            "common_mode_systematics",
        ),
    )

    pulsar_metadata = build_pulsar_metadata(config.pulsars, config, rng_streams["pulsar_metadata"])
    pulsar_names = [pulsar.name for pulsar in pulsar_metadata]
    pulsar_dirs = np.stack([pulsar.direction_unit_vector for pulsar in pulsar_metadata], axis=0)
    observation_schedules = build_observation_schedules(pulsar_metadata, config, rng_streams["observation"])
    residual_fourier_bases = build_residual_fourier_bases(observation_schedules, config.residual_basis)
    timing_models = build_timing_models(observation_schedules, pulsar_metadata, config.timing_model, config.white_noise)

    cosmology = build_cosmology_backend(config.cosmology)
    grids = build_grids(config)
    lss_field = generate_lss_field(config, grids, rng_streams["lss"], cosmology)
    population = compute_population_terms(config, grids, cosmology)
    local_expected = apply_lss_modulation(
        population.expected_counts_iso,
        lss_field.delta,
        config.population.b_BH,
    )
    lss_modulation_diagnostics = summarize_lss_modulation(
        population.expected_counts_iso,
        local_expected,
        lss_field.delta,
        config.population.b_BH,
    )

    split = split_foreground_background(
        local_expected,
        population.source_power,
        population.source_power_squared,
        config.split.foreground_threshold,
        config.split.effective_source_count_threshold,
        config.split.background_power_retention_threshold,
    )
    background_power_map = sample_background_map(
        split.background_power_map,
        split.background_fourth_moment_map,
        rng_streams["background_map"],
        config.background.gaussian_fraction,
    )
    foreground_catalog = sample_foreground_catalog(
        local_expected,
        population.source_power,
        split.foreground_mask,
        grids.sky,
        grids.frequencies_hz,
        rng_streams["foreground_catalog"],
    )

    antenna_plus, antenna_cross = tensor_antenna_patterns(pulsar_dirs, grids.sky.sky_dirs)
    background_dual_response = dual_polarization_response(
        background_power_map,
        pulsar_dirs,
        grids.sky.sky_dirs,
    )
    background_auto, background_cross = project_background_map(
        background_power_map,
        pulsar_dirs,
        grids.sky.sky_dirs,
    )
    foreground_auto, foreground_cross = project_foreground_catalog(
        foreground_catalog,
        grids.frequencies_hz.size,
        pulsar_dirs,
    )
    total_auto = background_auto + foreground_auto
    total_cross = background_cross + foreground_cross

    background_pairs = summarize_cross_power(background_cross, pulsar_names)
    foreground_pairs = summarize_cross_power(foreground_cross, pulsar_names)
    total_pairs = summarize_cross_power(total_cross, pulsar_names)
    hd_diagnostic = isotropic_hd_diagnostic(pulsar_dirs, grids.sky.sky_dirs)
    anisotropy_diagnostic = anisotropy_response_diagnostics(
        background_power_map,
        background_cross,
        pulsar_dirs,
        grids.sky.sky_dirs,
        b_BH=config.population.b_BH,
        foreground_cross_power=foreground_cross,
        total_cross_power=total_cross,
    )

    background_residuals = sample_background_residuals(
        background_power_map,
        grids.frequencies_hz,
        residual_fourier_bases,
        pulsar_metadata,
        observation_schedules,
        grids.sky.sky_dirs,
        rng_streams["background_residuals"],
    )
    foreground_residuals = sample_foreground_residuals(
        foreground_catalog,
        pulsar_metadata,
        observation_schedules,
        include_pulsar_term=True,
    )
    noise_residuals = sample_noise_residuals(
        pulsar_metadata,
        observation_schedules,
        residual_fourier_bases,
        config.white_noise,
        config.red_noise,
        config.dm_noise,
        config.array_heterogeneity,
        config.common_mode_systematics,
        rng_streams["intrinsic_noise"],
        rng_streams["common_mode_systematics"],
    )

    gw_background_earth_prefit = background_residuals["earth"]
    gw_background_pulsar_prefit = background_residuals["pulsar"]
    gw_foreground_earth_prefit = foreground_residuals["earth"]
    gw_foreground_pulsar_prefit = foreground_residuals["pulsar"]
    gw_total_prefit = _sum_residual_timeseries(
        gw_background_earth_prefit,
        gw_background_pulsar_prefit,
        gw_foreground_earth_prefit,
        gw_foreground_pulsar_prefit,
    )
    white_noise_prefit = noise_residuals.white_noise
    red_noise_prefit = noise_residuals.red_noise
    dm_noise_prefit = noise_residuals.dm_noise
    clock_noise_prefit = noise_residuals.clock_noise
    ephemeris_noise_prefit = noise_residuals.ephemeris_noise
    backend_noise_prefit = noise_residuals.backend_noise
    common_mode_noise_prefit = noise_residuals.common_mode_noise
    noise_total_prefit = noise_residuals.total_noise
    total_prefit = _sum_residual_timeseries(
        gw_total_prefit,
        white_noise_prefit,
        red_noise_prefit,
        dm_noise_prefit,
        clock_noise_prefit,
        ephemeris_noise_prefit,
        backend_noise_prefit,
    )

    gw_background_earth_postfit = _project_component_postfit(gw_background_earth_prefit, timing_models)
    gw_background_pulsar_postfit = _project_component_postfit(gw_background_pulsar_prefit, timing_models)
    gw_foreground_earth_postfit = _project_component_postfit(gw_foreground_earth_prefit, timing_models)
    gw_foreground_pulsar_postfit = _project_component_postfit(gw_foreground_pulsar_prefit, timing_models)
    gw_total_postfit = _sum_residual_timeseries(
        gw_background_earth_postfit,
        gw_background_pulsar_postfit,
        gw_foreground_earth_postfit,
        gw_foreground_pulsar_postfit,
    )
    white_noise_postfit = _project_component_postfit(white_noise_prefit, timing_models)
    red_noise_postfit = _project_component_postfit(red_noise_prefit, timing_models)
    dm_noise_postfit = _project_component_postfit(dm_noise_prefit, timing_models)
    clock_noise_postfit = _project_component_postfit(clock_noise_prefit, timing_models)
    ephemeris_noise_postfit = _project_component_postfit(ephemeris_noise_prefit, timing_models)
    backend_noise_postfit = _project_component_postfit(backend_noise_prefit, timing_models)
    common_mode_noise_postfit = _sum_residual_timeseries(
        clock_noise_postfit,
        ephemeris_noise_postfit,
        backend_noise_postfit,
    )
    anisotropy_diagnostic = anisotropy_response_diagnostics(
        background_power_map,
        background_cross,
        pulsar_dirs,
        grids.sky.sky_dirs,
        b_BH=config.population.b_BH,
        foreground_cross_power=foreground_cross,
        total_cross_power=total_cross,
        systematics_cross_power=_residual_cross_statistic(common_mode_noise_postfit),
    )
    noise_total_postfit = _sum_residual_timeseries(
        white_noise_postfit,
        red_noise_postfit,
        dm_noise_postfit,
        clock_noise_postfit,
        ephemeris_noise_postfit,
        backend_noise_postfit,
    )
    total_postfit = _sum_residual_timeseries(
        gw_total_postfit,
        white_noise_postfit,
        red_noise_postfit,
        dm_noise_postfit,
        clock_noise_postfit,
        ephemeris_noise_postfit,
        backend_noise_postfit,
    )

    payload = {
        "config_snapshot": asdict(config),
        "metadata": {
            "seed": config.seed,
            "rng_streams": list(rng_streams.keys()),
            "sky_scheme": grids.sky.scheme,
            "n_pixels": int(grids.sky.pixel_indices.size),
            "n_pulsars": len(pulsar_names),
            "n_foreground_sources": len(foreground_catalog),
        },
        "cosmology": {
            "backend": config.cosmology.backend,
            "redshifts": grids.redshifts,
            "hubble_km_s_mpc": cosmology.hubble_km_s_mpc(grids.redshifts),
            "comoving_distance_mpc": cosmology.comoving_distance_mpc(grids.redshifts),
            "luminosity_distance_mpc": cosmology.luminosity_distance_mpc(grids.redshifts),
            "differential_comoving_volume_mpc3_per_sr": cosmology.differential_comoving_volume_mpc3_per_sr(
                grids.redshifts
            ),
            "growth_factor": cosmology.growth_factor(grids.redshifts),
        },
        "grids": {
            "frequencies_hz": grids.frequencies_hz,
            "frequency_bin_widths_hz": grids.frequency_bin_widths_hz,
            "redshifts": grids.redshifts,
            "redshift_bin_widths": grids.redshift_bin_widths,
            "masses_msun": grids.masses_msun,
            "mass_bin_widths_msun": grids.mass_bin_widths_msun,
            "sky_lon_deg": grids.sky.lon_deg,
            "sky_lat_deg": grids.sky.lat_deg,
        },
        "lss_field": {
            "delta": lss_field.delta,
            "total_delta": lss_field.total_delta,
            "shell_redshifts": lss_field.shell_redshifts,
            "shell_comoving_widths_mpc": lss_field.shell_comoving_widths_mpc,
            "cl_model": lss_field.cl_model,
            "cl_cross_model": lss_field.cl_cross_model,
            "realized_cl": lss_field.realized_cl,
            "shell_correlation_matrix": lss_field.shell_correlation_matrix,
            "diagnostics": lss_field.diagnostics,
        },
        "population": {
            "expected_counts_iso": population.expected_counts_iso,
            "source_power": population.source_power,
            "source_power_squared": population.source_power_squared,
            "first_moment_iso": population.first_moment_iso,
            "second_moment_iso": population.second_moment_iso,
            "fourth_moment_iso": population.fourth_moment_iso,
            "diagnostics": population.diagnostics,
            "local_expected": local_expected,
            "modulation_diagnostics": lss_modulation_diagnostics,
        },
        "split": {
            "foreground_mask": split.foreground_mask,
            "background_mask": split.background_mask,
            "foreground_mean_map": split.foreground_mean_map,
            "background_mean_map": split.background_mean_map,
            "background_power_map": split.background_power_map,
            "background_power_total": split.background_power_total,
            "background_fourth_moment_map": split.background_fourth_moment_map,
            "foreground_total": split.foreground_total,
            "background_total": split.background_total,
            "effective_source_count_total": split.effective_source_count_total,
            "effective_source_count_background": split.effective_source_count_background,
            "dominant_fraction": split.dominant_fraction,
            "foreground_fraction": split.foreground_fraction,
            "diagnostics": split.diagnostics,
        },
        "foreground_catalog": foreground_catalog,
        "pta_response": {
            "pulsar_names": pulsar_names,
            "pair_separation_deg": pair_separation_matrix_deg(pulsar_dirs),
            "antenna_patterns": {
                "plus": antenna_plus,
                "cross": antenna_cross,
            },
            "background_dual_polarization_response": background_dual_response,
            "background": background_auto,
            "foreground": foreground_auto,
            "total": total_auto,
            "background_cross_power": background_cross,
            "foreground_cross_power": foreground_cross,
            "total_cross_power": total_cross,
            "background_pairs": background_pairs,
            "foreground_pairs": foreground_pairs,
            "total_pairs": total_pairs,
            "diagnostics": {
                "hellings_downs": hd_diagnostic,
                "anisotropy": anisotropy_diagnostic,
            },
        },
        "residual_backbone": {
            "pulsars": _pulsar_payload(pulsar_metadata),
            "observation_schedules": _schedule_payload(observation_schedules),
            "residual_fourier_basis": _fourier_basis_payload(residual_fourier_bases),
            "timing_model": _timing_model_payload(timing_models),
            "diagnostics": {
                "source_frequency_grid_hz": grids.frequencies_hz,
                "residual_basis_lengths": np.asarray(
                    [basis.frequencies_hz.size for basis in residual_fourier_bases],
                    dtype=int,
                ),
                "schedule_lengths": np.asarray(
                    [schedule.toa_mjd.size for schedule in observation_schedules],
                    dtype=int,
                ),
            },
        },
        "gw_residuals": {
            "prefit": {
                "gw_background_earth_prefit": _residual_timeseries_payload(gw_background_earth_prefit),
                "gw_background_pulsar_prefit": _residual_timeseries_payload(gw_background_pulsar_prefit),
                "gw_foreground_earth_prefit": _residual_timeseries_payload(gw_foreground_earth_prefit),
                "gw_foreground_pulsar_prefit": _residual_timeseries_payload(gw_foreground_pulsar_prefit),
                "gw_total_prefit": _residual_timeseries_payload(gw_total_prefit),
            },
            "postfit": {
                "gw_background_earth_postfit": _residual_timeseries_payload(gw_background_earth_postfit),
                "gw_background_pulsar_postfit": _residual_timeseries_payload(gw_background_pulsar_postfit),
                "gw_foreground_earth_postfit": _residual_timeseries_payload(gw_foreground_earth_postfit),
                "gw_foreground_pulsar_postfit": _residual_timeseries_payload(gw_foreground_pulsar_postfit),
                "gw_total_postfit": _residual_timeseries_payload(gw_total_postfit),
            },
            "diagnostics": {
                "background_residual_frequencies_hz": background_residuals["residual_frequencies_hz"],
                "background_earth_term_cross_statistic": _residual_cross_statistic(gw_background_earth_prefit),
                "background_total_cross_statistic": _residual_cross_statistic(background_residuals["total"]),
                "component_sum_closure_max_abs_prefit": _component_sum_closure_max_abs(
                    gw_total_prefit,
                    gw_background_earth_prefit,
                    gw_background_pulsar_prefit,
                    gw_foreground_earth_prefit,
                    gw_foreground_pulsar_prefit,
                ),
                "component_sum_closure_max_abs_postfit": _component_sum_closure_max_abs(
                    gw_total_postfit,
                    gw_background_earth_postfit,
                    gw_background_pulsar_postfit,
                    gw_foreground_earth_postfit,
                    gw_foreground_pulsar_postfit,
                ),
                "background_sampler": background_residuals["diagnostics"],
                "foreground_sampler": foreground_residuals["diagnostics"],
            },
        },
        "residual_v1": {
            "noise_parameters": [asdict(parameter) for parameter in noise_residuals.parameters],
            "prefit": {
                "gw_total_prefit": _residual_timeseries_payload(gw_total_prefit),
                "white_noise_prefit": _residual_timeseries_payload(white_noise_prefit),
                "red_noise_prefit": _residual_timeseries_payload(red_noise_prefit),
                "dm_noise_prefit": _residual_timeseries_payload(dm_noise_prefit),
                "clock_noise_prefit": _residual_timeseries_payload(clock_noise_prefit),
                "ephemeris_noise_prefit": _residual_timeseries_payload(ephemeris_noise_prefit),
                "backend_noise_prefit": _residual_timeseries_payload(backend_noise_prefit),
                "common_mode_noise_prefit": _residual_timeseries_payload(common_mode_noise_prefit),
                "noise_total_prefit": _residual_timeseries_payload(noise_total_prefit),
                "total_prefit": _residual_timeseries_payload(total_prefit),
            },
            "postfit": {
                "gw_total_postfit": _residual_timeseries_payload(gw_total_postfit),
                "white_noise_postfit": _residual_timeseries_payload(white_noise_postfit),
                "red_noise_postfit": _residual_timeseries_payload(red_noise_postfit),
                "dm_noise_postfit": _residual_timeseries_payload(dm_noise_postfit),
                "clock_noise_postfit": _residual_timeseries_payload(clock_noise_postfit),
                "ephemeris_noise_postfit": _residual_timeseries_payload(ephemeris_noise_postfit),
                "backend_noise_postfit": _residual_timeseries_payload(backend_noise_postfit),
                "common_mode_noise_postfit": _residual_timeseries_payload(common_mode_noise_postfit),
                "noise_total_postfit": _residual_timeseries_payload(noise_total_postfit),
                "total_postfit": _residual_timeseries_payload(total_postfit),
            },
            "diagnostics": {
                "component_sum_closure_max_abs_prefit": _component_sum_closure_max_abs(
                    total_prefit,
                    gw_total_prefit,
                    white_noise_prefit,
                    red_noise_prefit,
                    dm_noise_prefit,
                    clock_noise_prefit,
                    ephemeris_noise_prefit,
                    backend_noise_prefit,
                ),
                "component_sum_closure_max_abs_postfit": _component_sum_closure_max_abs(
                    total_postfit,
                    gw_total_postfit,
                    white_noise_postfit,
                    red_noise_postfit,
                    dm_noise_postfit,
                    clock_noise_postfit,
                    ephemeris_noise_postfit,
                    backend_noise_postfit,
                ),
                "white_noise_postfit_norm_ratio_per_pulsar": _postfit_norm_ratio(
                    white_noise_prefit,
                    white_noise_postfit,
                ),
                "red_noise_postfit_norm_ratio_per_pulsar": _postfit_norm_ratio(
                    red_noise_prefit,
                    red_noise_postfit,
                ),
                "dm_noise_postfit_norm_ratio_per_pulsar": _postfit_norm_ratio(
                    dm_noise_prefit,
                    dm_noise_postfit,
                ),
                "clock_noise_postfit_norm_ratio_per_pulsar": _postfit_norm_ratio(
                    clock_noise_prefit,
                    clock_noise_postfit,
                ),
                "ephemeris_noise_postfit_norm_ratio_per_pulsar": _postfit_norm_ratio(
                    ephemeris_noise_prefit,
                    ephemeris_noise_postfit,
                ),
                "backend_noise_postfit_norm_ratio_per_pulsar": _postfit_norm_ratio(
                    backend_noise_prefit,
                    backend_noise_postfit,
                ),
                "gw_postfit_norm_ratio_per_pulsar": _postfit_norm_ratio(
                    gw_total_prefit,
                    gw_total_postfit,
                ),
                "total_postfit_norm_ratio_per_pulsar": _postfit_norm_ratio(
                    total_prefit,
                    total_postfit,
                ),
                "white_noise": noise_residuals.diagnostics,
                "noise_components": noise_residuals.diagnostics,
                "red_noise_psd_frequencies_hz": background_residuals["residual_frequencies_hz"],
            },
        },
    }
    output_path = write_output(payload, config.output.directory, config.output.filename)
    payload["output_path"] = output_path
    return payload


if __name__ == "__main__":
    config_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("configs/prototype.yaml")
    result = run_pipeline(config_path)
    print(result["output_path"])
