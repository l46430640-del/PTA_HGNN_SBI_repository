from __future__ import annotations

import math
from typing import Any

import numpy as np

from .config import PulsarConfig
from .grid import unit_vector_from_lonlat
from .types import ForegroundSource



def build_pulsar_directions(pulsars: list[PulsarConfig]) -> tuple[list[str], np.ndarray]:
    names = [pulsar.name for pulsar in pulsars]
    lon = np.array([pulsar.lon_deg for pulsar in pulsars], dtype=float)
    lat = np.array([pulsar.lat_deg for pulsar in pulsars], dtype=float)
    return names, unit_vector_from_lonlat(lon, lat)



def _transverse_basis(propagation_dirs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    reference = np.tile(np.array([0.0, 0.0, 1.0], dtype=float), (propagation_dirs.shape[0], 1))
    nearly_parallel = np.abs(np.sum(reference * propagation_dirs, axis=1)) > 0.9
    reference[nearly_parallel] = np.array([1.0, 0.0, 0.0], dtype=float)

    basis_u = np.cross(reference, propagation_dirs)
    basis_u /= np.linalg.norm(basis_u, axis=1, keepdims=True)
    basis_v = np.cross(propagation_dirs, basis_u)
    basis_v /= np.linalg.norm(basis_v, axis=1, keepdims=True)
    return basis_u, basis_v



def tensor_antenna_patterns(pulsar_dirs: np.ndarray, source_dirs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    propagation_dirs = -source_dirs
    basis_u, basis_v = _transverse_basis(propagation_dirs)
    denominator = 1.0 + pulsar_dirs @ propagation_dirs.T
    denominator = np.where(np.abs(denominator) < 1.0e-6, 1.0e-6, denominator)

    p_dot_u = pulsar_dirs @ basis_u.T
    p_dot_v = pulsar_dirs @ basis_v.T
    f_plus = 0.5 * (p_dot_u**2 - p_dot_v**2) / denominator
    f_cross = (p_dot_u * p_dot_v) / denominator
    return f_plus, f_cross



def _cross_from_patterns(f_plus: np.ndarray, f_cross: np.ndarray) -> np.ndarray:
    return np.einsum("ip,jp->ijp", f_plus, f_plus) + np.einsum("ip,jp->ijp", f_cross, f_cross)



def dual_polarization_response(
    background_map: np.ndarray,
    pulsar_dirs: np.ndarray,
    sky_dirs: np.ndarray,
) -> dict[str, np.ndarray]:
    f_plus, f_cross = tensor_antenna_patterns(pulsar_dirs, sky_dirs)
    sky_amplitude = np.sqrt(np.clip(background_map, 0.0, None))[:, None, :]
    return {
        "plus": sky_amplitude * f_plus[None, :, :],
        "cross": sky_amplitude * f_cross[None, :, :],
    }



def project_background_map(
    background_pixel_power: np.ndarray,
    pulsar_dirs: np.ndarray,
    sky_dirs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    f_plus, f_cross = tensor_antenna_patterns(pulsar_dirs, sky_dirs)
    kernel = _cross_from_patterns(f_plus, f_cross)
    # background_pixel_power is already integrated over each sky pixel.
    cross_power = np.einsum("fp,ijp->fij", background_pixel_power, kernel)
    auto_response = np.diagonal(cross_power, axis1=1, axis2=2)
    return auto_response, cross_power



def _foreground_polarization_weights(source: ForegroundSource) -> tuple[float, float]:
    cos_i = source.cos_inclination
    plus = 0.5 * (1.0 + cos_i**2) * math.cos(source.phase0)
    cross = cos_i * math.sin(source.phase0)
    psi = source.polarization_angle
    rotated_plus = plus * math.cos(2.0 * psi) - cross * math.sin(2.0 * psi)
    rotated_cross = plus * math.sin(2.0 * psi) + cross * math.cos(2.0 * psi)
    return rotated_plus, rotated_cross



def project_foreground_catalog(
    catalog: list[ForegroundSource],
    n_frequencies: int,
    pulsar_dirs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    cross_power = np.zeros((n_frequencies, pulsar_dirs.shape[0], pulsar_dirs.shape[0]), dtype=float)
    for source in catalog:
        direction = np.asarray(source.direction_unit_vector, dtype=float)[None, :]
        f_plus, f_cross = tensor_antenna_patterns(pulsar_dirs, direction)
        plus_weight, cross_weight = _foreground_polarization_weights(source)
        signal = source.strain_amplitude * (plus_weight * f_plus[:, 0] + cross_weight * f_cross[:, 0])
        cross_power[source.freq_index] += np.outer(signal, signal)
    auto_response = np.diagonal(cross_power, axis1=1, axis2=2)
    return auto_response, cross_power



def pair_separation_matrix_deg(pulsar_dirs: np.ndarray) -> np.ndarray:
    cosine = np.clip(pulsar_dirs @ pulsar_dirs.T, -1.0, 1.0)
    return np.degrees(np.arccos(cosine))



def hellings_downs_matrix(pulsar_dirs: np.ndarray) -> np.ndarray:
    cosine = np.clip(pulsar_dirs @ pulsar_dirs.T, -1.0, 1.0)
    x = np.clip((1.0 - cosine) / 2.0, 1.0e-12, None)
    hd = 0.5 + 1.5 * x * np.log(x) - 0.25 * x
    np.fill_diagonal(hd, 1.0)
    return hd



def isotropic_hd_diagnostic(pulsar_dirs: np.ndarray, sky_dirs: np.ndarray) -> dict[str, np.ndarray]:
    _, isotropic_cross = project_background_map(np.ones((1, sky_dirs.shape[0]), dtype=float), pulsar_dirs, sky_dirs)
    measured = isotropic_cross[0]
    hd = hellings_downs_matrix(pulsar_dirs)
    mask = ~np.eye(hd.shape[0], dtype=bool)
    numerator = float(np.sum(measured[mask] * hd[mask]))
    denominator = float(np.sum(hd[mask] ** 2))
    amplitude = numerator / max(denominator, 1.0e-30)
    model = amplitude * hd
    residual = measured - model
    corrcoef = np.array(
        [
            float(np.corrcoef(measured[mask], model[mask])[0, 1]) if np.count_nonzero(mask) >= 2 else 1.0,
        ],
        dtype=float,
    )
    rms_fractional_residual = np.array(
        [
            float(
                np.sqrt(np.mean(residual[mask] ** 2))
                / max(np.sqrt(np.mean(model[mask] ** 2)), 1.0e-30)
            )
        ],
        dtype=float,
    )
    return {
        "pair_separation_deg": pair_separation_matrix_deg(pulsar_dirs),
        "measured_isotropic_cross": measured,
        "hellings_downs_model": model,
        "fitted_hd_amplitude": np.array([amplitude], dtype=float),
        "offdiag_correlation": corrcoef,
        "offdiag_rms_fractional_residual": rms_fractional_residual,
    }



def observable_directional_mode_labels() -> list[str]:
    return [
        "dipole_x",
        "dipole_y",
        "dipole_z",
        "quadrupole_xy",
        "quadrupole_yz",
        "quadrupole_zx",
        "quadrupole_x2_minus_y2",
        "quadrupole_z2",
        "dipole_norm",
        "quadrupole_norm",
        "mode_reconstruction_residual_rms",
        "anisotropic_to_hd_rms_ratio",
    ]


def observable_directional_feature_labels() -> list[str]:
    return [
        *observable_directional_mode_labels(),
        "active_rank_fraction",
        "directional_reconstruction_rms",
        "dipole_pair_rms",
        "quadrupole_pair_rms",
        "dipole_to_residual_snr",
        "quadrupole_to_residual_snr",
        "directional_to_residual_snr",
        "dipole_fraction_of_directional_rms",
        "quadrupole_fraction_of_directional_rms",
        "residual_fraction_of_anisotropic_rms",
        "coeff_shape_dipole_x",
        "coeff_shape_dipole_y",
        "coeff_shape_dipole_z",
        "coeff_shape_quadrupole_xy",
        "coeff_shape_quadrupole_yz",
        "coeff_shape_quadrupole_zx",
        "coeff_shape_quadrupole_x2_minus_y2",
        "coeff_shape_quadrupole_z2",
    ]



def _pair_geometry_from_pulsar_dirs(pulsar_dirs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_pulsars = int(pulsar_dirs.shape[0])
    edge_index = np.asarray([(i, j) for i in range(n_pulsars) for j in range(i + 1, n_pulsars)], dtype=int)
    sender = np.asarray(pulsar_dirs[edge_index[:, 0]], dtype=float)
    receiver = np.asarray(pulsar_dirs[edge_index[:, 1]], dtype=float)
    midpoint = sender + receiver
    midpoint_norm = np.linalg.norm(midpoint, axis=1, keepdims=True)
    midpoint_norm = np.where(midpoint_norm > 0.0, midpoint_norm, 1.0)
    midpoint = midpoint / midpoint_norm
    hd_pairs = hellings_downs_matrix(pulsar_dirs)[edge_index[:, 0], edge_index[:, 1]]
    return edge_index, midpoint, hd_pairs


def _observable_directional_mode_design(edge_midpoint_direction: np.ndarray) -> np.ndarray:
    midpoint = np.asarray(edge_midpoint_direction, dtype=float)
    x = midpoint[:, 0]
    y = midpoint[:, 1]
    z = midpoint[:, 2]
    return np.stack(
        [
            x,
            y,
            z,
            x * y,
            y * z,
            z * x,
            x**2 - y**2,
            0.5 * (3.0 * z**2 - 1.0),
        ],
        axis=1,
    )


def _select_observable_directional_columns(design: np.ndarray) -> np.ndarray:
    if design.ndim != 2:
        raise ValueError("Directional-mode design matrix must be two-dimensional.")
    n_columns = int(design.shape[1])
    active = np.zeros(n_columns, dtype=bool)
    current = np.zeros((design.shape[0], 0), dtype=float)
    current_rank = 0
    for column_index in range(n_columns):
        candidate = np.column_stack([current, design[:, column_index]])
        candidate_rank = int(np.linalg.matrix_rank(candidate))
        if candidate_rank > current_rank:
            active[column_index] = True
            current = candidate
            current_rank = candidate_rank
        if current_rank >= design.shape[0]:
            break
    return active



def observable_directional_mode_summary_from_pairs(
    pair_cross_power: np.ndarray,
    hd_template_pairs: np.ndarray,
    edge_midpoint_direction: np.ndarray,
) -> dict[str, np.ndarray | list[str]]:
    pair_values = np.asarray(pair_cross_power, dtype=float)
    squeezed = False
    midpoint = np.asarray(edge_midpoint_direction, dtype=float)
    hd_pairs = np.asarray(hd_template_pairs, dtype=float)
    n_pairs = midpoint.shape[0]

    if pair_values.ndim == 2:
        squeezed = True
        if pair_values.shape[1] == n_pairs:
            pair_values = np.transpose(pair_values, (1, 0))[None, :, :]
        elif pair_values.shape[0] == n_pairs:
            pair_values = pair_values[None, :, :]
        else:
            raise ValueError("2D pair_cross_power must have one axis equal to the pair count.")
    if pair_values.ndim != 3:
        raise ValueError("pair_cross_power must have shape [frequency, pair] or [sample, pair, frequency].")

    if pair_values.shape[1] != n_pairs or pair_values.shape[1] != hd_pairs.shape[0]:
        raise ValueError("Pair geometry and pair cross-power arrays must share the same pair axis length.")

    design = _observable_directional_mode_design(midpoint)
    active_mask = _select_observable_directional_columns(design)
    active_design = design[:, active_mask]
    pinv = np.linalg.pinv(active_design)
    hd_norm = float(np.sum(hd_pairs**2)) + 1.0e-30

    isotropic_amplitude = np.sum(pair_values * hd_pairs[None, :, None], axis=1) / hd_norm
    isotropic_reference = isotropic_amplitude[:, None, :] * hd_pairs[None, :, None]
    anisotropic_excess = pair_values - isotropic_reference

    coeff_active = np.einsum("mp,spf->smf", pinv, anisotropic_excess)
    coeff = np.zeros((pair_values.shape[0], design.shape[1], pair_values.shape[2]), dtype=float)
    coeff[:, active_mask, :] = coeff_active
    reconstruction = np.einsum("pm,smf->spf", active_design, coeff_active)
    residual = anisotropic_excess - reconstruction
    dipole_reconstruction = np.einsum("pm,smf->spf", design[:, 0:3], coeff[:, 0:3, :])
    quadrupole_reconstruction = np.einsum("pm,smf->spf", design[:, 3:8], coeff[:, 3:8, :])

    coeff_per_frequency = np.transpose(coeff, (0, 2, 1))
    dipole_norm = np.linalg.norm(coeff[:, 0:3, :], axis=1)
    quadrupole_norm = np.linalg.norm(coeff[:, 3:8, :], axis=1)
    anisotropic_rms = np.sqrt(np.mean(anisotropic_excess**2, axis=1))
    isotropic_rms = np.sqrt(np.mean(isotropic_reference**2, axis=1))
    residual_rms = np.sqrt(np.mean(residual**2, axis=1))
    reconstruction_rms = np.sqrt(np.mean(reconstruction**2, axis=1))
    dipole_pair_rms = np.sqrt(np.mean(dipole_reconstruction**2, axis=1))
    quadrupole_pair_rms = np.sqrt(np.mean(quadrupole_reconstruction**2, axis=1))
    anisotropic_to_hd_ratio = anisotropic_rms / np.maximum(isotropic_rms, 1.0e-30)
    coeff_norm = np.linalg.norm(coeff, axis=1, keepdims=True)
    coeff_shape = np.transpose(coeff / np.maximum(coeff_norm, 1.0e-30), (0, 2, 1))
    active_rank_fraction = np.full_like(reconstruction_rms, fill_value=float(np.count_nonzero(active_mask)) / float(design.shape[1]))
    dipole_to_residual_snr = dipole_pair_rms / np.maximum(residual_rms, 1.0e-30)
    quadrupole_to_residual_snr = quadrupole_pair_rms / np.maximum(residual_rms, 1.0e-30)
    directional_to_residual_snr = reconstruction_rms / np.maximum(residual_rms, 1.0e-30)
    dipole_fraction = dipole_pair_rms / np.maximum(reconstruction_rms, 1.0e-30)
    quadrupole_fraction = quadrupole_pair_rms / np.maximum(reconstruction_rms, 1.0e-30)
    residual_fraction = residual_rms / np.maximum(anisotropic_rms, 1.0e-30)

    base_features = np.concatenate(
        [
            coeff_per_frequency,
            dipole_norm[..., None],
            quadrupole_norm[..., None],
            residual_rms[..., None],
            anisotropic_to_hd_ratio[..., None],
        ],
        axis=-1,
    )
    augmented_features = np.concatenate(
        [
            active_rank_fraction[..., None],
            reconstruction_rms[..., None],
            dipole_pair_rms[..., None],
            quadrupole_pair_rms[..., None],
            dipole_to_residual_snr[..., None],
            quadrupole_to_residual_snr[..., None],
            directional_to_residual_snr[..., None],
            dipole_fraction[..., None],
            quadrupole_fraction[..., None],
            residual_fraction[..., None],
            coeff_shape,
        ],
        axis=-1,
    )
    summary_features = np.concatenate([base_features, augmented_features], axis=-1)

    result: dict[str, np.ndarray | list[str]] = {
        "mode_labels": observable_directional_mode_labels(),
        "feature_labels": observable_directional_feature_labels(),
        "active_mode_labels": [
            label
            for label, is_active in zip(observable_directional_mode_labels()[:8], active_mask[:8], strict=True)
            if is_active
        ],
        "observable_directional_mode_rank": np.asarray([int(np.count_nonzero(active_mask))], dtype=int),
        "edge_midpoint_direction": midpoint,
        "hd_best_fit_amplitude_per_frequency": isotropic_amplitude,
        "anisotropic_rms_per_frequency": anisotropic_rms,
        "anisotropic_to_hd_rms_ratio_per_frequency": anisotropic_to_hd_ratio,
        "observable_directional_mode_coefficients_per_frequency": coeff_per_frequency,
        "observable_directional_mode_features_per_frequency": summary_features,
        "observable_directional_mode_reconstruction_residual_rms_per_frequency": residual_rms,
        "observable_directional_mode_directional_rms_per_frequency": reconstruction_rms,
        "observable_directional_mode_dipole_pair_rms_per_frequency": dipole_pair_rms,
        "observable_directional_mode_quadrupole_pair_rms_per_frequency": quadrupole_pair_rms,
        "observable_directional_mode_dipole_norm_per_frequency": dipole_norm,
        "observable_directional_mode_quadrupole_norm_per_frequency": quadrupole_norm,
    }
    if squeezed:
        for key, value in list(result.items()):
            if isinstance(value, np.ndarray) and value.ndim >= 1 and key != "edge_midpoint_direction":
                result[key] = value[0]
    return result



def observable_directional_mode_summary(
    cross_power: np.ndarray,
    pulsar_dirs: np.ndarray,
) -> dict[str, np.ndarray | list[str]]:
    edge_index, midpoint, hd_pairs = _pair_geometry_from_pulsar_dirs(pulsar_dirs)
    cross_power_array = np.asarray(cross_power, dtype=float)
    if cross_power_array.ndim == 2 and cross_power_array.shape[0] == pulsar_dirs.shape[0] and cross_power_array.shape[1] == pulsar_dirs.shape[0]:
        pair_cross_power = cross_power_array[edge_index[:, 0], edge_index[:, 1]][None, :]
    else:
        pair_cross_power = cross_power_array[..., edge_index[:, 0], edge_index[:, 1]]
    summary = observable_directional_mode_summary_from_pairs(pair_cross_power, hd_pairs, midpoint)
    summary["edge_index"] = edge_index
    return summary



def _rank_consistency_diagnostics(summary: dict[str, np.ndarray | list[str]]) -> dict[str, np.ndarray]:
    coefficients = np.asarray(summary["observable_directional_mode_coefficients_per_frequency"], dtype=float)
    if coefficients.ndim == 1:
        coefficients = coefficients[None, :]
    rank = int(np.asarray(summary["observable_directional_mode_rank"], dtype=int).reshape(-1)[0])
    active_labels = set(summary["active_mode_labels"])
    inactive_indices = [index for index, label in enumerate(summary["mode_labels"][:8]) if label not in active_labels]
    if inactive_indices:
        inactive_max_abs = np.max(np.abs(coefficients[:, inactive_indices]), axis=1)
    else:
        inactive_max_abs = np.zeros(coefficients.shape[0], dtype=float)
    return {
        "active_mode_count_matches_rank": np.asarray([int(len(active_labels) == rank)], dtype=int),
        "inactive_mode_max_abs_coefficient_per_frequency": np.asarray(inactive_max_abs, dtype=float),
    }


def _directional_mapping_stability_diagnostics(
    summary: dict[str, np.ndarray | list[str]],
    anisotropy_contrast: np.ndarray,
    b_BH: float,
) -> dict[str, np.ndarray]:
    dipole = np.asarray(summary["observable_directional_mode_dipole_norm_per_frequency"], dtype=float)
    quadrupole = np.asarray(summary["observable_directional_mode_quadrupole_norm_per_frequency"], dtype=float)
    total_directional_norm = np.sqrt(dipole**2 + quadrupole**2)
    contrast = np.asarray(anisotropy_contrast, dtype=float)
    response_per_contrast = total_directional_norm / np.maximum(contrast, 1.0e-30)
    response_per_bias = total_directional_norm / max(abs(float(b_BH)), 1.0e-30)
    stability = np.asarray(
        [
            float(np.std(response_per_contrast) / max(np.mean(np.abs(response_per_contrast)), 1.0e-30))
            if response_per_contrast.size > 1
            else 0.0
        ],
        dtype=float,
    )
    return {
        "total_directional_norm_per_frequency": total_directional_norm,
        "directional_response_per_anisotropy_contrast": response_per_contrast,
        "directional_response_per_b_BH": response_per_bias,
        "directional_response_stability_coefficient_of_variation": stability,
    }


def _systematics_separability_diagnostics(
    background_summary: dict[str, np.ndarray | list[str]],
    systematics_summary: dict[str, np.ndarray | list[str]],
) -> dict[str, np.ndarray]:
    background = np.asarray(background_summary["observable_directional_mode_coefficients_per_frequency"], dtype=float)
    systematics = np.asarray(systematics_summary["observable_directional_mode_coefficients_per_frequency"], dtype=float)
    if background.ndim == 1:
        background = background[None, :]
    if systematics.ndim == 1:
        systematics = systematics[None, :]
    background = background[:, :8]
    systematics = systematics[:, :8]
    if systematics.shape[0] == 1 and background.shape[0] > 1:
        systematics = np.repeat(systematics, background.shape[0], axis=0)
    background_flat = background.reshape(background.shape[0], -1)
    systematics_flat = systematics.reshape(systematics.shape[0], -1)
    numerator = np.sum(background_flat * systematics_flat, axis=1)
    denominator = np.linalg.norm(background_flat, axis=1) * np.linalg.norm(systematics_flat, axis=1)
    cosine = numerator / np.maximum(denominator, 1.0e-30)
    return {
        "background_vs_systematics_directional_cosine_similarity_per_frequency": cosine,
        "systematics_to_background_directional_norm_ratio_per_frequency": np.linalg.norm(systematics_flat, axis=1)
        / np.maximum(np.linalg.norm(background_flat, axis=1), 1.0e-30),
    }


def anisotropy_response_diagnostics(
    background_map: np.ndarray,
    background_cross_power: np.ndarray,
    pulsar_dirs: np.ndarray,
    sky_dirs: np.ndarray,
    *,
    b_BH: float = 1.0,
    foreground_cross_power: np.ndarray | None = None,
    total_cross_power: np.ndarray | None = None,
    systematics_cross_power: np.ndarray | None = None,
) -> dict[str, Any]:
    hd = isotropic_hd_diagnostic(pulsar_dirs, sky_dirs)
    background_summary = observable_directional_mode_summary(background_cross_power, pulsar_dirs)

    channel_summaries: dict[str, dict[str, np.ndarray | list[str]]] = {
        "background": background_summary,
    }
    if foreground_cross_power is not None:
        channel_summaries["foreground"] = observable_directional_mode_summary(foreground_cross_power, pulsar_dirs)
    if total_cross_power is not None:
        channel_summaries["total"] = observable_directional_mode_summary(total_cross_power, pulsar_dirs)
    if systematics_cross_power is not None:
        channel_summaries["systematics"] = observable_directional_mode_summary(systematics_cross_power, pulsar_dirs)

    anisotropy_contrast = np.std(background_map, axis=1) / np.maximum(np.mean(background_map, axis=1), 1.0e-30)
    rank_consistency = _rank_consistency_diagnostics(background_summary)
    mapping_stability = _directional_mapping_stability_diagnostics(background_summary, anisotropy_contrast, b_BH)
    systematics_separability = (
        _systematics_separability_diagnostics(background_summary, channel_summaries["systematics"])
        if "systematics" in channel_summaries
        else None
    )
    return {
        "primary_channel": "background",
        "anisotropy_contrast_per_frequency": anisotropy_contrast,
        "hd_best_fit_amplitude_per_frequency": np.asarray(
            background_summary["hd_best_fit_amplitude_per_frequency"],
            dtype=float,
        ),
        "cross_power_residual_to_hd_per_frequency": np.asarray(
            background_summary["anisotropic_to_hd_rms_ratio_per_frequency"],
            dtype=float,
        ),
        "observable_directional_mode_labels": observable_directional_mode_labels(),
        "observable_directional_modes": channel_summaries,
        "rank_consistency": rank_consistency,
        "mapping_stability": mapping_stability,
        "systematics_separability": systematics_separability,
        "hellings_downs": hd,
    }



def summarize_cross_power(
    cross_power: np.ndarray,
    pulsar_names: list[str],
) -> dict[str, np.ndarray | list[str]]:
    pair_labels: list[str] = []
    pair_values: list[np.ndarray] = []
    for i, name_i in enumerate(pulsar_names):
        for j in range(i + 1, len(pulsar_names)):
            pair_labels.append(f"{name_i} x {pulsar_names[j]}")
            pair_values.append(cross_power[:, i, j])
    if pair_values:
        stacked = np.stack(pair_values, axis=1)
    else:
        stacked = np.zeros((cross_power.shape[0], 0), dtype=float)
    return {
        "pair_labels": pair_labels,
        "pair_cross_power": stacked,
    }
