from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from .io import write_output
from .pipeline import residual_cross_statistic
from .pta_response import observable_directional_mode_summary_from_pairs


def _resolve_dataset_path(dataset_path_or_dir: str | Path, default_filename: str) -> Path:
    candidate = Path(dataset_path_or_dir)
    if candidate.is_dir():
        candidate = candidate / default_filename
    if not candidate.exists():
        raise FileNotFoundError(f"Dataset not found: {candidate}")
    return candidate


def _load_npz_arrays(dataset_path: Path) -> dict[str, np.ndarray]:
    with np.load(dataset_path, allow_pickle=False) as handle:
        return {key: handle[key] for key in handle.files}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def apply_legacy_pixel_area_correction(raw_arrays: dict[str, np.ndarray]) -> dict[str, Any]:
    """Correct residual-v1 arrays produced with a duplicated sky-pixel area."""

    foreground_map = np.asarray(raw_arrays.get("split_foreground_mean_map"))
    if foreground_map.ndim < 2 or foreground_map.shape[-1] <= 0:
        raise KeyError("Legacy pixel-area correction requires split_foreground_mean_map with a sky-pixel axis.")
    n_pix = int(foreground_map.shape[-1])
    pixel_area_sr = 4.0 * math.pi / float(n_pix)
    residual_scale = 1.0 / math.sqrt(pixel_area_sr)

    required_components = (
        "background_cross_power",
        "gw_background_earth_prefit",
        "gw_background_pulsar_prefit",
        "gw_background_earth_postfit",
        "gw_background_pulsar_postfit",
        "gw_foreground_earth_prefit",
        "gw_foreground_pulsar_prefit",
        "gw_foreground_earth_postfit",
        "gw_foreground_pulsar_postfit",
        "gw_total_prefit",
        "gw_total_postfit",
        "total_prefit",
        "total_postfit",
    )
    missing = [name for name in required_components if name not in raw_arrays]
    if missing:
        raise KeyError("Legacy pixel-area correction is missing fields: " + ", ".join(missing))

    raw_arrays["background_cross_power"] /= pixel_area_sr
    for name in (
        "gw_background_earth_prefit",
        "gw_background_pulsar_prefit",
        "gw_background_earth_postfit",
        "gw_background_pulsar_postfit",
    ):
        raw_arrays[name] *= residual_scale

    for suffix in ("prefit", "postfit"):
        gw_total = raw_arrays[f"gw_total_{suffix}"]
        gw_total[...] = raw_arrays[f"gw_background_earth_{suffix}"]
        gw_total += raw_arrays[f"gw_background_pulsar_{suffix}"]
        gw_total += raw_arrays[f"gw_foreground_earth_{suffix}"]
        gw_total += raw_arrays[f"gw_foreground_pulsar_{suffix}"]

        total = raw_arrays[f"total_{suffix}"]
        total[...] = gw_total
        for component in ("white_noise", "red_noise", "dm_noise", "clock_noise", "ephemeris_noise", "backend_noise"):
            total += raw_arrays[f"{component}_{suffix}"]

    return {
        "kind": "legacy_v1",
        "sky_pixel_count": n_pix,
        "pixel_area_sr": pixel_area_sr,
        "background_power_scale": 1.0 / pixel_area_sr,
        "background_residual_amplitude_scale": residual_scale,
        "formula": {
            "background_cross_power": "old / pixel_area_sr",
            "background_residual_components": "old / sqrt(pixel_area_sr)",
            "totals": "recomputed from corrected background plus unchanged foreground and noise",
        },
    }


def _load_dataset_index(index_path: Path | None) -> dict[str, Any] | None:
    if index_path is None or not index_path.exists():
        return None
    with index_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"Dataset index must be a JSON object: {index_path}")
    return payload


def _edge_index(n_nodes: int) -> np.ndarray:
    return np.asarray([(i, j) for i in range(n_nodes) for j in range(i + 1, n_nodes)], dtype=int)


def _pair_view(matrix: np.ndarray, edge_index: np.ndarray) -> np.ndarray:
    return matrix[..., edge_index[:, 0], edge_index[:, 1]]


def _compute_residual_cross_power_pairs(
    residual_values: np.ndarray,
    toa_seconds: np.ndarray,
    toa_valid_mask: np.ndarray,
    edge_index: np.ndarray,
) -> np.ndarray:
    n_samples = int(residual_values.shape[0])
    n_pairs = int(edge_index.shape[0])
    output = np.zeros((n_samples, n_pairs), dtype=float)
    for sample_index in range(n_samples):
        cross_power = residual_cross_statistic(
            residual_values[sample_index],
            toa_seconds[sample_index],
            toa_valid_mask[sample_index],
        )
        output[sample_index] = _pair_view(cross_power, edge_index)
    return output


def _rms(values: np.ndarray, axis: int = -1) -> np.ndarray:
    return np.sqrt(np.mean(np.square(values), axis=axis))


def _safe_ratio(numerator: np.ndarray, denominator: np.ndarray, eps: float = 1.0e-30) -> np.ndarray:
    return numerator / np.maximum(denominator, eps)


def _masked_standard_moments(
    values: np.ndarray,
    valid_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    masked = np.where(valid_mask, values, 0.0)
    counts = np.maximum(np.sum(valid_mask, axis=-1, keepdims=True), 1)
    mean = np.sum(masked, axis=-1, keepdims=True) / counts
    centered = np.where(valid_mask, values - mean, 0.0)
    variance = np.sum(np.square(centered), axis=-1, keepdims=True) / counts
    std = np.sqrt(np.maximum(variance, 1.0e-30))
    z = centered / std
    skewness = np.sum(np.where(valid_mask, z**3, 0.0), axis=-1) / counts[..., 0]
    excess_kurtosis = np.sum(np.where(valid_mask, z**4, 0.0), axis=-1) / counts[..., 0] - 3.0
    return skewness, excess_kurtosis


def _masked_correlation(
    x: np.ndarray,
    y: np.ndarray,
    valid_mask: np.ndarray,
) -> np.ndarray:
    masked_x = np.where(valid_mask, x, 0.0)
    masked_y = np.where(valid_mask, y, 0.0)
    counts = np.maximum(np.sum(valid_mask, axis=-1, keepdims=True), 2)
    mean_x = np.sum(masked_x, axis=-1, keepdims=True) / counts
    mean_y = np.sum(masked_y, axis=-1, keepdims=True) / counts
    centered_x = np.where(valid_mask, x - mean_x, 0.0)
    centered_y = np.where(valid_mask, y - mean_y, 0.0)
    covariance = np.sum(centered_x * centered_y, axis=-1) / counts[..., 0]
    var_x = np.sum(centered_x**2, axis=-1) / counts[..., 0]
    var_y = np.sum(centered_y**2, axis=-1) / counts[..., 0]
    return covariance / np.sqrt(np.maximum(var_x * var_y, 1.0e-30))


def _masked_bandpower_ratio(
    values: np.ndarray,
    sample_times: np.ndarray,
    valid_mask: np.ndarray,
) -> np.ndarray:
    n_samples, n_pulsars, _ = values.shape
    output = np.zeros((n_samples, n_pulsars), dtype=float)
    for sample_index in range(n_samples):
        for pulsar_index in range(n_pulsars):
            mask = valid_mask[sample_index, pulsar_index]
            series = values[sample_index, pulsar_index, mask]
            times = sample_times[sample_index, pulsar_index, mask]
            if series.size < 8:
                continue
            if float(times[-1] - times[0]) <= 0.0:
                continue
            uniform_grid = np.linspace(float(times[0]), float(times[-1]), int(series.size), dtype=float)
            uniform_series = np.interp(uniform_grid, times, series)
            uniform_series = uniform_series - float(np.mean(uniform_series))
            spectrum = np.abs(np.fft.rfft(uniform_series)) ** 2
            if spectrum.size <= 2:
                continue
            usable = spectrum[1:]
            midpoint = max(1, usable.size // 2)
            low_power = float(np.mean(usable[:midpoint]))
            high_power = float(np.mean(usable[midpoint:])) if midpoint < usable.size else low_power
            output[sample_index, pulsar_index] = np.log10((low_power + 1.0e-30) / (high_power + 1.0e-30))
    return output


def _split_low_high_components(series: np.ndarray, n_keep: int) -> tuple[np.ndarray, np.ndarray]:
    spectrum = np.fft.rfft(series)
    filtered = np.zeros_like(spectrum)
    keep = min(max(n_keep, 1), int(spectrum.shape[0]))
    filtered[:keep] = spectrum[:keep]
    low = np.fft.irfft(filtered, n=series.shape[0])
    high = series - low
    return low, high


def _correlation_1d(x: np.ndarray, y: np.ndarray) -> float:
    centered_x = x - float(np.mean(x))
    centered_y = y - float(np.mean(y))
    denom = float(np.sqrt(np.mean(centered_x**2) * np.mean(centered_y**2)))
    if denom <= 0.0:
        return 0.0
    return float(np.mean(centered_x * centered_y) / denom)


def _pair_axis_correlation(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    centered_x = x - np.mean(x, axis=1, keepdims=True)
    centered_y = y - np.mean(y, axis=1, keepdims=True)
    numerator = np.sum(centered_x * centered_y, axis=1)
    denominator = np.sqrt(
        np.maximum(np.sum(centered_x**2, axis=1) * np.sum(centered_y**2, axis=1), 1.0e-30)
    )
    return numerator / denominator


def _compute_common_mode_native_observables(
    raw_arrays: dict[str, np.ndarray],
    *,
    n_grid: int = 64,
    n_low_keep: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    valid_mask = np.asarray(raw_arrays["toa_valid_mask"], dtype=bool)
    toa_seconds = np.asarray(raw_arrays["toa_seconds"], dtype=float)
    total_postfit = np.asarray(raw_arrays["total_postfit"], dtype=float)

    n_samples, n_pulsars, _ = total_postfit.shape
    reference_grid = np.linspace(0.0, 1.0, n_grid, dtype=float)

    native_series = np.zeros((n_samples, n_pulsars, n_grid, 4), dtype=float)
    coherence_summary = np.zeros((n_samples, n_pulsars, 4), dtype=float)

    for sample_index in range(n_samples):
        normalized = np.zeros((n_pulsars, n_grid), dtype=float)
        valid_pulsars = np.zeros((n_pulsars,), dtype=bool)
        low_components = np.zeros((n_pulsars, n_grid), dtype=float)
        high_components = np.zeros((n_pulsars, n_grid), dtype=float)

        for pulsar_index in range(n_pulsars):
            mask = valid_mask[sample_index, pulsar_index]
            if int(np.sum(mask)) < 8:
                continue
            times = toa_seconds[sample_index, pulsar_index, mask]
            series = total_postfit[sample_index, pulsar_index, mask]
            span = float(times[-1] - times[0])
            if span <= 0.0:
                continue

            centered = series - float(np.mean(series))
            scale = float(np.sqrt(np.mean(centered**2)))
            if scale <= 0.0:
                continue
            normalized_times = (times - float(times[0])) / span
            interpolated = np.interp(reference_grid, normalized_times, centered / scale)
            low, high = _split_low_high_components(interpolated, n_keep=n_low_keep)

            normalized[pulsar_index] = interpolated
            low_components[pulsar_index] = low
            high_components[pulsar_index] = high
            valid_pulsars[pulsar_index] = True

        if not np.any(valid_pulsars):
            continue

        common_mode = np.mean(normalized[valid_pulsars], axis=0)
        common_mode_low, _ = _split_low_high_components(common_mode, n_keep=n_low_keep)
        common_rms = float(np.sqrt(np.mean(common_mode**2)))

        for pulsar_index in range(n_pulsars):
            if not valid_pulsars[pulsar_index]:
                continue
            residual = normalized[pulsar_index]
            low = low_components[pulsar_index]
            high = high_components[pulsar_index]
            common_removed = residual - common_mode
            residual_rms = float(np.sqrt(np.mean(residual**2)))
            local_rms = float(np.sqrt(np.mean(common_removed**2)))

            native_series[sample_index, pulsar_index, :, 0] = residual
            native_series[sample_index, pulsar_index, :, 1] = low
            native_series[sample_index, pulsar_index, :, 2] = high
            native_series[sample_index, pulsar_index, :, 3] = common_mode

            coherence_summary[sample_index, pulsar_index, 0] = _correlation_1d(residual, common_mode)
            coherence_summary[sample_index, pulsar_index, 1] = _correlation_1d(low, common_mode_low)
            coherence_summary[sample_index, pulsar_index, 2] = np.log10((common_rms + 1.0e-30) / (local_rms + 1.0e-30))
            coherence_summary[sample_index, pulsar_index, 3] = _correlation_1d(high, common_removed)

    return native_series, coherence_summary


def _compute_angular_pair_features(
    background_cross_power_pairs: np.ndarray,
    hd_template_pairs: np.ndarray,
) -> np.ndarray:
    hd = np.asarray(hd_template_pairs, dtype=float)
    bg = np.asarray(background_cross_power_pairs, dtype=float)
    hd_norm = float(np.sum(hd**2)) + 1.0e-30
    isotropic_amplitude = np.sum(bg * hd[None, :, None], axis=1) / hd_norm
    isotropic_reference = isotropic_amplitude[:, None, :] * hd[None, :, None]
    angular_excess = bg - isotropic_reference
    return np.concatenate([bg, angular_excess], axis=-1)


def _compute_angular_mode_features(
    background_cross_power_pairs: np.ndarray,
    edge_separation_deg: np.ndarray,
) -> np.ndarray:
    bg = np.asarray(background_cross_power_pairs, dtype=float)
    cos_theta = np.cos(np.deg2rad(np.asarray(edge_separation_deg, dtype=float)))
    design = np.stack(
        [
            np.ones_like(cos_theta),
            cos_theta,
            0.5 * (3.0 * cos_theta**2 - 1.0),
        ],
        axis=1,
    )
    pinv = np.linalg.pinv(design)
    coeff = np.einsum("mp,spf->smf", pinv, bg)
    reconstruction = np.einsum("pm,smf->spf", design, coeff)
    residual = bg - reconstruction

    bin_edges = np.asarray([-1.0, -0.33, 0.33, 1.0], dtype=float)
    bin_features = np.zeros((bg.shape[0], bg.shape[2], 3), dtype=float)
    for bin_index in range(3):
        if bin_index == 0:
            mask = (cos_theta >= bin_edges[bin_index]) & (cos_theta <= bin_edges[bin_index + 1])
        else:
            mask = (cos_theta > bin_edges[bin_index]) & (cos_theta <= bin_edges[bin_index + 1])
        if not np.any(mask):
            continue
        bin_features[:, :, bin_index] = np.mean(bg[:, mask, :], axis=1)

    residual_rms = np.sqrt(np.mean(residual**2, axis=1))
    return np.concatenate([np.transpose(coeff, (0, 2, 1)), bin_features, residual_rms[..., None]], axis=-1)


def _compute_edge_midpoint_direction(
    node_directions: np.ndarray,
    edge_index: np.ndarray,
) -> np.ndarray:
    sender = np.asarray(node_directions[edge_index[:, 0]], dtype=float)
    receiver = np.asarray(node_directions[edge_index[:, 1]], dtype=float)
    midpoint = sender + receiver
    norm = np.linalg.norm(midpoint, axis=1, keepdims=True)
    norm = np.where(norm > 0.0, norm, 1.0)
    return midpoint / norm


def _compute_directional_mode_features(
    background_cross_power_pairs: np.ndarray,
    hd_template_pairs: np.ndarray,
    edge_midpoint_direction: np.ndarray,
) -> np.ndarray:
    summary = observable_directional_mode_summary_from_pairs(
        background_cross_power_pairs,
        hd_template_pairs,
        edge_midpoint_direction,
    )
    base_features = np.asarray(summary["observable_directional_mode_features_per_frequency"], dtype=float)
    directional_rms = np.asarray(summary["observable_directional_mode_directional_rms_per_frequency"], dtype=float)
    anisotropic_to_hd = np.asarray(summary["anisotropic_to_hd_rms_ratio_per_frequency"], dtype=float)

    mean_directional_rms = np.mean(directional_rms, axis=1, keepdims=True)
    directional_rms_cv = np.std(directional_rms, axis=1, keepdims=True) / np.maximum(np.abs(mean_directional_rms), 1.0e-30)
    mean_anisotropic_to_hd = np.mean(anisotropic_to_hd, axis=1, keepdims=True)
    anisotropic_to_hd_cv = np.std(anisotropic_to_hd, axis=1, keepdims=True) / np.maximum(np.abs(mean_anisotropic_to_hd), 1.0e-30)
    frequency_coordinate = np.linspace(-1.0, 1.0, directional_rms.shape[1], dtype=float)[None, :]
    directional_trend = np.sum((directional_rms - mean_directional_rms) * frequency_coordinate, axis=1, keepdims=True) / np.maximum(
        np.sum(frequency_coordinate**2),
        1.0e-30,
    )

    stability_features = np.concatenate(
        [
            np.broadcast_to(directional_rms_cv[:, None, :], (directional_rms.shape[0], directional_rms.shape[1], 1)),
            np.broadcast_to(anisotropic_to_hd_cv[:, None, :], (directional_rms.shape[0], directional_rms.shape[1], 1)),
            np.broadcast_to(directional_trend[:, None, :], (directional_rms.shape[0], directional_rms.shape[1], 1)),
        ],
        axis=-1,
    )
    return np.concatenate([base_features, stability_features], axis=-1)


def _foreground_bridge_feature_labels() -> tuple[str, ...]:
    return (
        "log10_foreground_pair_rms",
        "log10_foreground_to_background_pair_rms_ratio",
        "log10_foreground_to_total_pair_rms_ratio",
        "foreground_background_pair_corr",
        "log10_foreground_to_background_directional_residual_rms_ratio",
        "foreground_background_directional_residual_corr",
    )


def _foreground_bridge_physical_summary_labels() -> tuple[str, ...]:
    return (
        "mean_log10_foreground_to_background_pair_rms_ratio",
        "mean_log10_foreground_to_background_directional_residual_rms_ratio",
        "mean_foreground_background_pair_corr",
        "mean_foreground_background_directional_residual_corr",
        "foreground_to_background_pair_rms_ratio_frequency_cv",
        "foreground_to_background_directional_residual_rms_ratio_frequency_cv",
        "foreground_to_background_pair_rms_ratio_frequency_trend",
        "foreground_to_background_directional_residual_rms_ratio_frequency_trend",
    )


def _compute_foreground_bridge_features(
    foreground_cross_power_pairs: np.ndarray,
    background_cross_power_pairs: np.ndarray,
    hd_template_pairs: np.ndarray,
) -> np.ndarray:
    foreground = np.asarray(foreground_cross_power_pairs, dtype=float)
    background = np.asarray(background_cross_power_pairs, dtype=float)
    hd = np.asarray(hd_template_pairs, dtype=float)

    hd_norm = float(np.sum(hd**2)) + 1.0e-30
    background_amplitude = np.sum(background * hd[None, :, None], axis=1) / hd_norm
    background_isotropic = background_amplitude[:, None, :] * hd[None, :, None]
    background_directional_residual = background - background_isotropic
    total_simulated = background + foreground

    foreground_rms = np.sqrt(np.mean(foreground**2, axis=1))
    background_rms = np.sqrt(np.mean(background**2, axis=1))
    total_rms = np.sqrt(np.mean(total_simulated**2, axis=1))
    background_directional_rms = np.sqrt(np.mean(background_directional_residual**2, axis=1))

    features = np.stack(
        [
            np.log10(foreground_rms + 1.0e-30),
            np.log10((foreground_rms + 1.0e-30) / (background_rms + 1.0e-30)),
            np.log10((foreground_rms + 1.0e-30) / (total_rms + 1.0e-30)),
            _pair_axis_correlation(foreground, background),
            np.log10((foreground_rms + 1.0e-30) / (background_directional_rms + 1.0e-30)),
            _pair_axis_correlation(foreground, background_directional_residual),
        ],
        axis=-1,
    )
    return np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)


def _compute_foreground_bridge_physical_summary(
    foreground_bridge_features: np.ndarray,
) -> np.ndarray:
    values = np.asarray(foreground_bridge_features, dtype=float)
    pair_ratio = values[:, :, 1]
    residual_ratio = values[:, :, 4]
    pair_corr = values[:, :, 3]
    residual_corr = values[:, :, 5]
    frequency_coordinate = np.linspace(-1.0, 1.0, values.shape[1], dtype=float)[None, :]

    def _cv(x: np.ndarray) -> np.ndarray:
        mean = np.mean(x, axis=1)
        std = np.std(x, axis=1)
        return std / np.maximum(np.abs(mean), 1.0e-30)

    def _trend(x: np.ndarray) -> np.ndarray:
        centered = x - np.mean(x, axis=1, keepdims=True)
        return np.sum(centered * frequency_coordinate, axis=1) / np.maximum(
            np.sum(frequency_coordinate**2),
            1.0e-30,
        )

    summary = np.stack(
        [
            np.mean(pair_ratio, axis=1),
            np.mean(residual_ratio, axis=1),
            np.mean(pair_corr, axis=1),
            np.mean(residual_corr, axis=1),
            _cv(pair_ratio),
            _cv(residual_ratio),
            _trend(pair_ratio),
            _trend(residual_ratio),
        ],
        axis=1,
    )
    return np.nan_to_num(summary, nan=0.0, posinf=0.0, neginf=0.0)


def _compute_angular_physics_features(
    angular_mode_features: np.ndarray,
    anisotropy_contrast_per_frequency: np.ndarray,
) -> np.ndarray:
    features = np.asarray(angular_mode_features, dtype=float)
    anisotropy = np.asarray(anisotropy_contrast_per_frequency, dtype=float)

    monopole = np.abs(features[:, :, 0])
    dipole_ratio = np.abs(features[:, :, 1]) / (monopole + 1.0e-30)
    quadrupole_ratio = np.abs(features[:, :, 2]) / (monopole + 1.0e-30)
    binned = features[:, :, 3:6]
    bin_contrast = (np.max(binned, axis=-1) - np.min(binned, axis=-1)) / (np.abs(np.mean(binned, axis=-1)) + 1.0e-30)
    residual_fraction = np.abs(features[:, :, 6]) / (monopole + 1.0e-30)

    midpoint = max(1, monopole.shape[1] // 2)
    low = slice(0, midpoint)
    high = slice(midpoint, monopole.shape[1])

    def _band_delta(values: np.ndarray) -> np.ndarray:
        low_mean = np.mean(values[:, low], axis=1)
        high_mean = np.mean(values[:, high], axis=1) if high.stop > high.start else low_mean
        return high_mean - low_mean

    return np.stack(
        [
            np.mean(np.log10(monopole + 1.0e-30), axis=1),
            np.mean(dipole_ratio, axis=1),
            np.mean(quadrupole_ratio, axis=1),
            np.mean(bin_contrast, axis=1),
            np.mean(residual_fraction, axis=1),
            _band_delta(dipole_ratio),
            _band_delta(quadrupole_ratio),
            np.mean(anisotropy, axis=1),
            _band_delta(anisotropy),
        ],
        axis=1,
    )


def _compute_residual_node_features(raw_arrays: dict[str, np.ndarray]) -> np.ndarray:
    valid_mask = np.asarray(raw_arrays["toa_valid_mask"], dtype=bool)
    toa_seconds = np.asarray(raw_arrays["toa_seconds"], dtype=float)
    total_postfit = np.asarray(raw_arrays["total_postfit"], dtype=float)
    zero_component = np.zeros_like(total_postfit, dtype=float)
    gw_total_postfit = np.asarray(raw_arrays.get("gw_total_postfit", zero_component), dtype=float)
    earth_postfit = np.asarray(raw_arrays.get("gw_background_earth_postfit", zero_component), dtype=float) + np.asarray(
        raw_arrays.get("gw_foreground_earth_postfit", zero_component),
        dtype=float,
    )
    pulsar_postfit = np.asarray(
        raw_arrays.get("gw_background_pulsar_postfit", zero_component),
        dtype=float,
    ) + np.asarray(
        raw_arrays.get("gw_foreground_pulsar_postfit", zero_component),
        dtype=float,
    )

    total_rms = _rms(total_postfit)
    gw_rms = _rms(gw_total_postfit)
    earth_rms = _rms(earth_postfit)
    pulsar_rms = _rms(pulsar_postfit)
    gw_fraction = _safe_ratio(gw_rms, total_rms)
    earth_pulsar_ratio = np.log10(np.maximum(_safe_ratio(earth_rms, pulsar_rms), 1.0e-30))
    earth_pulsar_coherence = _masked_correlation(earth_postfit, pulsar_postfit, valid_mask)
    skewness, excess_kurtosis = _masked_standard_moments(total_postfit, valid_mask)
    bandpower_ratio = _masked_bandpower_ratio(total_postfit, toa_seconds, valid_mask)

    observable_native_series, coherence_summary = _compute_common_mode_native_observables(raw_arrays)

    return np.stack(
        [
            total_rms,
            gw_rms,
            gw_fraction,
            earth_pulsar_ratio,
            earth_pulsar_coherence,
            skewness,
            excess_kurtosis,
            bandpower_ratio,
            coherence_summary[..., 0],
            coherence_summary[..., 1],
            coherence_summary[..., 2],
            coherence_summary[..., 3],
        ],
        axis=-1,
    )


def _compute_residual_native_series(
    raw_arrays: dict[str, np.ndarray],
    *,
    n_grid: int = 64,
) -> np.ndarray:
    native_series, _ = _compute_common_mode_native_observables(raw_arrays, n_grid=n_grid)
    return native_series


def _fit_directional_projection(
    amplitudes: np.ndarray,
    node_directions: np.ndarray,
) -> tuple[float, float]:
    values = np.asarray(amplitudes, dtype=float)
    directions = np.asarray(node_directions, dtype=float)
    centered = values - float(np.mean(values))
    if directions.shape[0] < 3 or float(np.sqrt(np.mean(centered**2))) <= 0.0:
        return 0.0, 0.0
    coeff, _, _, _ = np.linalg.lstsq(directions, centered, rcond=None)
    fitted = directions @ coeff
    residual = centered - fitted
    dipole_amplitude = float(np.linalg.norm(coeff))
    residual_rms = float(np.sqrt(np.mean(residual**2)))
    return dipole_amplitude, residual_rms


def _compute_systematics_directional_mode_features(
    raw_arrays: dict[str, np.ndarray],
    edge_index: np.ndarray,
    hd_template_pairs: np.ndarray,
    edge_midpoint_direction: np.ndarray,
) -> np.ndarray:
    total_postfit = np.asarray(raw_arrays["total_postfit"], dtype=float)
    common_mode_pairs = _compute_residual_cross_power_pairs(
        np.asarray(raw_arrays.get("common_mode_noise_postfit", np.zeros_like(total_postfit, dtype=float)), dtype=float),
        np.asarray(raw_arrays["toa_seconds"], dtype=float),
        np.asarray(raw_arrays["toa_valid_mask"], dtype=bool),
        edge_index,
    )
    summary = observable_directional_mode_summary_from_pairs(
        common_mode_pairs[:, :, None],
        hd_template_pairs,
        edge_midpoint_direction,
    )
    return np.asarray(summary["observable_directional_mode_features_per_frequency"], dtype=float)



def _compute_systematics_observable_features(
    raw_arrays: dict[str, np.ndarray],
    systematics_directional_mode_features: np.ndarray,
) -> np.ndarray:
    observable_native_series, coherence_summary = _compute_common_mode_native_observables(raw_arrays)
    mean_cadence_days = np.asarray(raw_arrays["mean_cadence_days"], dtype=float)
    span_days = np.asarray(raw_arrays["span_days"], dtype=float)
    directional = np.asarray(systematics_directional_mode_features, dtype=float)

    common_mode = observable_native_series[:, :, :, 3]
    residual = observable_native_series[:, :, :, 0]
    low_band = observable_native_series[:, :, :, 1]

    common_rms = np.sqrt(np.mean(common_mode**2, axis=-1))
    residual_rms = np.sqrt(np.mean(residual**2, axis=-1))
    low_rms = np.sqrt(np.mean(low_band**2, axis=-1))
    common_fraction = _safe_ratio(common_rms, residual_rms)
    directional_summary = directional[:, 0, :]

    cadence_std = np.std(mean_cadence_days, axis=1)
    cadence_range = np.max(mean_cadence_days, axis=1) - np.min(mean_cadence_days, axis=1)
    span_std = np.std(span_days, axis=1)
    span_range = np.max(span_days, axis=1) - np.min(span_days, axis=1)

    return np.stack(
        [
            np.mean(coherence_summary[..., 0], axis=1),
            np.std(coherence_summary[..., 0], axis=1),
            np.mean(coherence_summary[..., 1], axis=1),
            np.mean(coherence_summary[..., 2], axis=1),
            np.mean(coherence_summary[..., 3], axis=1),
            np.mean(common_fraction, axis=1),
            np.mean(np.log10(low_rms + 1.0e-30), axis=1),
            directional_summary[:, 8],
            directional_summary[:, 9],
            directional_summary[:, 10],
            directional_summary[:, 11],
            cadence_std,
            cadence_range,
            span_std,
            span_range,
        ],
        axis=1,
    )


def adapt_residual_v1_formal_dataset(
    dataset_path_or_dir: str | Path,
    output_dir: str | Path,
    *,
    dataset_index_path: str | Path | None = None,
    output_filename: str = "adapted_benchmark_dataset.npz",
    index_filename: str = "adapted_benchmark_dataset_index.json",
    pixel_area_correction: str = "none",
    data_role: str = "unspecified",
) -> dict[str, Path]:
    dataset_path = _resolve_dataset_path(dataset_path_or_dir, "residual_v1_pilot_dataset.npz")
    raw_arrays = _load_npz_arrays(dataset_path)
    if pixel_area_correction == "legacy_v1":
        correction_metadata = apply_legacy_pixel_area_correction(raw_arrays)
    elif pixel_area_correction == "none":
        correction_metadata = {"kind": "none"}
    else:
        raise ValueError("pixel_area_correction must be 'none' or 'legacy_v1'.")

    required_fields = (
        "sample_ids",
        "sample_notes",
        "core_parameter_names",
        "core_parameters",
        "pulsar_names",
        "pulsar_direction_unit_vector",
        "pulsar_lon_deg",
        "pulsar_lat_deg",
        "hd_template_matrix",
        "pair_separation_deg",
        "toa_seconds",
        "toa_valid_mask",
        "total_postfit",
        "background_cross_power",
        "anisotropy_contrast_per_frequency",
        "split_foreground_total",
        "split_foreground_power_total",
        "split_foreground_fourth_total",
        "split_background_total",
        "split_background_power_total",
        "mean_cadence_days",
        "span_days",
    )
    missing_fields = [field for field in required_fields if field not in raw_arrays]
    if missing_fields:
        raise KeyError(
            "Residual formal dataset is missing fields required by the HGNN benchmark adapter: "
            + ", ".join(missing_fields)
        )

    source_index_path = Path(dataset_index_path) if dataset_index_path is not None else dataset_path.with_name("dataset_index.json")
    dataset_index = _load_dataset_index(source_index_path)

    n_pulsars = int(raw_arrays["pulsar_names"].shape[0])
    edge_index = _edge_index(n_pulsars)
    hd_template_pairs = _pair_view(np.asarray(raw_arrays["hd_template_matrix"], dtype=float), edge_index)
    edge_separation_deg = _pair_view(np.asarray(raw_arrays["pair_separation_deg"], dtype=float), edge_index)
    node_directions = np.asarray(raw_arrays["pulsar_direction_unit_vector"][0], dtype=float)
    node_lon_deg = np.asarray(raw_arrays["pulsar_lon_deg"][0], dtype=float).reshape(n_pulsars, 1)
    node_lat_deg = np.asarray(raw_arrays["pulsar_lat_deg"][0], dtype=float).reshape(n_pulsars, 1)
    node_features = np.concatenate([node_directions, node_lon_deg, node_lat_deg], axis=1)
    edge_midpoint_direction = _compute_edge_midpoint_direction(node_directions, edge_index)

    total_cross_power_pairs = _compute_residual_cross_power_pairs(
        np.asarray(raw_arrays["total_postfit"], dtype=float),
        np.asarray(raw_arrays["toa_seconds"], dtype=float),
        np.asarray(raw_arrays["toa_valid_mask"], dtype=bool),
        edge_index,
    )
    background_cross_power_pairs = _pair_view(np.asarray(raw_arrays["background_cross_power"], dtype=float), edge_index)
    if background_cross_power_pairs.ndim == 3:
        background_cross_power_pairs = np.transpose(background_cross_power_pairs, (0, 2, 1))
    foreground_cross_power_raw = raw_arrays.get("foreground_cross_power")
    if foreground_cross_power_raw is None:
        foreground_cross_power_pairs = np.zeros_like(background_cross_power_pairs, dtype=float)
        foreground_cross_power_available = False
    else:
        foreground_cross_power_pairs = _pair_view(np.asarray(foreground_cross_power_raw, dtype=float), edge_index)
        if foreground_cross_power_pairs.ndim == 3:
            foreground_cross_power_pairs = np.transpose(foreground_cross_power_pairs, (0, 2, 1))
        foreground_cross_power_available = True
    angular_pair_features = _compute_angular_pair_features(background_cross_power_pairs, hd_template_pairs)
    angular_mode_features = _compute_angular_mode_features(background_cross_power_pairs, edge_separation_deg)
    directional_mode_features = _compute_directional_mode_features(
        background_cross_power_pairs,
        hd_template_pairs,
        edge_midpoint_direction,
    )
    foreground_bridge_features = _compute_foreground_bridge_features(
        foreground_cross_power_pairs,
        background_cross_power_pairs,
        hd_template_pairs,
    )
    foreground_bridge_physical_summary = _compute_foreground_bridge_physical_summary(
        foreground_bridge_features,
    )
    angular_physics_features = _compute_angular_physics_features(
        angular_mode_features,
        np.asarray(raw_arrays["anisotropy_contrast_per_frequency"], dtype=float),
    )
    residual_node_features = _compute_residual_node_features(raw_arrays)
    residual_native_series = _compute_residual_native_series(raw_arrays)
    systematics_directional_mode_features = _compute_systematics_directional_mode_features(
        raw_arrays,
        edge_index,
        hd_template_pairs,
        edge_midpoint_direction,
    )
    systematics_observable_features = _compute_systematics_observable_features(
        raw_arrays,
        systematics_directional_mode_features,
    )

    total_residual_rms_per_pulsar = np.sqrt(
        np.mean(
            np.square(np.asarray(raw_arrays["total_postfit"], dtype=float)),
            axis=-1,
        )
    )
    cadence_summary = np.concatenate(
        [
            np.asarray(raw_arrays["mean_cadence_days"], dtype=float),
            np.asarray(raw_arrays["span_days"], dtype=float),
        ],
        axis=1,
    )

    adapted_arrays = {
        "sample_ids": np.asarray(raw_arrays["sample_ids"]),
        "sample_notes": np.asarray(raw_arrays["sample_notes"]),
        "core_parameter_names": np.asarray(raw_arrays["core_parameter_names"]),
        "core_parameters": np.asarray(raw_arrays["core_parameters"], dtype=float),
        "pulsar_names": np.asarray(raw_arrays["pulsar_names"]),
        "node_features": node_features.astype(float),
        "node_directions": node_directions.astype(float),
        "edge_index": edge_index.astype(int),
        "hd_template_pairs": hd_template_pairs.astype(float),
        "edge_separation_deg": edge_separation_deg.astype(float),
        "edge_midpoint_direction": edge_midpoint_direction.astype(float),
        "total_cross_power_pairs": total_cross_power_pairs.astype(float),
        "background_cross_power_pairs": background_cross_power_pairs.astype(float),
        "foreground_cross_power_pairs": foreground_cross_power_pairs.astype(float),
        "foreground_bridge_features": foreground_bridge_features.astype(float),
        "foreground_bridge_feature_labels": np.asarray(_foreground_bridge_feature_labels()),
        "foreground_bridge_physical_summary": foreground_bridge_physical_summary.astype(float),
        "foreground_bridge_physical_summary_labels": np.asarray(_foreground_bridge_physical_summary_labels()),
        "angular_pair_features": angular_pair_features.astype(float),
        "angular_mode_features": angular_mode_features.astype(float),
        "directional_mode_features": directional_mode_features.astype(float),
        "angular_physics_features": angular_physics_features.astype(float),
        "anisotropy_contrast_per_frequency": np.asarray(raw_arrays["anisotropy_contrast_per_frequency"], dtype=float),
        "split_foreground_total": np.asarray(raw_arrays["split_foreground_total"], dtype=float),
        "split_foreground_power_total": np.asarray(raw_arrays["split_foreground_power_total"], dtype=float),
        "split_foreground_fourth_total": np.asarray(raw_arrays["split_foreground_fourth_total"], dtype=float),
        "split_background_total": np.asarray(raw_arrays["split_background_total"], dtype=float),
        "split_background_power_total": np.asarray(raw_arrays["split_background_power_total"], dtype=float),
        "total_residual_rms_per_pulsar": total_residual_rms_per_pulsar.astype(float),
        "cadence_summary": cadence_summary.astype(float),
        "systematics_directional_mode_features": systematics_directional_mode_features.astype(float),
        "systematics_observable_features": systematics_observable_features.astype(float),
        "residual_node_features": residual_node_features.astype(float),
        "residual_native_series": residual_native_series.astype(float),
    }

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    adapted_dataset_path = output_path / output_filename
    np.savez_compressed(adapted_dataset_path, **adapted_arrays)

    index_payload = {
        "dataset_version": "benchmark_residual_v1_formal_adapter_v5",
        "dataset_path": adapted_dataset_path,
        "source_dataset_path": dataset_path,
        "source_dataset_index_path": source_index_path if source_index_path.exists() else None,
        "adapter_kind": "residual_v1_formal",
        "data_role": str(data_role),
        "source_dataset_sha256": _sha256(dataset_path),
        "pixel_area_correction": correction_metadata,
        "foreground_cross_power_available": bool(foreground_cross_power_available),
        "feature_fields": [
            "total_cross_power_pairs",
            "background_cross_power_pairs",
            "foreground_cross_power_pairs",
            "foreground_bridge_features",
            "foreground_bridge_physical_summary",
            "angular_pair_features",
            "angular_mode_features",
            "directional_mode_features",
            "angular_physics_features",
            "hd_template_pairs",
            "edge_separation_deg",
            "edge_midpoint_direction",
            "anisotropy_contrast_per_frequency",
            "split_foreground_power_total",
            "split_background_power_total",
            "split_foreground_fourth_total",
            "total_residual_rms_per_pulsar",
            "cadence_summary",
            "systematics_directional_mode_features",
            "systematics_observable_features",
            "residual_node_features",
            "residual_native_series",
        ],
        "sample_records": dataset_index.get("sample_records", []) if dataset_index is not None else [],
    }
    adapted_index_path = write_output(index_payload, str(output_path), index_filename)
    return {
        "dataset_path": adapted_dataset_path,
        "dataset_index_path": adapted_index_path,
    }
