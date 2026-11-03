from __future__ import annotations

import numpy as np



def apply_lss_modulation(
    expected_iso: np.ndarray,
    lss_delta: np.ndarray,
    b_BH: float,
) -> np.ndarray:
    expected = np.asarray(expected_iso, dtype=float)
    delta = np.asarray(lss_delta, dtype=float)
    if expected.ndim != 3:
        raise ValueError("expected_iso must have shape [frequency, redshift, mass].")
    if delta.ndim != 2:
        raise ValueError("lss_delta must have shape [redshift, sky].")
    if expected.shape[1] != delta.shape[0]:
        raise ValueError("expected_iso redshift axis must match lss_delta shell axis.")

    log_modulation = float(b_BH) * delta[None, :, None, :]
    shell_normalizer = np.mean(np.exp(log_modulation), axis=-1, keepdims=True)
    modulation = np.exp(log_modulation) / np.maximum(shell_normalizer, 1.0e-30)
    return expected[:, :, :, None] * modulation



def summarize_lss_modulation(
    expected_iso: np.ndarray,
    local_expected: np.ndarray,
    lss_delta: np.ndarray,
    b_BH: float,
) -> dict[str, np.ndarray]:
    expected = np.asarray(expected_iso, dtype=float)
    local = np.asarray(local_expected, dtype=float)
    delta = np.asarray(lss_delta, dtype=float)
    modulation = local / np.maximum(expected[:, :, :, None], 1.0e-30)
    sky_mean = np.mean(modulation, axis=-1)
    shell_rms = np.sqrt(np.mean(np.square(delta), axis=-1))

    return {
        "bias_parameter_b_BH": np.asarray([float(b_BH)], dtype=float),
        "mapping_min": np.asarray([float(np.min(modulation))], dtype=float),
        "mapping_max": np.asarray([float(np.max(modulation))], dtype=float),
        "mapping_mean": np.asarray([float(np.mean(modulation))], dtype=float),
        "mapping_std": np.asarray([float(np.std(modulation))], dtype=float),
        "sky_mean_preservation_error_max": np.asarray([float(np.max(np.abs(sky_mean - 1.0)))], dtype=float),
        "shell_rms_delta": shell_rms,
        "shell_mean_log_mapping_std": np.std(np.log(np.maximum(modulation, 1.0e-30)), axis=(0, 2, 3)),
    }