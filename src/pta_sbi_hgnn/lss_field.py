from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from .config import PrototypeConfig
from .cosmology import CosmologyBackend, build_cosmology_backend
from .types import Grids, LSSField


@lru_cache(maxsize=None)
def _double_factorial(n: int) -> float:
    if n <= 0:
        return 1.0
    value = 1.0
    for k in range(n, 0, -2):
        value *= k
    return value



def _associated_legendre(ell_max: int, x: np.ndarray) -> dict[tuple[int, int], np.ndarray]:
    values: dict[tuple[int, int], np.ndarray] = {}
    clipped = np.clip(x, -1.0, 1.0)
    one_minus_x2 = np.clip(1.0 - clipped**2, 0.0, None)

    for m in range(ell_max + 1):
        p_mm = ((-1) ** m) * _double_factorial(2 * m - 1) * np.power(one_minus_x2, 0.5 * m)
        values[(m, m)] = p_mm
        if m == ell_max:
            continue
        p_m1m = clipped * (2 * m + 1) * p_mm
        values[(m + 1, m)] = p_m1m
        p_lm_minus2 = p_mm
        p_lm_minus1 = p_m1m
        for ell in range(m + 2, ell_max + 1):
            p_lm = (
                (2 * ell - 1) * clipped * p_lm_minus1 - (ell + m - 1) * p_lm_minus2
            ) / (ell - m)
            values[(ell, m)] = p_lm
            p_lm_minus2 = p_lm_minus1
            p_lm_minus1 = p_lm
    return values



def _real_spherical_harmonic_basis(sky_dirs: np.ndarray, ell_max: int) -> tuple[np.ndarray, list[tuple[int, int, str]]]:
    x = np.clip(sky_dirs[:, 0], -1.0, 1.0)
    y = np.clip(sky_dirs[:, 1], -1.0, 1.0)
    z = np.clip(sky_dirs[:, 2], -1.0, 1.0)
    phi = np.arctan2(y, x)
    legendre = _associated_legendre(ell_max, z)

    basis_columns: list[np.ndarray] = []
    metadata: list[tuple[int, int, str]] = []
    for ell in range(1, ell_max + 1):
        for m in range(0, ell + 1):
            prefactor = math.sqrt(
                ((2 * ell + 1) / (4.0 * math.pi))
                * math.factorial(ell - m)
                / math.factorial(ell + m)
            )
            p_lm = legendre[(ell, m)]
            if m == 0:
                basis_columns.append(prefactor * p_lm)
                metadata.append((ell, 0, "m0"))
                continue
            cosine = math.sqrt(2.0) * prefactor * p_lm * np.cos(m * phi)
            sine = math.sqrt(2.0) * prefactor * p_lm * np.sin(m * phi)
            basis_columns.append(cosine)
            metadata.append((ell, m, "cos"))
            basis_columns.append(sine)
            metadata.append((ell, m, "sin"))
    basis = np.stack(basis_columns, axis=1)
    return basis, metadata



def _shell_comoving_widths(grids: Grids, cosmology: CosmologyBackend) -> np.ndarray:
    hubble = cosmology.hubble_km_s_mpc(grids.redshifts)
    dchi_dz = 299792.458 / np.maximum(hubble, 1.0e-12)
    return dchi_dz * grids.redshift_bin_widths



def _variance_from_cl(cl_values: np.ndarray) -> np.ndarray:
    ell = np.arange(cl_values.shape[-1], dtype=float)
    return np.sum((2.0 * ell[None, :] + 1.0) * cl_values, axis=1) / (4.0 * math.pi)



def _shell_correlation_matrix(
    shell_centers_mpc: np.ndarray,
    shell_widths_mpc: np.ndarray,
    correlation_width: float,
) -> np.ndarray:
    delta_chi = shell_centers_mpc[:, None] - shell_centers_mpc[None, :]
    width_scale = 0.5 * (shell_widths_mpc[:, None] + shell_widths_mpc[None, :])
    sigma = np.maximum(correlation_width * width_scale, 1.0e-6)
    overlap = np.exp(-0.5 * np.square(delta_chi / sigma))
    width_match = np.sqrt(
        np.minimum(shell_widths_mpc[:, None], shell_widths_mpc[None, :])
        / np.maximum(shell_widths_mpc[:, None], shell_widths_mpc[None, :])
    )
    matrix = overlap * width_match
    np.fill_diagonal(matrix, 1.0)
    return matrix



def _analytic_angular_power(
    config: PrototypeConfig,
    grids: Grids,
    cosmology: CosmologyBackend,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ell = np.arange(config.lss.ell_max + 1, dtype=float)
    redshifts = grids.redshifts
    chi = np.clip(cosmology.comoving_distance_mpc(redshifts), 1.0, None)
    shell_widths = np.clip(_shell_comoving_widths(grids, cosmology), 1.0, None)
    growth = cosmology.growth_factor(redshifts)

    cl_raw = np.zeros((redshifts.size, ell.size), dtype=float)
    for shell_index, (z_shell, chi_shell, width_shell) in enumerate(zip(redshifts, chi, shell_widths, strict=True)):
        ell_nonzero = ell[1:]
        k_shell = np.clip((ell_nonzero + 0.5) / chi_shell, config.lss.min_k_mpc, config.lss.max_k_mpc)
        power_3d = cosmology.matter_power_spectrum(k_shell, z_shell)
        window_damping = np.exp(-0.5 * np.square((ell_nonzero + 0.5) * width_shell / chi_shell / math.pi))
        cl_raw[shell_index, 1:] = power_3d * window_damping / (chi_shell**2 * width_shell)

    target_rms = config.lss.amplitude * growth
    target_variance = np.square(target_rms)
    raw_variance = np.maximum(_variance_from_cl(cl_raw), 1.0e-30)
    scaling = target_variance / raw_variance
    cl_model = cl_raw * scaling[:, None]

    white_noise = np.zeros_like(cl_model)
    if config.lss.shot_noise_fraction > 0.0:
        white_noise[:, 1:] = (
            config.lss.shot_noise_fraction * target_variance[:, None] / max(config.lss.ell_max, 1)
        )
        cl_model += white_noise

    shell_corr = _shell_correlation_matrix(chi, shell_widths, config.lss.shell_correlation_width)
    cl_cross = np.zeros((redshifts.size, redshifts.size, ell.size), dtype=float)
    for ell_index in range(1, ell.size):
        cl_cross[:, :, ell_index] = (
            np.sqrt(cl_model[:, ell_index][:, None] * cl_model[:, ell_index][None, :]) * shell_corr
        )

    return cl_model, cl_cross, shell_corr, shell_widths



def _sample_correlated_coefficients(
    cl_cross_model: np.ndarray,
    metadata: list[tuple[int, int, str]],
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    n_shells = cl_cross_model.shape[0]
    ell_max = cl_cross_model.shape[-1] - 1
    coefficients = np.zeros((n_shells, len(metadata)), dtype=float)
    realized_cl = np.zeros((n_shells, ell_max + 1), dtype=float)
    counts_per_ell = np.zeros(ell_max + 1, dtype=int)

    for mode_index, (ell, _m, _kind) in enumerate(metadata):
        covariance = cl_cross_model[:, :, ell]
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        eigenvalues = np.clip(eigenvalues, 0.0, None)
        transform = eigenvectors @ np.diag(np.sqrt(eigenvalues))
        draw = transform @ rng.normal(size=n_shells)
        coefficients[:, mode_index] = draw
        realized_cl[:, ell] += draw**2
        counts_per_ell[ell] += 1

    for ell in range(1, ell_max + 1):
        if counts_per_ell[ell] > 0:
            realized_cl[:, ell] /= float(counts_per_ell[ell])
    return coefficients, realized_cl



def _total_cl_from_coefficients(
    coefficients: np.ndarray,
    metadata: list[tuple[int, int, str]],
    weights: np.ndarray,
    ell_max: int,
) -> np.ndarray:
    total_coefficients = weights @ coefficients
    total_cl = np.zeros(ell_max + 1, dtype=float)
    counts = np.zeros(ell_max + 1, dtype=int)
    for coeff, (ell, _m, _kind) in zip(total_coefficients, metadata, strict=True):
        total_cl[ell] += coeff**2
        counts[ell] += 1
    mask = counts > 0
    total_cl[mask] /= counts[mask]
    return total_cl



def generate_lss_field(
    config: PrototypeConfig,
    grids: Grids,
    rng: np.random.Generator,
    cosmology: CosmologyBackend | None = None,
) -> LSSField:
    backend = cosmology or build_cosmology_backend(config.cosmology)
    basis, metadata = _real_spherical_harmonic_basis(grids.sky.sky_dirs, config.lss.ell_max)
    cl_model, cl_cross_model, shell_correlation, shell_widths_mpc = _analytic_angular_power(config, grids, backend)
    coefficients, realized_cl = _sample_correlated_coefficients(cl_cross_model, metadata, rng)

    field = coefficients @ basis.T
    field -= np.mean(field, axis=1, keepdims=True)

    target_rms = config.lss.amplitude * backend.growth_factor(grids.redshifts)
    shell_rms = np.sqrt(np.mean(field**2, axis=1))
    scaling = np.divide(target_rms, np.maximum(shell_rms, 1.0e-30))
    field *= scaling[:, None]
    realized_cl *= np.square(scaling)[:, None]

    shell_weights = shell_widths_mpc * backend.growth_factor(grids.redshifts)
    shell_weights /= np.sum(shell_weights)
    total_delta = np.sum(shell_weights[:, None] * field, axis=0)

    total_cl_model = np.einsum("i,j,ijl->l", shell_weights, shell_weights, cl_cross_model)
    total_realized_cl = _total_cl_from_coefficients(
        coefficients * scaling[:, None],
        metadata,
        shell_weights,
        config.lss.ell_max,
    )

    realized_shell_correlation = np.corrcoef(field)
    if field.shape[0] == 1:
        realized_shell_correlation = np.ones((1, 1), dtype=float)

    diagnostics = {
        "target_shell_rms": target_rms,
        "shell_rms": np.sqrt(np.mean(field**2, axis=1)),
        "shell_mean": np.mean(field, axis=1),
        "shell_chi_mpc": backend.comoving_distance_mpc(grids.redshifts),
        "shell_growth_factor": backend.growth_factor(grids.redshifts),
        "shell_cl_l1": cl_model[:, 1],
        "total_cl_model": total_cl_model,
        "total_realized_cl": total_realized_cl,
        "model_shell_correlation": shell_correlation,
        "realized_shell_correlation": realized_shell_correlation,
        "map_mean_total": np.array([float(np.mean(total_delta))]),
        "map_std_total": np.array([float(np.std(total_delta))]),
        "map_min_total": np.array([float(np.min(total_delta))]),
        "map_max_total": np.array([float(np.max(total_delta))]),
    }
    return LSSField(
        delta=field,
        total_delta=total_delta,
        shell_redshifts=grids.redshifts.copy(),
        shell_comoving_widths_mpc=shell_widths_mpc,
        cl_model=cl_model,
        cl_cross_model=cl_cross_model,
        realized_cl=realized_cl,
        shell_correlation_matrix=shell_correlation,
        diagnostics=diagnostics,
    )
