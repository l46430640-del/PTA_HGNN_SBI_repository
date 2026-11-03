from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .parameter_response_figure import (
    DEFAULT_EXT_DATASET_PATH,
    MASS_PIVOT_MSUN,
    M_EFF_LOGM_WEIGHT,
    M_EFF_PHI_WEIGHT,
    load_m_eff_context,
)


PHI_EFF_PHI_WEIGHT = 1.0 / np.sqrt(2.0)
PHI_EFF_BETA_WEIGHT = -1.0 / np.sqrt(2.0)


@dataclass(frozen=True)
class EffectiveTargetContext:
    beta_mean: float
    beta_std: float
    phi_mean: float
    phi_std: float
    logm_mean: float
    logm_std: float


def load_effective_target_context(dataset_path: Path = DEFAULT_EXT_DATASET_PATH) -> EffectiveTargetContext:
    with np.load(dataset_path, allow_pickle=False) as handle:
        names = [str(item) for item in handle["core_parameter_names"].tolist()]
        values = np.asarray(handle["core_parameters"], dtype=float)
    lookup = {name: index for index, name in enumerate(names)}
    beta = values[:, lookup["beta"]]
    phi = values[:, lookup["phi_star"]]
    logm = np.log10(np.clip(values[:, lookup["M_BH_max"]] / MASS_PIVOT_MSUN, 1.0e-30, None))
    return EffectiveTargetContext(
        beta_mean=float(np.mean(beta)),
        beta_std=max(float(np.std(beta)), 1.0e-12),
        phi_mean=float(np.mean(phi)),
        phi_std=max(float(np.std(phi)), 1.0e-12),
        logm_mean=float(np.mean(logm)),
        logm_std=max(float(np.std(logm)), 1.0e-12),
    )


def phi_eff_from_beta_phi(
    beta: np.ndarray | float,
    phi_star: np.ndarray | float,
    *,
    context: EffectiveTargetContext,
) -> np.ndarray:
    beta_arr = np.asarray(beta, dtype=float)
    phi_arr = np.asarray(phi_star, dtype=float)
    z_beta = (beta_arr - context.beta_mean) / context.beta_std
    z_phi = (phi_arr - context.phi_mean) / context.phi_std
    return PHI_EFF_PHI_WEIGHT * z_phi + PHI_EFF_BETA_WEIGHT * z_beta


def m_eff_from_phi_logm(
    phi_star: np.ndarray | float,
    log10_mbh_over_pivot: np.ndarray | float,
    *,
    context: EffectiveTargetContext,
) -> np.ndarray:
    phi_arr = np.asarray(phi_star, dtype=float)
    logm_arr = np.asarray(log10_mbh_over_pivot, dtype=float)
    z_phi = (phi_arr - context.phi_mean) / context.phi_std
    z_logm = (logm_arr - context.logm_mean) / context.logm_std
    return M_EFF_PHI_WEIGHT * z_phi + M_EFF_LOGM_WEIGHT * z_logm


def derive_logm_from_phi_m_eff(
    phi_star: np.ndarray | float,
    m_eff: np.ndarray | float,
    *,
    context: EffectiveTargetContext,
) -> np.ndarray:
    phi_arr = np.asarray(phi_star, dtype=float)
    m_eff_arr = np.asarray(m_eff, dtype=float)
    z_phi = (phi_arr - context.phi_mean) / context.phi_std
    z_logm = (m_eff_arr - M_EFF_PHI_WEIGHT * z_phi) / M_EFF_LOGM_WEIGHT
    return context.logm_mean + context.logm_std * z_logm


def transform_reduced_targets(
    target_matrix: np.ndarray,
    *,
    context: EffectiveTargetContext,
) -> np.ndarray:
    values = np.asarray(target_matrix, dtype=float)
    if values.ndim != 2 or values.shape[1] != 3:
        raise ValueError("Expected reduced target matrix with columns [beta, phi_star, m_eff].")
    beta = values[:, 0]
    phi_star = values[:, 1]
    m_eff = values[:, 2]
    phi_eff = phi_eff_from_beta_phi(beta, phi_star, context=context)
    return np.column_stack([beta, phi_eff, m_eff])


def target_display_name(name: str) -> str:
    mapping = {
        "beta": r"$\beta$",
        "phi_eff": r"$\phi_{\rm eff}$",
        "m_eff": r"$m_{\rm eff}$",
        "phi_star": r"$\phi_\star$",
    }
    return mapping.get(name, name)


def phi_eff_definition() -> str:
    beta_term = f"{PHI_EFF_BETA_WEIGHT:+.3f}"
    return f"phi_eff = {PHI_EFF_PHI_WEIGHT:.3f} * z(phi_star) {beta_term} * z(beta)"


def m_eff_definition() -> str:
    return f"m_eff = {M_EFF_PHI_WEIGHT:.3f} * z(phi_star) + {M_EFF_LOGM_WEIGHT:.3f} * z(log10(M_BH_max / 1e10 M_sun))"


def m_eff_context_from_effective(context: EffectiveTargetContext):
    return load_m_eff_context()
