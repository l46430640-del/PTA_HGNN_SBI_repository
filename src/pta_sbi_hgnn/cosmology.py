from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from .config import CosmologyConfig

_C_KM_S = 299792.458
_G_SI = 6.67430e-11
_C_SI = 299792458.0
_MPC_TO_M = 3.085677581491367e22
_M_SUN_KG = 1.98847e30


class CosmologyBackendError(ValueError):
    """Raised when a requested cosmology backend cannot be constructed safely."""


class CosmologyBackend(Protocol):
    def hubble_km_s_mpc(self, redshift: np.ndarray | float) -> np.ndarray:
        ...

    def comoving_distance_mpc(self, redshift: np.ndarray | float) -> np.ndarray:
        ...

    def luminosity_distance_mpc(self, redshift: np.ndarray | float) -> np.ndarray:
        ...

    def differential_comoving_volume_mpc3_per_sr(self, redshift: np.ndarray | float) -> np.ndarray:
        ...

    def growth_factor(self, redshift: np.ndarray | float) -> np.ndarray:
        ...

    def matter_power_spectrum(self, k_mpc: np.ndarray | float, redshift: np.ndarray | float) -> np.ndarray:
        ...



def _as_array(value: np.ndarray | float) -> np.ndarray:
    return np.asarray(value, dtype=float)



def _top_hat_window(x: np.ndarray) -> np.ndarray:
    safe_x = np.where(np.abs(x) < 1.0e-6, 1.0e-6, x)
    result = 3.0 * (np.sin(safe_x) - safe_x * np.cos(safe_x)) / np.power(safe_x, 3.0)
    return np.where(np.abs(x) < 1.0e-3, 1.0 - np.square(x) / 10.0, result)


@dataclass
class FlatLambdaCDMBackend:
    config: CosmologyConfig

    def __post_init__(self) -> None:
        if self.config.backend != "flat_lcdm":
            raise CosmologyBackendError(
                f"FlatLambdaCDMBackend expects backend='flat_lcdm', got {self.config.backend!r}."
            )
        self._omega_lambda = 1.0 - self.config.omega_m
        self._normalization = self._sigma8_normalization()

    @property
    def omega_lambda(self) -> float:
        return self._omega_lambda

    @property
    def h0_km_s_mpc(self) -> float:
        return 100.0 * self.config.h

    def dimensionless_hubble(self, redshift: np.ndarray | float) -> np.ndarray:
        z = _as_array(redshift)
        return np.sqrt(self.config.omega_m * np.power(1.0 + z, 3.0) + self.omega_lambda)

    def hubble_km_s_mpc(self, redshift: np.ndarray | float) -> np.ndarray:
        return self.h0_km_s_mpc * self.dimensionless_hubble(redshift)

    def comoving_distance_mpc(self, redshift: np.ndarray | float) -> np.ndarray:
        z = _as_array(redshift)
        if z.size == 0:
            return z.copy()
        z_max = float(np.max(z))
        if z_max <= 0.0:
            return np.zeros_like(z)
        grid = np.linspace(0.0, z_max, 4096)
        integrand = 1.0 / self.dimensionless_hubble(grid)
        cumulative = np.zeros_like(grid)
        cumulative[1:] = np.cumsum(0.5 * (integrand[1:] + integrand[:-1]) * np.diff(grid))
        return (_C_KM_S / self.h0_km_s_mpc) * np.interp(z, grid, cumulative)

    def luminosity_distance_mpc(self, redshift: np.ndarray | float) -> np.ndarray:
        z = _as_array(redshift)
        return (1.0 + z) * self.comoving_distance_mpc(z)

    def differential_comoving_volume_mpc3_per_sr(self, redshift: np.ndarray | float) -> np.ndarray:
        z = _as_array(redshift)
        chi = self.comoving_distance_mpc(z)
        return (_C_KM_S / self.hubble_km_s_mpc(z)) * np.square(chi)

    def omega_m_z(self, redshift: np.ndarray | float) -> np.ndarray:
        z = _as_array(redshift)
        ez2 = np.square(self.dimensionless_hubble(z))
        return self.config.omega_m * np.power(1.0 + z, 3.0) / ez2

    def omega_lambda_z(self, redshift: np.ndarray | float) -> np.ndarray:
        z = _as_array(redshift)
        ez2 = np.square(self.dimensionless_hubble(z))
        return self.omega_lambda / ez2

    def growth_factor(self, redshift: np.ndarray | float) -> np.ndarray:
        z = _as_array(redshift)
        omega_m_z = self.omega_m_z(z)
        omega_lambda_z = self.omega_lambda_z(z)
        growth_suppression = (
            2.5
            * omega_m_z
            / (
                np.power(omega_m_z, 4.0 / 7.0)
                - omega_lambda_z
                + (1.0 + 0.5 * omega_m_z) * (1.0 + omega_lambda_z / 70.0)
            )
        )
        growth_today = float(
            2.5
            * self.config.omega_m
            / (
                self.config.omega_m ** (4.0 / 7.0)
                - self.omega_lambda
                + (1.0 + 0.5 * self.config.omega_m) * (1.0 + self.omega_lambda / 70.0)
            )
        )
        return growth_suppression / (growth_today * (1.0 + z))

    def _shape_parameter(self) -> float:
        baryon_suppression = math.exp(
            -self.config.omega_b * (1.0 + math.sqrt(2.0 * self.config.h) / max(self.config.omega_m, 1.0e-6))
        )
        return self.config.omega_m * self.config.h * baryon_suppression

    def transfer_function(self, k_mpc: np.ndarray | float) -> np.ndarray:
        k = np.clip(_as_array(k_mpc), 1.0e-5, None)
        gamma_eff = max(self._shape_parameter(), 1.0e-4)
        k_hmpc = k / self.config.h
        q = np.clip(k_hmpc / gamma_eff, 1.0e-8, None)
        numerator = np.log(1.0 + 2.34 * q) / (2.34 * q)
        denominator = np.power(
            1.0 + 3.89 * q + np.square(16.1 * q) + np.power(5.46 * q, 3.0) + np.power(6.71 * q, 4.0),
            0.25,
        )
        return numerator / denominator

    def _unnormalized_linear_power(self, k_mpc: np.ndarray | float) -> np.ndarray:
        k = np.clip(_as_array(k_mpc), 1.0e-5, None)
        transfer = self.transfer_function(k)
        return np.power(k, self.config.n_s) * np.square(transfer)

    def _sigma8_normalization(self) -> float:
        k = np.logspace(-4.0, 2.0, 2048)
        radius_mpc = 8.0 / self.config.h
        window = _top_hat_window(k * radius_mpc)
        integrand = np.square(k) * self._unnormalized_linear_power(k) * np.square(window)
        sigma2 = np.trapz(integrand, k) / (2.0 * math.pi**2)
        if sigma2 <= 0.0 or not np.isfinite(sigma2):
            raise CosmologyBackendError("Failed to normalize the analytic matter power spectrum to sigma8.")
        return self.config.sigma8**2 / sigma2

    def matter_power_spectrum(self, k_mpc: np.ndarray | float, redshift: np.ndarray | float) -> np.ndarray:
        k = np.clip(_as_array(k_mpc), 1.0e-5, None)
        growth = self.growth_factor(redshift)
        return self._normalization * self._unnormalized_linear_power(k) * np.square(growth)

    def single_source_strain(self, chirp_mass_msun: np.ndarray, redshift: np.ndarray, frequency_hz: np.ndarray) -> np.ndarray:
        chirp_mass_detector_kg = chirp_mass_msun * (1.0 + redshift) * _M_SUN_KG
        luminosity_distance_m = np.clip(self.luminosity_distance_mpc(redshift) * _MPC_TO_M, 1.0e-6, None)
        numerator = 2.0 * np.power(_G_SI * chirp_mass_detector_kg, 5.0 / 3.0) * np.power(math.pi * frequency_hz, 2.0 / 3.0)
        denominator = np.power(_C_SI, 4.0) * luminosity_distance_m
        return numerator / denominator



def build_cosmology_backend(config: CosmologyConfig) -> CosmologyBackend:
    if config.backend == "flat_lcdm":
        return FlatLambdaCDMBackend(config)
    raise CosmologyBackendError(
        f"Unsupported cosmology backend {config.backend!r}. Only 'flat_lcdm' is bundled in this stage."
    )
