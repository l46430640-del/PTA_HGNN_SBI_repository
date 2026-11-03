from __future__ import annotations

import math

import numpy as np

from .config import PrototypeConfig
from .types import Grids, SkyPixelization


def unit_vector_from_lonlat(lon_deg: np.ndarray, lat_deg: np.ndarray) -> np.ndarray:
    lon = np.radians(lon_deg)
    lat = np.radians(lat_deg)
    cos_lat = np.cos(lat)
    x = cos_lat * np.cos(lon)
    y = cos_lat * np.sin(lon)
    z = np.sin(lat)
    return np.stack([x, y, z], axis=-1)


def lonlat_from_unit_vector(vectors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    normalized = vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)
    lon_deg = (np.degrees(np.arctan2(normalized[..., 1], normalized[..., 0])) + 360.0) % 360.0
    lat_deg = np.degrees(np.arcsin(np.clip(normalized[..., 2], -1.0, 1.0)))
    return lon_deg, lat_deg



def _geometric_bin_edges(centers: np.ndarray) -> np.ndarray:
    if centers.size == 1:
        ratio = math.sqrt(2.0)
        return np.array([centers[0] / ratio, centers[0] * ratio], dtype=float)
    log_centers = np.log(centers)
    edges = np.empty(centers.size + 1, dtype=float)
    edges[1:-1] = np.exp(0.5 * (log_centers[:-1] + log_centers[1:]))
    edges[0] = np.exp(log_centers[0] - 0.5 * (log_centers[1] - log_centers[0]))
    edges[-1] = np.exp(log_centers[-1] + 0.5 * (log_centers[-1] - log_centers[-2]))
    return edges



def _linear_bin_edges(centers: np.ndarray) -> np.ndarray:
    if centers.size == 1:
        half_width = 0.5 * max(abs(centers[0]), 1.0)
        return np.array([centers[0] - half_width, centers[0] + half_width], dtype=float)
    edges = np.empty(centers.size + 1, dtype=float)
    edges[1:-1] = 0.5 * (centers[:-1] + centers[1:])
    edges[0] = centers[0] - 0.5 * (centers[1] - centers[0])
    edges[-1] = centers[-1] + 0.5 * (centers[-1] - centers[-2])
    return edges



def build_frequency_grid(config: PrototypeConfig) -> np.ndarray:
    return np.geomspace(
        config.frequency.min_hz,
        config.frequency.max_hz,
        config.frequency.n_bins,
    )



def build_redshift_grid(config: PrototypeConfig) -> np.ndarray:
    return np.linspace(
        config.redshift.min_z,
        config.redshift.max_z,
        config.redshift.n_bins,
    )



def build_mass_grid(config: PrototypeConfig) -> np.ndarray:
    return np.geomspace(
        config.mass.min_msun,
        config.mass.max_msun,
        config.mass.n_bins,
    )



def _build_fallback_sky(nside: int) -> SkyPixelization:
    n_lon = 4 * nside
    n_lat = 3 * nside
    lon_centers = (np.arange(n_lon) + 0.5) * (360.0 / n_lon)
    mu_centers = np.linspace(-1.0 + 1.0 / n_lat, 1.0 - 1.0 / n_lat, n_lat)
    lat_centers = np.degrees(np.arcsin(mu_centers))
    lon_grid, lat_grid = np.meshgrid(lon_centers, lat_centers)
    lon_flat = lon_grid.ravel()
    lat_flat = lat_grid.ravel()
    sky_dirs = unit_vector_from_lonlat(lon_flat, lat_flat)
    n_pix = lon_flat.size
    return SkyPixelization(
        pixel_indices=np.arange(n_pix, dtype=int),
        sky_dirs=sky_dirs,
        lon_deg=lon_flat,
        lat_deg=lat_flat,
        pixel_area_sr=4.0 * math.pi / float(n_pix),
        scheme="fallback_healpix_style",
    )



def build_sky_grid(config: PrototypeConfig) -> SkyPixelization:
    healpy_error: Exception | None = None
    if config.sky.use_healpy_if_available:
        try:
            import healpy as hp  # type: ignore

            n_pix = hp.nside2npix(config.sky.nside)
            pixel_indices = np.arange(n_pix, dtype=int)
            theta, phi = hp.pix2ang(config.sky.nside, pixel_indices)
            lon_deg = np.degrees(phi)
            lat_deg = 90.0 - np.degrees(theta)
            sky_dirs = unit_vector_from_lonlat(lon_deg, lat_deg)
            return SkyPixelization(
                pixel_indices=pixel_indices,
                sky_dirs=sky_dirs,
                lon_deg=lon_deg,
                lat_deg=lat_deg,
                pixel_area_sr=4.0 * math.pi / float(n_pix),
                scheme="healpy",
            )
        except Exception as exc:
            healpy_error = exc
    if config.sky.require_healpy:
        detail = "healpy import or HEALPix grid construction failed"
        if healpy_error is not None:
            detail = f"{detail}: {healpy_error}"
        raise RuntimeError(
            f"A manuscript-grade sky grid requires healpy, but {detail}. "
            "Run this step in the configured WSL environment."
        )
    return _build_fallback_sky(config.sky.nside)



def build_grids(config: PrototypeConfig) -> Grids:
    frequencies_hz = build_frequency_grid(config)
    redshifts = build_redshift_grid(config)
    masses_msun = build_mass_grid(config)

    frequency_edges = _geometric_bin_edges(frequencies_hz)
    redshift_edges = _linear_bin_edges(redshifts)
    redshift_edges = np.clip(redshift_edges, 0.0, None)
    mass_edges = _geometric_bin_edges(masses_msun)

    return Grids(
        frequencies_hz=frequencies_hz,
        redshifts=redshifts,
        masses_msun=masses_msun,
        sky=build_sky_grid(config),
        frequency_bin_widths_hz=np.diff(frequency_edges),
        frequency_bin_log_widths=np.log(frequency_edges[1:] / frequency_edges[:-1]),
        redshift_bin_widths=np.diff(redshift_edges),
        mass_bin_widths_msun=np.diff(mass_edges),
    )
