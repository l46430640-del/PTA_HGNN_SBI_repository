from __future__ import annotations

import math

import numpy as np

from .grid import lonlat_from_unit_vector
from .residuals import single_source_residual_terms
from .types import ForegroundSource, ObservationSchedule, PulsarMetadata, ResidualTimeseries, SkyPixelization



def _sample_direction_within_pixel(
    pixel_vector: np.ndarray,
    pixel_area_sr: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, float, float]:
    pixel_radius = math.sqrt(max(pixel_area_sr, 1.0e-16) / math.pi)
    radial_offset = pixel_radius * math.sqrt(rng.uniform())
    azimuth = rng.uniform(0.0, 2.0 * math.pi)

    reference = np.array([0.0, 0.0, 1.0], dtype=float)
    if abs(float(np.dot(reference, pixel_vector))) > 0.95:
        reference = np.array([1.0, 0.0, 0.0], dtype=float)

    tangent_1 = np.cross(pixel_vector, reference)
    tangent_1 /= np.linalg.norm(tangent_1)
    tangent_2 = np.cross(pixel_vector, tangent_1)
    tangent_2 /= np.linalg.norm(tangent_2)

    perturbed = (
        math.cos(radial_offset) * pixel_vector
        + math.sin(radial_offset) * (math.cos(azimuth) * tangent_1 + math.sin(azimuth) * tangent_2)
    )
    perturbed /= np.linalg.norm(perturbed)
    lon_deg, lat_deg = lonlat_from_unit_vector(perturbed[None, :])
    return perturbed, float(lon_deg[0]), float(lat_deg[0])



def sample_foreground_catalog(
    local_expected: np.ndarray,
    source_power: np.ndarray,
    foreground_mask: np.ndarray,
    sky: SkyPixelization,
    frequencies_hz: np.ndarray,
    rng: np.random.Generator,
) -> list[ForegroundSource]:
    rates = local_expected * foreground_mask
    counts = rng.poisson(rates)
    catalog: list[ForegroundSource] = []
    for index in np.argwhere(counts > 0):
        freq_index, redshift_index, mass_index, pixel_index = map(int, index)
        n_draw = int(counts[freq_index, redshift_index, mass_index, pixel_index])
        strain_amplitude = float(source_power[freq_index, redshift_index, mass_index])
        frequency_hz = float(frequencies_hz[freq_index])
        pixel_vector = sky.sky_dirs[pixel_index]
        for _ in range(n_draw):
            direction_unit_vector, lon_deg, lat_deg = _sample_direction_within_pixel(
                pixel_vector,
                sky.pixel_area_sr,
                rng,
            )
            catalog.append(
                ForegroundSource(
                    freq_index=freq_index,
                    redshift_index=redshift_index,
                    mass_index=mass_index,
                    pixel_index=pixel_index,
                    strain_amplitude=strain_amplitude,
                    frequency_hz=frequency_hz,
                    direction_unit_vector=direction_unit_vector,
                    lon_deg=lon_deg,
                    lat_deg=lat_deg,
                    phase0=float(rng.uniform(0.0, 2.0 * math.pi)),
                    polarization_angle=float(rng.uniform(0.0, math.pi)),
                    cos_inclination=float(rng.uniform(-1.0, 1.0)),
                )
            )
    return catalog



def sample_foreground_residuals(
    catalog: list[ForegroundSource],
    pulsars: list[PulsarMetadata],
    schedules: list[ObservationSchedule],
    *,
    include_pulsar_term: bool = True,
) -> dict[str, object]:
    if len(pulsars) != len(schedules):
        raise ValueError("pulsars and schedules must have matching lengths.")

    earth_timeseries: list[ResidualTimeseries] = []
    pulsar_timeseries: list[ResidualTimeseries] = []
    total_timeseries: list[ResidualTimeseries] = []
    earth_rms: list[float] = []
    pulsar_rms: list[float] = []

    for pulsar, schedule in zip(pulsars, schedules, strict=True):
        earth_total = np.zeros_like(schedule.toa_seconds, dtype=float)
        pulsar_total = np.zeros_like(schedule.toa_seconds, dtype=float)
        for source in catalog:
            earth_component, pulsar_component = single_source_residual_terms(
                source,
                pulsar,
                schedule.toa_seconds,
                include_pulsar_term=include_pulsar_term,
            )
            earth_total += earth_component
            pulsar_total += pulsar_component
        total = earth_total + pulsar_total
        earth_rms.append(float(np.sqrt(np.mean(earth_total**2))) if earth_total.size else 0.0)
        pulsar_rms.append(float(np.sqrt(np.mean(pulsar_total**2))) if pulsar_total.size else 0.0)

        earth_timeseries.append(
            ResidualTimeseries(
                pulsar_name=pulsar.name,
                toa_mjd=schedule.toa_mjd,
                toa_seconds=schedule.toa_seconds,
                residual_seconds=earth_total,
            )
        )
        pulsar_timeseries.append(
            ResidualTimeseries(
                pulsar_name=pulsar.name,
                toa_mjd=schedule.toa_mjd,
                toa_seconds=schedule.toa_seconds,
                residual_seconds=pulsar_total,
            )
        )
        total_timeseries.append(
            ResidualTimeseries(
                pulsar_name=pulsar.name,
                toa_mjd=schedule.toa_mjd,
                toa_seconds=schedule.toa_seconds,
                residual_seconds=total,
            )
        )

    return {
        "earth": earth_timeseries,
        "pulsar": pulsar_timeseries,
        "total": total_timeseries,
        "diagnostics": {
            "catalog_size": np.array([len(catalog)], dtype=int),
            "earth_rms_seconds_per_pulsar": np.asarray(earth_rms, dtype=float),
            "pulsar_rms_seconds_per_pulsar": np.asarray(pulsar_rms, dtype=float),
        },
    }
