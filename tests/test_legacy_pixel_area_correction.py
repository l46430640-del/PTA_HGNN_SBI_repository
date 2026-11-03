from __future__ import annotations

import math

import numpy as np

from pta_sbi_hgnn.hgnn_data_adapter import apply_legacy_pixel_area_correction


def test_legacy_pixel_area_correction_rescales_background_and_rebuilds_totals() -> None:
    shape = (2, 3, 4)
    arrays: dict[str, np.ndarray] = {
        "split_foreground_mean_map": np.zeros((2, 1, 192), dtype=float),
        "background_cross_power": np.full((2, 3, 3), 2.0, dtype=float),
    }
    for suffix in ("prefit", "postfit"):
        arrays[f"gw_background_earth_{suffix}"] = np.full(shape, 1.0)
        arrays[f"gw_background_pulsar_{suffix}"] = np.full(shape, 2.0)
        arrays[f"gw_foreground_earth_{suffix}"] = np.full(shape, 3.0)
        arrays[f"gw_foreground_pulsar_{suffix}"] = np.full(shape, 4.0)
        arrays[f"gw_total_{suffix}"] = np.zeros(shape)
        arrays[f"total_{suffix}"] = np.zeros(shape)
        for component in ("white_noise", "red_noise", "dm_noise", "clock_noise", "ephemeris_noise", "backend_noise"):
            arrays[f"{component}_{suffix}"] = np.full(shape, 0.5)

    metadata = apply_legacy_pixel_area_correction(arrays)
    area = 4.0 * math.pi / 192.0
    residual_scale = 1.0 / math.sqrt(area)
    np.testing.assert_allclose(arrays["background_cross_power"], 2.0 / area)
    np.testing.assert_allclose(arrays["gw_background_earth_postfit"], residual_scale)
    expected_gw = 3.0 * residual_scale + 7.0
    np.testing.assert_allclose(arrays["gw_total_postfit"], expected_gw)
    np.testing.assert_allclose(arrays["total_postfit"], expected_gw + 3.0)
    assert metadata["sky_pixel_count"] == 192
