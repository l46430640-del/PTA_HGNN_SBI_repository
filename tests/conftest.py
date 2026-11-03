from __future__ import annotations

import pytest

from pta_sbi_hgnn.config import (
    BackgroundConfig,
    CosmologyConfig,
    FrequencyConfig,
    LSSConfig,
    MassConfig,
    OutputConfig,
    PopulationConfig,
    PrototypeConfig,
    PulsarConfig,
    RedshiftConfig,
    SkyConfig,
    SplitConfig,
)


@pytest.fixture()
def small_config(tmp_path):
    return PrototypeConfig(
        seed=2026,
        cosmology=CosmologyConfig(),
        frequency=FrequencyConfig(min_hz=1.0e-9, max_hz=4.0e-9, n_bins=3),
        redshift=RedshiftConfig(min_z=0.1, max_z=0.8, n_bins=2),
        mass=MassConfig(min_msun=1.0e8, max_msun=2.0e10, n_bins=3),
        sky=SkyConfig(nside=2, use_healpy_if_available=False),
        lss=LSSConfig(
            amplitude=0.5,
            ell_max=6,
            shell_correlation_width=0.8,
            min_k_mpc=2.0e-3,
            max_k_mpc=0.8,
            shot_noise_fraction=0.01,
        ),
        population=PopulationConfig(
            phi_star=40.0,
            epsilon0=0.1,
            M_BH_max=1.0e10,
            beta=2.4,
            gamma=0.8,
            b_BH=1.3,
            chirp_mass_fraction=0.4352752816,
            merger_rate_turnover_z=1.5,
        ),
        split=SplitConfig(foreground_threshold=0.003, effective_source_count_threshold=1.8),
        background=BackgroundConfig(gaussian_fraction=0.0),
        output=OutputConfig(directory=str(tmp_path / "outputs"), filename="result.json"),
        pulsars=[
            PulsarConfig(name="P1", lon_deg=10.0, lat_deg=5.0),
            PulsarConfig(name="P2", lon_deg=120.0, lat_deg=-20.0),
            PulsarConfig(name="P3", lon_deg=250.0, lat_deg=35.0),
        ],
    )
