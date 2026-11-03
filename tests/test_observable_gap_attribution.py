from pta_sbi_hgnn.observable_gap_attribution import classify_gap_attribution


def test_classify_gap_attribution_prefers_toa_mask_realism_gap_when_mask_dominates() -> None:
    result = classify_gap_attribution(
        supportfix_target_coverage_fraction=1.0,
        weighted_supportfix_raw_shift={
            "mean_cadence_days_mean": 0.21,
            "mean_cadence_days_std": 0.18,
            "span_days_mean": 0.15,
            "span_days_std": 0.16,
            "toa_counts_mean": 0.31,
            "toa_counts_std": 0.17,
            "toa_valid_fraction": 0.57,
        },
        weighted_train_unsafe_raw_shift={
            "mean_cadence_days_mean": 0.12,
            "mean_cadence_days_std": 0.11,
            "span_days_mean": 0.10,
            "span_days_std": 0.10,
            "toa_counts_mean": 0.14,
            "toa_counts_std": 0.11,
            "toa_valid_fraction": 0.22,
        },
    )
    assert result["classification"] == "TOA-mask realism gap"


def test_classify_gap_attribution_flags_external_only_when_target_mass_not_covered() -> None:
    result = classify_gap_attribution(
        supportfix_target_coverage_fraction=0.40,
        weighted_supportfix_raw_shift={
            "mean_cadence_days_mean": 0.10,
            "mean_cadence_days_std": 0.10,
            "span_days_mean": 0.10,
            "span_days_std": 0.10,
            "toa_counts_mean": 0.10,
            "toa_counts_std": 0.10,
            "toa_valid_fraction": 0.10,
        },
    )
    assert result["classification"] == "external-only observation regime"
