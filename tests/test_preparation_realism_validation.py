from pta_sbi_hgnn.preparation_realism_validation import evaluate_preparation_realism_gate


def test_preparation_realism_gate_passes_only_when_all_requirements_hold() -> None:
    result = evaluate_preparation_realism_gate(
        candidate_toa_valid_wasserstein=0.40,
        candidate_toa_counts_wasserstein=0.20,
        reference_toa_valid_wasserstein=0.57,
        reference_toa_counts_wasserstein=0.29,
        target_coverage_fraction=1.0,
        truth_drift_overall_small=True,
    )
    assert result["overall_pass"] is True


def test_preparation_realism_gate_fails_when_toa_valid_fraction_does_not_improve() -> None:
    result = evaluate_preparation_realism_gate(
        candidate_toa_valid_wasserstein=0.60,
        candidate_toa_counts_wasserstein=0.20,
        reference_toa_valid_wasserstein=0.57,
        reference_toa_counts_wasserstein=0.29,
        target_coverage_fraction=1.0,
        truth_drift_overall_small=True,
    )
    assert result["overall_pass"] is False
    assert result["checks"]["toa_valid_fraction_improved"] is False
