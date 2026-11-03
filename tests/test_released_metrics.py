import numpy as np
import pytest

from pta_sbi_hgnn import released_metrics as m


def test_rms_changes_only_selected_features():
    node = np.arange(36, dtype=float).reshape(3, 3, 4)
    arrays = {'total_residual_rms_per_pulsar': np.ones((3, 3)),
              'residual_node_features': node, 'untouched': np.ones(3)}
    result = m.fixed_rms_normalization(arrays, 444, 491)
    np.testing.assert_allclose(result['residual_node_features'][..., :2], node[..., :2]*np.sqrt(444/491))
    np.testing.assert_array_equal(result['residual_node_features'][..., 2:], node[..., 2:])
    np.testing.assert_array_equal(arrays['residual_node_features'], node)
    assert result['untouched'] is arrays['untouched']
    with pytest.raises(ValueError):
        m.fixed_rms_normalization(arrays, 0, 491)


def test_project_raw():
    context = {'beta_mean': 2., 'beta_std': .5, 'phi_mean': 100., 'phi_std': 10.,
               'logm_mean': 0., 'logm_std': .1}
    values = np.array([[2.5, 120., .3]])
    np.testing.assert_allclose(m.project_raw(values, context), [[2.5, 1/np.sqrt(2), .181*2+.983*3]])


def test_recovery_rejects_constant_truth():
    with pytest.raises(ValueError):
        m.recovery_metrics(np.ones((5, 3)), np.ones((5, 10, 3)), m.TARGETS)


def test_paired_bootstrap_preserves_equal_estimators():
    truth = np.tile(np.arange(10.)[:, None], (1, 2))
    errors = np.ones_like(truth)
    report = m.paired_nmae_differences(truth, errors, {'same': (0, 1)}, draws=100)
    assert report['same'] == {'difference': 0., 'ci95': [0., 0.]}


def test_condition_number_reference_scaling():
    rng = np.random.default_rng(1)
    truth = rng.normal(size=(12, 3))
    samples = truth[:, None, :] + rng.normal(size=(12, 256, 3))
    scale = np.array([1., 100., .1])
    original = m.metrics(truth, samples, np.ones(3))
    changed = m.metrics(truth*scale, samples*scale, scale)
    for key in ['median_max_abs_correlation', 'median_log10_condition_reference_standardized']:
        np.testing.assert_allclose(original[key], changed[key], atol=1e-12)
