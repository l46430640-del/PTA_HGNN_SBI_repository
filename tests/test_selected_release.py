import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from verify_selected import BASE, SETTINGS, arrays, check_design, check_physical_responses, read
from pta_sbi_hgnn import released_selection as s


def test_design_and_shared_ensemble_scope():
    data = check_design()
    config = read(BASE / 'analysis_config.json')
    assert len(data['sample_ids']) == 256
    assert config['same_ensemble_selection_and_assessment']
    assert not config['models_retrained']
    assert config['selected_weights']['mass'] == [.152, .988]


def test_all_cases_models_and_outcomes_retained():
    results = read(BASE / 'comparison_results.json')
    assert results['excluded_cases'] == []
    assert not results['retrained'] and not results['newly_trained_in_selected_basis']
    for row in results['definitions'].values():
        assert set(row['ablation']['models']) == set(SETTINGS)
        assert len(row['common']['models']) == 3
        assert all(model['n'] == 256 and model['draws'] == 2048 for group in ['common', 'ablation']
                   for model in row[group]['models'].values())
    rows = results['definitions']['selected']['ablation']['bootstrap']['rows']
    frequency = next(r for r in rows if r['setting'] == 'no_explicit_frequency'
                     and r['target'] == 'beta' and r['metric'] == 'nmae')
    assert frequency['ci95_low'] < 0 < frequency['ci95_high']
    matched = read(BASE / 'coordinate_results.json')['definitions']['selected']['matched_basis']
    assert matched['raw']['mean_abs_coverage90_error'] < matched['effective_reexpressed']['mean_abs_coverage90_error']


@pytest.mark.parametrize('model', ['main', 'effective'])
def test_native_coordinate_round_trip(model):
    config = read(BASE / 'analysis_config.json')
    cache = arrays(BASE / 'posteriors' / (model+'.npz'))
    raw = s.native_to_raw(cache['samples'], config['context'], model)
    native = s.project(raw, config['context'], config['native_phi_weights'], config['native_mass_weights'])
    expected = cache['samples'].copy()
    if model == 'main':
        context = config['context']
        expected[..., 1] = ((expected[..., 1]-context['phi_mean'])/context['phi_std']
                           -(expected[..., 0]-context['beta_mean'])/context['beta_std'])/np.sqrt(2)
    np.testing.assert_allclose(native, expected, atol=1e-12, rtol=1e-12)


def test_physical_endpoint_arithmetic():
    assert set(check_physical_responses().values()) == {234}


def test_summary_rejects_nonfinite_draws():
    truth = np.arange(12, dtype=float).reshape(4, 3)
    samples = np.repeat(truth[:, None, :], 4, axis=1)
    samples[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match='Nonfinite'):
        s.summarize(truth, samples, ['a', 'b', 'c'], [1, 1, 1])
