"""Recompute current numerical results from the distributed posterior draws."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from verify_release import ROOT, assert_equal, read, verify_hashes
from pta_sbi_hgnn import released_metrics as m
from pta_sbi_hgnn import released_selection as s


BASE = ROOT / 'data/selected_256'
SETTINGS = ('full', 'no_explicit_frequency', 'no_bright_tail_fourth',
            'no_foreground_background_split', 'no_angular_pair_conditioning', 'common_process_only')
NATIVE_TARGETS = {'raw3d': ['beta', 'phi_star', 'ell_M'],
                  'traditional3d': ['log10_A', 'gamma_cp', 'log10_Neff'],
                  'effective3d': m.TARGETS}


def arrays(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def check_design():
    design = read(BASE / 'design.json')
    data = arrays(BASE / 'evaluation_inputs.npz')
    names = data['core_parameter_names'].tolist()
    rows = design['rows']
    assert len(rows) == design['n'] == 256
    assert_equal(data['sample_ids'], [r['sample_id'] for r in rows])
    for row in rows:
        for name, expected in row['population_overrides'].items():
            assert_equal(data['core_parameters'][row['row'], names.index(name)], expected)
    reference = arrays(ROOT / 'data/evaluation_design/reference_identities.npz')
    fields = reference['parameter_names'].tolist()
    current = [(r['seed'], tuple(data['core_parameters'][r['row'], names.index(name)] for name in fields)) for r in rows]
    previous = {(int(seed), tuple(values)) for seed, values in zip(reference['seeds'], reference['parameters'])}
    assert len(set(current)) == 256 and not previous.intersection(current)
    assert design['known_parameter_and_seed_collisions'] == 0
    raw = arrays(BASE / 'posteriors/raw.npz')['truth']
    assert_equal(raw, data['core_parameters'][:, [names.index(name) for name in NATIVE_TARGETS['raw3d']]])
    return data


def check_design_replay():
    design = read(BASE / 'design.json')
    simulator = m.module('residual_dataset')
    assert list(simulator._pilot_parameter_names()) == design['parameter_names']
    rng = np.random.default_rng(design['parameter_seed'])
    accepted, rejected, candidate = [], [], 0
    while len(accepted) < design['n']:
        point = rng.random(len(design['parameter_names']))
        reasons = simulator._pilot_rejection_rule_matches(point)
        if reasons:
            rejected.append({'candidate': candidate, 'unit_coordinates': point.tolist(), 'rules': reasons})
        else:
            index = len(accepted)
            accepted.append({'row': index, 'candidate': candidate, 'sample_id': f'evaluation_{index:03d}',
                'seed': design['simulation_seed_base']+index,
                'population_overrides': simulator._pilot_population_overrides(point), 'unit_coordinates': point.tolist()})
        candidate += 1
    assert_equal(accepted, design['rows'], 'design replay')
    assert_equal(rejected, design['rejected_candidates'], 'design exclusions')


def check_coordinates(config, training, extended):
    expected = read(BASE / 'coordinate_results.json')
    context = config['context']
    caches = {name: arrays(BASE / 'posteriors' / (name+'.npz')) for name in ['main', 'raw', 'effective']}
    raw_truth = caches['raw']['truth']
    raw_draws = {name: s.native_to_raw(cache['samples'], context, name) for name, cache in caches.items()}
    for name, cache in caches.items():
        assert_equal(s.native_to_raw(cache['truth'], context, name), raw_truth)
        assert cache['samples'].shape == (256, 2048, 3)
    raw_scale = training['raw3d'].std(0)
    assert_equal(s.summarize(raw_truth, raw_draws['raw'], NATIVE_TARGETS['raw3d'], raw_scale),
                 expected['raw_native'], 'raw native')
    scan = read(BASE / 'selection.json')
    assert_equal(s.mass_scan(raw_truth, raw_draws['raw'], context), scan['mass'], 'mass selection')
    assert_equal(config['selected_weights']['mass'], scan['mass']['rounded_weights'])
    assert_equal(config['selected_weights']['phi'],
                 [scan['phi']['selected']['phi_weight'], scan['phi']['selected']['beta_weight']])
    if extended:
        assert_equal(s.phi_scan(caches['main'], read(BASE / 'selection_reference.json'), context),
                     scan['phi'], 'abundance selection')
    modes = {'main_reexpressed': 'main', 'raw_projected': 'raw', 'old_effective_model_reexpressed': 'effective'}
    selected_recovery = None
    for label, row in expected['definitions'].items():
        phi, mass = row['weights']['phi'], row['weights']['mass']
        truth = s.project(raw_truth, context, phi, mass)
        scale = s.project(training['raw3d'], context, phi, mass).std(0)
        assert_equal(scale, row['reference_scale'], label+'.reference_scale')
        samples = {mode: s.project(raw_draws[name], context, phi, mass) for mode, name in modes.items()}
        for mode, draws in samples.items():
            assert_equal(s.summarize(truth, draws, m.TARGETS, scale), row['models'][mode], label+'.'+mode)
            assert_equal(s.summarize(truth, draws[:, :1024], m.TARGETS, scale)['metrics'],
                         row['half_draw_metrics'][mode], label+'.half.'+mode)
        assert_equal(s.alignment(raw_draws['raw'], context, phi, mass), row['alignment'])
        assert_equal(m.metrics(raw_truth, raw_draws['raw'], raw_scale), row['matched_basis']['raw'])
        assert_equal(m.metrics(truth, samples['old_effective_model_reexpressed'], scale),
                     row['matched_basis']['effective_reexpressed'])
        if extended:
            assert_equal(s.paired_comparisons(raw_truth, raw_draws['raw'], samples['raw_projected'],
                         samples['old_effective_model_reexpressed'], context, phi, mass,
                         {'raw': raw_scale, 'effective': scale}),
                         row['comparisons_conditional_on_selected_weights'], label+'.paired')
            assert_equal(m.separation_from_recovery(m.posterior_metrics(truth, samples['main_reexpressed'])),
                         row['local_separation'], label+'.local')
        if label == 'selected':
            recovery = m.posterior_metrics(truth, samples['main_reexpressed'])
            recovery.update(target_names=m.TARGETS, coverage_90=[recovery['metrics'][t]['coverage90'] for t in m.TARGETS])
            assert_equal(recovery, read(BASE / 'main_recovery.json')['full'], 'main recovery')
            assert_equal(s.calibration(recovery, samples['main_reexpressed']), read(BASE / 'main_calibration.json'))
            selected_recovery = recovery
    if extended:
        local = read(BASE / 'local_diagnostics.json')
        separation = m.separation_from_recovery(selected_recovery)
        assert_equal(separation, local['separation'])
        assert_equal(s.geometry(raw_draws['raw'], context, config['selected_weights']), local['geometry'])
        assert_equal(m.width_rescaling(selected_recovery, separation, config['baseline_days']), local['width_rescaling'])
        for number, index in enumerate(config['example_rows'], 1):
            row = {'sample_index': index, 'label': 'example_'+str(number),
                   **{key: selected_recovery[key][index] for key in ['truth', 'posterior_mean', 'posterior_std', 'z_score']}}
            assert_equal(row, local['representative_examples'][number-1])
    return selected_recovery


def check_comparisons(config, training, extended):
    expected = read(BASE / 'comparison_results.json')
    context = config['context']
    caches = {name: arrays(BASE / 'posteriors' / (name+'.npz')) for name in config['comparison_model_order']}
    draws = {name: s.native_draws(cache) for name, cache in caches.items()}
    identities = arrays(BASE / 'evaluation_inputs.npz')['sample_ids']
    for name, cache in caches.items():
        assert_equal(cache['sample_ids'], identities, name+'.identities')
        assert draws[name].shape == (256, 2048, 3)
    for basis, names in NATIVE_TARGETS.items():
        name = 'common_'+basis
        assert_equal(s.summarize(caches[name]['truth'], draws[name], names, training[basis].std(0)),
                     expected['native_common'][basis], 'native.'+basis)
    if extended:
        engine = m.module('phase7d_powerlaw_vs_effective_0527')
        ablation = m.module('phase7g_summary_family_ablation_0604')
    for label, row in expected['definitions'].items():
        weights = row['weights']
        truth = s.transform_effective(caches['common_effective3d']['truth'], context, weights)
        reference = s.transform_effective(training['effective3d'], context, weights)
        scale = reference.std(0)
        assert_equal(scale, row['reference_scale'])
        common = {'effective_model': s.transform_effective(draws['common_effective3d'], context, weights)}
        mapping_rows = []
        for basis, name in [('raw3d', 'raw_projected'), ('traditional3d', 'traditional_projected')]:
            mapping = s.fit_linear_map(training[basis], reference)
            assert_equal(mapping, row['common']['mappings'][name], label+'.'+name+'.mapping')
            common[name] = s.apply_linear_map(draws['common_'+basis], mapping)
            predicted = s.apply_linear_map(caches['common_'+basis]['truth'], mapping)
            for j, target in enumerate(m.TARGETS):
                mapping_rows.append({'projection': name, 'target': target,
                    'truth_projection_nmae': float(np.abs(predicted[:, j]-truth[:, j]).mean()/truth[:, j].std()),
                    'truth_projection_r': float(np.corrcoef(predicted[:, j], truth[:, j])[0, 1])})
        assert_equal(mapping_rows, row['common']['mapping_rows'])
        assert_equal(common['raw_projected'], s.project(draws['common_raw3d'], context, weights['phi'], weights['mass']))
        ab_draws = {setting: s.transform_effective(draws['ablation_'+setting], context, weights) for setting in SETTINGS}
        for setting in SETTINGS:
            assert_equal(caches['ablation_'+setting]['truth'], caches['common_effective3d']['truth'])
        for group, values in [('common', common), ('ablation', ab_draws)]:
            assert set(values) == set(row[group]['models'])
            for name, samples in values.items():
                where = label+'.'+group+'.'+name
                assert_equal(s.summarize(truth, samples, m.TARGETS, scale), row[group]['models'][name], where)
                assert_equal(s.summarize(truth, samples[:, :1024], m.TARGETS, scale)['metrics'],
                             row[group]['half_draw_metrics'][name], where+'.half')
                assert_equal(m.metrics(truth, samples, scale), row[group]['geometry'][name], where+'.geometry')
        if extended:
            per = {name: engine.per_object_metrics(truth, samples) for name, samples in common.items()}
            assert_equal(per, row['common']['per_object_comparisons'])
            boot = []
            for name in ['raw_projected', 'traditional_projected']:
                boot.extend(engine.bootstrap_compare(per[name], per['effective_model'], comparison=name+'_minus_effective_model'))
            assert_equal(boot, row['common']['bootstrap'], label+'.common.bootstrap')
            per = {name: s.ablation_per_object(truth, samples) for name, samples in ab_draws.items()}
            assert_equal(per, row['ablation']['per_object_comparisons'])
            assert_equal(ablation.paired_bootstrap(per), row['ablation']['bootstrap'], label+'.ablation.bootstrap')


def check_physical_responses():
    counts = {}
    for filename in ['physical_responses.json', 'physical_response_replay.json']:
        expected = read(BASE / filename)
        total = 0
        for suite in expected['pta'].values():
            endpoints = suite['endpoint_rows']
            assert len(endpoints) == suite['n_endpoints']
            total += len(endpoints)
            keys = ['profile', 'target', 'cap', 'noise_layer']
            for row in suite['response_rows']:
                matching = [e for e in endpoints if all(e[k] == row[k] for k in keys)]
                assert len(matching) == 2
                low, high = sorted(matching, key=lambda e: e['coordinate'])
                assert low['coordinate'] == -1 and high['coordinate'] == 1
                lo, hi = low[row['response_metric']], high[row['response_metric']]
                np.testing.assert_allclose([lo, hi, hi-lo, np.sign(hi-lo), abs(hi-lo)],
                    [row['low_value'], row['high_value'], row['delta'], row['sign'], row['abs_delta']], rtol=1e-12, atol=0)
        suite = expected['families']
        total += len(suite['endpoint_rows'])
        for row in suite['response_rows']:
            matching = [e for e in suite['endpoint_rows'] if e['family'] == row['family'] and e['target'] == row['target']]
            assert len(matching) == 2
            low, high = sorted(matching, key=lambda e: e['coordinate'])
            lo, hi = low[row['primary_metric']], high[row['primary_metric']]
            np.testing.assert_allclose([lo, hi, hi-lo, np.sign(hi-lo)],
                [row['low_value'], row['high_value'], row['response_delta'], row['observed_sign']], rtol=1e-12, atol=0)
        assert total == 234
        counts[filename] = total
    forward = read(BASE / 'forward_responses.json')['forward']
    for target in m.TARGETS:
        rows = forward['scans'][target]
        assert len(rows) == 7
        x = [r['scan_value'] for r in rows]
        for quantity, key in [('log10_A', 'd_log10_A_dx'), ('gamma_cp', 'd_gamma_cp_dx')]:
            assert_equal(np.polyfit(x, [r['powerlaw'][quantity] for r in rows], 1)[0],
                         forward['response_derivatives'][target][key])
    return counts


def check_mass(config, data, extended):
    result = read(BASE / 'forward_responses.json')['mass_attribution']
    names = data['core_parameter_names'].tolist()
    raw = data['core_parameters'][:, [names.index(t) for t in ['beta', 'phi_star', 'M_BH_max']]].copy()
    raw[:, 2] = np.log10(raw[:, 2]/1e10)
    moments = {key: np.asarray(value) for key, value in result['moments'].items()}
    moments.update(result['grid'])
    np.testing.assert_allclose(moments['second_by_mass'].sum(1), moments['second_total'], rtol=1e-12, atol=0)
    np.testing.assert_allclose(moments['fourth_by_mass'].sum(1), moments['fourth_total'], rtol=1e-12, atol=0)
    np.testing.assert_allclose(moments['second_total']**2/moments['fourth_total'], moments['participation'], rtol=1e-12, atol=0)
    for label, weights in [('selected', config['selected_weights']),
                           ('original', {'phi': config['native_phi_weights'], 'mass': config['native_mass_weights']})]:
        mass = s.project(raw, config['context'], weights['phi'], weights['mass'])[:, 2]
        if label == 'selected':
            assert_equal(mass, result['m_eff'])
        if extended:
            helper = m.module('meff_mass_bin_attribution_0523')
            assert_equal(helper.group_by_meff(mass), result['group_indices'][label])
            assert_equal(helper.summarize_groups(moments, mass),
                         result['summary' if label == 'selected' else 'original_definition_summary'])


def run(extended=False):
    count = verify_hashes()
    config = read(BASE / 'analysis_config.json')
    assert config['same_ensemble_selection_and_assessment'] and not config['models_retrained']
    data = check_design()
    if extended:
        check_design_replay()
    training = arrays(BASE / 'reference_coordinates.npz')
    assert all(values.shape == (16384, 3) for values in training.values())
    recovery = check_coordinates(config, training, extended)
    check_comparisons(config, training, extended)
    endpoints = check_physical_responses()
    check_mass(config, data, extended)
    report = {'status': 'passed', 'files_verified': count, 'evaluation_cases': 256,
              'posterior_models': 12, 'ablation_settings': 6, 'coordinate_definitions': 2,
              'physical_endpoints': endpoints, 'extended': extended,
              'selected_weights': config['selected_weights'],
              'main_nmae': {k: v['nmae'] for k, v in recovery['metrics'].items()}}
    print(json.dumps(report, indent=2))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--extended', action='store_true')
    run(parser.parse_args().extended)
