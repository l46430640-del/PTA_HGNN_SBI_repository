"""Recompute distributed diagnostics without simulation, training, or output caches."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from pta_sbi_hgnn import released_metrics as m

BASE = ROOT / 'data/benchmark_256'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def assert_equal(actual, expected, location='result'):
    if isinstance(actual, dict):
        if actual.keys() != expected.keys():
            raise AssertionError(f'{location}: keys differ')
        for key in actual:
            assert_equal(actual[key], expected[key], location+'.'+key)
    elif isinstance(actual, (str, bool)) or actual is None:
        if actual != expected:
            raise AssertionError(f'{location}: values differ')
    elif isinstance(actual, list) and actual and isinstance(actual[0], dict):
        if len(actual) != len(expected):
            raise AssertionError(f'{location}: lengths differ')
        for i, (left, right) in enumerate(zip(actual, expected)):
            assert_equal(left, right, location+f'[{i}]')
    elif isinstance(actual, (list, tuple, np.ndarray)) and np.asarray(actual).dtype.kind in 'OUS':
        np.testing.assert_array_equal(actual, expected, err_msg=location)
    else:
        np.testing.assert_allclose(actual, expected, rtol=2e-10, atol=2e-12, err_msg=location)


def verify_hashes():
    manifest = read(ROOT / 'data/release_manifest.json')
    for row in manifest['files']:
        path = (ROOT / row['path']).resolve()
        if not path.is_relative_to(ROOT) or not path.is_file():
            raise ValueError('Invalid release path')
        h = hashlib.sha256()
        with path.open('rb') as handle:
            for block in iter(lambda: handle.read(1024*1024), b''):
                h.update(block)
        if h.hexdigest() != row['sha256'] or path.stat().st_size != row['bytes']:
            raise AssertionError('Release file changed: '+row['path'])
    return len(manifest['files'])


def main_recovery():
    report = read(BASE / 'main_recovery.json')
    with np.load(BASE / 'main_posterior_samples.npz', allow_pickle=False) as data:
        truth = data['truth']
        samples = m.effective_samples(data['raw_samples'], report['context'])
    actual = m.posterior_metrics(truth, samples)
    assert_equal(actual, report['full'], 'main')
    calibration = read(BASE / 'main_calibration.json')
    for j, row in enumerate(calibration['rows']):
        assert_equal(actual['cdf_at_truth'][:, j], row['cdf_values'])
        for curve in row['coverage_curve']:
            alpha = (1-curve['nominal'])/2
            low, high = np.quantile(samples[:, :, j], [alpha, 1-alpha], axis=1)
            coverage = np.mean((truth[:, j] >= low) & (truth[:, j] <= high))
            assert_equal(coverage, curve['empirical'])
    return actual


def matched(extended):
    report = read(BASE / 'matched_basis.json')
    expected = read(BASE / 'recovery_comparison.json')
    with np.load(BASE / 'matched_basis_samples.npz', allow_pickle=False) as data:
        for basis in ['raw', 'effective']:
            row = report['metrics'][basis]
            actual = m.metrics(data[basis+'_truth'], data[basis+'_samples'], row['reference_scale'])
            assert_equal(actual, {k: v for k, v in row.items() if k != 'half_draws'}, basis)
        actual = m.compare_subset(data['raw_truth'], data['raw_samples'], data['effective_truth'],
                                  data['effective_samples'], report['context'], bootstrap=extended)
        assert_equal(actual, {k: expected['full'][k] for k in actual}, 'matched recovery')
        if extended:
            geometry(data['raw_samples'], report['context'])


def geometry(samples, context):
    from pta_sbi_hgnn import effective_basis_information_geometry as g
    expected = read(BASE / 'matched_geometry.json')
    records = []
    for i, values in enumerate(samples):
        row = {'sample_index': i}
        for prefix, target, plane, columns, scales, vector in [
            ('phi', 'phi_eff', 'phi_beta', [1, 0], [context['phi_std'], context['beta_std']],
             expected['definitions']['phi_eff_vector_in_phi_beta_plane']),
            ('mass', 'm_eff', 'phi_logm', [1, 2], [context['phi_std'], context['logm_std']],
             expected['definitions']['m_eff_vector_in_phi_logm_plane']),
        ]:
            eig = g._eigvecs_from_covariance(values[:, columns]/scales)
            row[prefix+'_precision_axis'] = g._canonicalize_sign(eig['precision_major_eigenvector'], vector)
            row[plane+'_condition_number'] = eig['condition_number']
            for suffix, key in [('precision_axis', 'precision_major_eigenvector'),
                                ('covariance_major_axis', 'covariance_major_eigenvector')]:
                row[target+'_alignment_with_'+suffix] = g.alignment(eig[key], vector)
        records.append(row)
    assert_equal(records, expected['records'], 'geometry')
    assert_equal(g._summarize_records(records), expected['summary'])


def common_process(extended):
    folder = BASE / 'common_process'
    expected = read(folder / 'phase7d_cross_basis_projection_results.json')
    with np.load(folder / 'posterior_samples.npz', allow_pickle=False) as data:
        for basis, row in expected['native'].items():
            actual = m.recovery_metrics(data[basis+'_truth'], data[basis+'_samples'], row['target_names'])
            for target, metrics in actual.items():
                for key, source in [('nmae', 'nmae'), ('coverage90', 'coverage_90'), ('mae', 'mae')]:
                    assert_equal(metrics[key], row['per_target'][target][source], basis+'.'+target)
    per = {}
    with np.load(folder / 'effective_space_samples.npz', allow_pickle=False) as data:
        truth = data['effective_truth']
        for name, row in expected['summaries'].items():
            samples = data[name+'_samples']
            actual = m.recovery_metrics(truth, samples, m.TARGETS)
            for target, metrics in actual.items():
                assert_equal(metrics['nmae'], row['per_target'][target]['nmae'])
                assert_equal(metrics['coverage90'], row['per_target'][target]['coverage_90'])
            if extended:
                from pta_sbi_hgnn import phase7d_powerlaw_vs_effective_0527 as engine
                per[name] = engine.per_object_metrics(truth, samples)
        if extended:
            rows = []
            for name in ['raw_projected', 'traditional_projected']:
                rows.extend(engine.bootstrap_compare(per[name], per['direct_effective'],
                            comparison=name+'_minus_direct_effective'))
            assert_equal(rows, read(folder / 'phase7d_paired_bootstrap_results.json')['rows'], 'common bootstrap')


def ablations(extended):
    evaluations = read(BASE / 'ablation/evaluations.json')
    if len(evaluations) != 6:
        raise AssertionError('All six ablations are required')
    for setting, row in evaluations.items():
        with np.load(BASE / 'ablation' / (setting+'_samples.npz'), allow_pickle=False) as data:
            truth, samples = data['truth'], data['samples']
        mean, std = samples.mean(1), samples.std(1)
        assert_equal(mean, row['per_sample']['posterior_mean'], setting)
        assert_equal(std, row['per_sample']['posterior_std'], setting)
        assert_equal(truth, row['per_sample']['truth'], setting)
        assert_equal(np.abs(mean-truth)/truth.std(0), row['per_sample']['nmae'], setting)
        assert_equal(np.mean(samples <= truth[:, None, :], axis=1), row['per_sample']['cdf_at_truth'])
        for j, target in enumerate(m.TARGETS):
            per_target = row['per_target'][target]
            assert_equal(np.abs(mean[:, j]-truth[:, j]).mean()/truth[:, j].std(), per_target['nmae'])
            for level, expected in per_target['coverage'].items():
                alpha = (1-float(level))/2
                lo, hi = np.quantile(samples[:, :, j], [alpha, 1-alpha], axis=1)
                assert_equal(np.mean((lo <= truth[:, j]) & (truth[:, j] <= hi)), expected)
        if extended:
            from pta_sbi_hgnn import phase7g_summary_family_ablation_0604 as engine
            correlations, conditions = np.array([engine.posterior_geometry(s) for s in samples]).T
            assert_equal(correlations, row['per_sample']['max_posterior_corr'])
            assert_equal(np.log10(conditions), row['per_sample']['log10_condition'])
    if extended:
        for row in evaluations.values():
            row['per_sample'] = {k: np.asarray(v) for k, v in row['per_sample'].items()}
        assert_equal(engine.paired_bootstrap(evaluations), read(BASE / 'ablation/bootstrap.json'), 'ablation bootstrap')


def run(extended=False):
    count = verify_hashes()
    recovery = main_recovery()
    matched(extended)
    common_process(extended)
    ablations(extended)
    if extended:
        expected = read(BASE / 'local_diagnostics.json')
        separation = m.separation_from_recovery(recovery)
        assert_equal(separation, expected['separation'])
        assert_equal(m.width_rescaling(recovery, separation, 4000), expected['width_rescaling'])
    index = read(ROOT / 'data/evaluation_design/evaluation_index.json')
    if index['n'] != 256 or index['shared_reference_realizations']:
        raise AssertionError('Unexpected evaluation composition')
    with np.load(ROOT / 'data/evaluation_design/reference_identities.npz', allow_pickle=False) as reference:
        names = reference['parameter_names'].tolist()
        identities = {(int(seed), tuple(parameters)) for seed, parameters in
                      zip(reference['seeds'], reference['parameters'])}
    current = [(row['seed'], tuple(row['core_parameters'][name] for name in names))
               for row in index['records']]
    if len(set(current)) != 256 or identities.intersection(current):
        raise AssertionError('Evaluation contains a duplicate or shared reference realization')
    design = ROOT / 'data/evaluation_design/design.json'
    if hashlib.sha256(design.read_bytes()).hexdigest() != index['design_sha256']:
        raise AssertionError('Evaluation design checksum differs')
    print(json.dumps({'status': 'passed', 'files_verified': count, 'evaluation_cases': 256,
                      'ablation_settings': 6, 'extended': extended,
                      'main_nmae': {k: v['nmae'] for k, v in recovery['metrics'].items()}}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--extended', action='store_true')
    run(parser.parse_args().extended)
