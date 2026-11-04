"""Coordinate selection and diagnostics from the released posterior draws."""


import numpy as np
from scipy.stats import binomtest, kstest


from .released_metrics import TARGETS, module, posterior_metrics, metrics as basis_metrics, separation_from_recovery, width_rescaling


OLD_PHI = np.array([1., -1.])/np.sqrt(2)
OLD_MASS = np.array([.181, .983])
LEVELS = [.50, .68, .80, .90, .95]
BOOTSTRAP_DRAWS = 10000
BOOTSTRAP_SEED = 20261104


def summarize(truth, samples, names, reference_scale, *, primary=False):
    truth, samples = np.asarray(truth), np.asarray(samples)
    reference_scale = np.asarray(reference_scale)
    if (samples.ndim != 3 or samples.shape[0] != len(truth)
            or samples.shape[2] != truth.shape[1] or not np.all(np.isfinite(samples))
            or not np.all(np.isfinite(truth)) or np.any(reference_scale <= 0)):
        raise ValueError('Nonfinite or incompatible posterior arrays')
    mean, sd = samples.mean(1), samples.std(1)
    if np.any(sd <= 0) or np.any(truth.std(0) <= 0):
        raise ValueError('Degenerate posterior or truth array')
    rows, per_case = {}, {}
    for j, name in enumerate(names):
        error = mean[:, j] - truth[:, j]
        cdf = np.mean(samples[:, :, j] <= truth[:, j, None], axis=1)
        coverages, hits_by_level = {}, {}
        for level in LEVELS:
            lo, hi = np.quantile(samples[:, :, j], [(1-level)/2, (1+level)/2], axis=1)
            hits = (truth[:, j] >= lo) & (truth[:, j] <= hi)
            test = binomtest(int(hits.sum()), len(hits), level)
            interval = test.proportion_ci(confidence_level=.95, method='exact')
            coverages[str(level)] = {
                'hits': int(hits.sum()), 'fraction': float(hits.mean()),
                'exact_ci95': [float(interval.low), float(interval.high)],
                'two_sided_binomial_p': float(test.pvalue),
                'median_interval_width': float(np.median(hi-lo)),
            }
            hits_by_level[str(level)] = hits.tolist()
        ks = kstest(cdf, 'uniform')
        row = {
            'r': float(np.corrcoef(truth[:, j], mean[:, j])[0, 1]),
            'mae': float(np.mean(np.abs(error))), 'rmse': float(np.sqrt(np.mean(error**2))),
            'bias': float(error.mean()), 'nmae_evaluation_scale': float(np.mean(np.abs(error))/truth[:, j].std()),
            'nmae_reference_scale': float(np.mean(np.abs(error))/reference_scale[j]),
            'evaluation_scale': float(truth[:, j].std()), 'reference_scale': float(reference_scale[j]),
            'median_posterior_sd': float(np.median(sd[:, j])), 'coverage': coverages,
            'mean_abs_coverage_error': float(np.mean([abs(coverages[str(q)]['fraction']-q) for q in LEVELS])),
            'pit_ks_descriptive': {'statistic': float(ks.statistic), 'pvalue': float(ks.pvalue)},
        }
        if primary:
            p = coverages['0.9']['two_sided_binomial_p']
            row['coverage90_bonferroni_p_three_targets'] = min(1., 3*p)
            row['coverage90_inconsistent_at_familywise_05'] = bool(3*p < .05)
        rows[name] = row
        per_case[name] = {'truth': truth[:, j], 'mean': mean[:, j], 'sd': sd[:, j],
                          'error': error, 'cdf_at_truth': cdf, 'hits': hits_by_level}
    return {'n': len(truth), 'draws': samples.shape[1], 'metrics': rows, 'per_case': per_case}


def comparison_intervals(truth, errors, pairs, reference_scale, *, draws=BOOTSTRAP_DRAWS):
    truth, errors, reference_scale = map(np.asarray, (truth, errors, reference_scale))
    if truth.shape != errors.shape or np.any(truth.std(0) <= 0) or np.any(reference_scale <= 0):
        raise ValueError('Matched nonconstant truth and error columns required')
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    values = {mode: {key: [] for key in pairs} for mode in ['evaluation_scale', 'reference_scale']}
    for start in range(0, draws, 256):
        indices = rng.integers(len(truth), size=(min(256, draws-start), len(truth)))
        means, scales = errors[indices].mean(1), truth[indices].std(1)
        if np.any(scales <= 0):
            raise ValueError('Constant bootstrap truth column')
        for mode, normalized in [('evaluation_scale', means/scales), ('reference_scale', means/reference_scale)]:
            for key, (a, b) in pairs.items():
                values[mode][key].append(normalized[:, a]-normalized[:, b])
    result = {}
    # Five planned differences share the 99% intervals (Bonferroni familywise 5%).
    for mode, scale in [('evaluation_scale', truth.std(0)), ('reference_scale', reference_scale)]:
        estimate = errors.mean(0)/scale
        result[mode] = {}
        for key, (a, b) in pairs.items():
            samples = np.concatenate(values[mode][key])
            ci95, ci99 = np.quantile(samples, [.025, .975]), np.quantile(samples, [.005, .995])
            result[mode][key] = {'difference': float(estimate[a]-estimate[b]),
                                'ci95': ci95.tolist(), 'ci99_five_comparisons': ci99.tolist(),
                                'positive_ci99': bool(ci99[0] > 0), 'negative_ci99': bool(ci99[1] < 0)}
    return result


def project(raw, context, phi, mass):
    beta, abundance, ell = np.moveaxis(np.asarray(raw), -1, 0)
    zb = (beta-context['beta_mean'])/context['beta_std']
    zp = (abundance-context['phi_mean'])/context['phi_std']
    zm = (ell-context['logm_mean'])/context['logm_std']
    return np.stack([beta, phi[0]*zp+phi[1]*zb, mass[0]*zp+mass[1]*zm], axis=-1)


def native_to_raw(values, context, model):
    values = np.asarray(values)
    if model == 'raw':
        return values.copy()
    beta, second, mass = np.moveaxis(values, -1, 0)
    zb = (beta-context['beta_mean'])/context['beta_std']
    zp = ((second-context['phi_mean'])/context['phi_std'] if model == 'main'
          else (second-OLD_PHI[1]*zb)/OLD_PHI[0])
    zm = (mass-OLD_MASS[0]*zp)/OLD_MASS[1]
    return np.stack([beta, context['phi_mean']+context['phi_std']*zp,
                     context['logm_mean']+context['logm_std']*zm], axis=-1)


def mass_scan(raw_truth, raw_samples, context):
    angles = np.arange(721)*.25
    weights = np.column_stack([np.cos(np.deg2rad(angles)), np.sin(np.deg2rad(angles))])
    truth, mean = raw_truth[:, 1:], raw_samples.mean(1)[:, 1:]
    rows = {}
    for name, mean_context, scale in [
        ('reference', [context['phi_mean'], context['logm_mean']],
         [context['phi_std'], context['logm_std']]),
        ('evaluation', truth.mean(0), truth.std(0)),
    ]:
        z_truth, z_mean = (truth-mean_context)/scale, (mean-mean_context)/scale
        projections = z_truth @ weights.T
        mae = np.abs((z_mean-z_truth) @ weights.T).mean(0)
        nmae = mae/projections.std(0)
        rows[name] = {'angles': angles, 'weights': weights, 'mae': mae, 'nmae': nmae,
                      'best_mae_index': int(np.argmin(mae)), 'best_nmae_index': int(np.argmin(nmae)),
                      'plane_mean': mean_context, 'plane_scale': scale}
    index = rows['reference']['best_nmae_index']
    return {'scans': rows, 'selected_angle': float(angles[index]),
            'exact_weights': weights[index], 'rounded_weights': np.round(weights[index], 3)}


def phi_scan(main, benchmark, context):
    helper = module('phi_effective_direction_search')
    context_class = module('effective_target_directions').EffectiveTargetContext
    fixed_context = context_class(**context)
    mean = main['samples'].mean(1)
    rows = []
    for angle in range(-89, 90):
        phi, beta = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
        row = helper._score_direction(context=fixed_context,
              benchmark_raw_truth=np.asarray(benchmark['raw_truth']),
              benchmark_raw_pred=np.asarray(benchmark['raw_prediction']),
              external_raw_truth=main['truth'], external_raw_mean=mean,
              external_raw_samples=main['samples'], phi_weight=phi, beta_weight=beta)
        rows.append(vars(row))
    eligible = [row for row in rows if -45.0000001 <= row['angle_deg'] <= -0.9999999]
    return {'scores': rows, 'selected': min(eligible, key=lambda row: row['total_score']),
            'unconstrained': min(rows, key=lambda row: row['total_score'])}


def paired_comparisons(raw_truth, raw_samples, projected, direct, context, phi, mass, scales):
    truth = project(raw_truth, context, phi, mass)
    columns = np.column_stack([raw_truth[:, 1:], truth[:, 2], truth, truth])
    means = np.column_stack([raw_samples.mean(1)[:, 1:], projected.mean(1)[:, 2],
                             projected.mean(1), direct.mean(1)])
    reference = np.r_[scales['raw'][1:], scales['effective'][2], scales['effective'], scales['effective']]
    pairs = {'phi_star_minus_m_eff': (0, 2), 'ell_M_minus_m_eff': (1, 2),
             **{name+'_projected_minus_reexpressed_effective': (3+j, 6+j) for j, name in enumerate(TARGETS)}}
    return comparison_intervals(columns, np.abs(means-columns), pairs, reference)


def alignment(raw_samples, context, phi, mass):
    result = {}
    for name, columns, scale, direction in [
        ('phi_eff', [1, 0], [context['phi_std'], context['beta_std']], phi),
        ('m_eff', [1, 2], [context['phi_std'], context['logm_std']], mass),
    ]:
        vector = np.asarray(direction)/np.linalg.norm(direction)
        values = [abs(vector @ np.linalg.eigh(np.cov((sample[:, columns]/scale).T))[1][:, 0])
                  for sample in raw_samples]
        result[name] = {'median': float(np.median(values)), 'p16_p84': np.quantile(values, [.16, .84]),
                        'per_case': values}
    return result


def native_draws(cache):
    return cache['standardized_samples'] @ cache['inverse_matrix'].T + cache['target_mean']


def transform_effective(values, context, weights):
    return project(native_to_raw(values, context, 'effective'), context, weights['phi'], weights['mass'])


def ablation_per_object(truth, samples):
    engine = module('phase7g_summary_family_ablation_0604')
    mean, std = samples.mean(1), samples.std(1)
    z = np.abs((mean-truth)/np.clip(std, 1e-12, None))
    geometry = np.asarray([engine.posterior_geometry(row) for row in samples])
    return {'per_sample': {'nmae': np.abs(mean-truth)/truth.std(0), 'posterior_std': std, 'abs_z': z,
                          'any_target_gt_2sigma': np.any(z > 2, axis=1).astype(float),
                          'max_posterior_corr': geometry[:, 0], 'log10_condition': np.log10(geometry[:, 1])}}


def calibration(recovery, samples):
    truth = np.asarray(recovery['truth'])
    rows = []
    for j, target in enumerate(TARGETS):
        curve = []
        for nominal in [.50, .68, .80, .90, .95]:
            lo, hi = np.quantile(samples[..., j], [(1-nominal)/2, (1+nominal)/2], axis=1)
            hits = int(np.count_nonzero((lo <= truth[:, j]) & (truth[:, j] <= hi)))
            value = hits / len(truth)
            curve.append({'nominal': nominal, 'empirical': value, 'hits': hits,
                          'binomial_sigma': float(np.sqrt(value*(1-value)/len(truth)))})
        rows.append({'target': target, 'coverage_curve': curve, 'cdf_values': recovery['cdf_at_truth'][:, j],
                     'z_std': float(np.std(recovery['z_score'][:, j])),
                     'contraction_truth_std_over_median_width': float(truth[:, j].std()/np.median(recovery['posterior_std'][:, j]))})
    return {'n': len(truth), 'target_names': TARGETS, 'rows': rows,
            'scope': 'Descriptive coverage on the same cases used for coordinate selection.'}


def geometry(raw_samples, context, weights):
    helper = module('effective_basis_information_geometry')
    definitions = {'phi_eff_vector_in_phi_beta_plane': weights['phi'],
                   'm_eff_vector_in_phi_logm_plane': weights['mass']}
    records = []
    for index, samples in enumerate(raw_samples):
        row = {'sample_index': index}
        for prefix, plane, target, columns, scales, direction in [
            ('phi', 'phi_beta', 'phi_eff', [1, 0], [context['phi_std'], context['beta_std']], weights['phi']),
            ('mass', 'phi_logm', 'm_eff', [1, 2], [context['phi_std'], context['logm_std']], weights['mass']),
        ]:
            eig = helper._eigvecs_from_covariance(samples[:, columns]/scales)
            row[prefix+'_precision_axis'] = helper._canonicalize_sign(eig['precision_major_eigenvector'], direction)
            row[plane+'_condition_number'] = eig['condition_number']
            for suffix, key in [('precision_axis', 'precision_major_eigenvector'),
                                ('covariance_major_axis', 'covariance_major_eigenvector')]:
                row[target+'_alignment_with_'+suffix] = helper.alignment(eig[key], direction)
        records.append(row)
    return {'n': len(records), 'records': records, 'summary': helper._summarize_records(records),
            'definitions': definitions, 'context': context, 'scope': 'All matched raw three-dimensional posteriors.'}


def standardize_fit(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = np.mean(x, axis=0)
    scale = np.std(x, axis=0)
    scale = np.where(scale > 0.0, scale, 1.0)
    return mean, scale


def fit_linear_map(train_x: np.ndarray, train_y: np.ndarray) -> dict[str, np.ndarray]:
    x_mean, x_scale = standardize_fit(train_x)
    y_mean, y_scale = standardize_fit(train_y)
    xz = (train_x - x_mean) / x_scale
    yz = (train_y - y_mean) / y_scale
    design = np.column_stack([np.ones(xz.shape[0]), xz])
    coef, *_ = np.linalg.lstsq(design, yz, rcond=None)
    return {"x_mean": x_mean, "x_scale": x_scale, "y_mean": y_mean, "y_scale": y_scale, "coef": coef}


def apply_linear_map(values: np.ndarray, mapping: dict[str, np.ndarray]) -> np.ndarray:
    original_shape = values.shape
    flat = values.reshape(-1, original_shape[-1])
    xz = (flat - mapping["x_mean"]) / mapping["x_scale"]
    design = np.column_stack([np.ones(xz.shape[0]), xz])
    yz = design @ mapping["coef"]
    mapped = yz * mapping["y_scale"] + mapping["y_mean"]
    return mapped.reshape(*original_shape[:-1], mapped.shape[-1])
