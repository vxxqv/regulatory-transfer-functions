"""Summarize paired simulation comparisons and the archived CD4 contrast."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd
from scipy.stats import binomtest, false_discovery_control

from analyses.response_simulation.run_production import EXTENSION, OUT, ROOT, digest, specifications, validate_rows

METRICS = ['selection_error', 'rank_rho', 'mse', 'coverage', 'interval_width',
           'supported_fraction', 'confounder_rho']
DIAGNOSTICS = ['true_mean_module_js', 'observed_mean_module_js', 'zero_observed_programmes']
ARCHIVED = ROOT / 'analyses/score_benchmark/results/paired_bootstrap.npz'
ARCHIVED_SHA256 = '9f1f8e8eedbc7a89dfa6f63ae48e0376d3d9cd3c672e9ea9b646c968aff9dea5'


def summary(values, indices):
    raw = np.asarray(values, dtype=float)
    valid = np.isfinite(raw)
    n = int(valid.sum())
    if not n:
        return dict(n=0, estimate=np.nan, ci_low=np.nan, ci_high=np.nan, mcse=np.nan), None
    arr = raw[valid]
    if indices.shape[1] != n:
        raise ValueError('Resampling indices do not match complete values')
    draws = np.mean(arr[indices], axis=1)
    limits = np.quantile(draws, [.025, .975]) if n > 1 else [np.nan, np.nan]
    return dict(n=n, estimate=arr.mean(), ci_low=limits[0], ci_high=limits[1],
                mcse=arr.std(ddof=1)/np.sqrt(n) if n > 1 else np.nan), draws


def centred_p(bootstrap, observed):
    deviation = np.abs(bootstrap - observed)
    return float((1 + np.count_nonzero(deviation >= abs(observed) - 1e-14)) / (1 + len(bootstrap)))


def two_holm(p):
    p = np.asarray(p, dtype=float)
    if len(p) != 2 or not np.all(np.isfinite(p)):
        return np.full(2, np.nan)
    idx = np.argsort(p)
    q = np.empty_like(p)
    q[idx] = np.minimum(1., np.maximum.accumulate(p[idx] * [2., 1.]))
    return q


def scenario_tables(frame, cfg, extension):
    performance, contrasts, diagnostics = [], [], []
    primary_effect, primary_draws, primary_mcse = [], [], []
    input_columns = ['family', 'severity', 'method', 'metric']
    methods = cfg['methods']
    primary = cfg['primary_candidate']
    comparator = cfg['primary_comparator']
    resamples = extension['resamples']
    rng = np.random.default_rng(extension['resample_seed'])
    for family in cfg['simulation']['families']:
        for severity in cfg['simulation']['severities']:
            subset = frame.loc[frame.family.eq(family) & frame.severity.eq(severity)]
            indices_by_n = {}

            def indices(n):
                if not n:
                    return np.zeros((0, 0), dtype=int)
                if n not in indices_by_n:
                    indices_by_n[n] = rng.integers(0, n, size=(resamples, n))
                return indices_by_n[n]

            method_rows = {m: subset[subset.method.eq(m)].sort_values('replicate') for m in methods}
            reference = method_rows[comparator]
            for method, rows in method_rows.items():
                for metric in METRICS:
                    value = rows[metric].where(rows.status.eq('complete')).to_numpy()
                    s, _ = summary(value, indices(np.isfinite(value).sum()))
                    record = dict(zip(input_columns, [family, severity, method, metric]))
                    performance.append(dict(**record, planned=extension['replicates'],
                                            fit_failures=int(rows.status.ne('complete').sum()), **s))
                if method == comparator:
                    continue
                both = rows.status.eq('complete').to_numpy() & reference.status.eq('complete').to_numpy()
                difference = np.where(both, reference.selection_error.to_numpy() - rows.selection_error.to_numpy(), np.nan)
                s, draws = summary(difference, indices(np.isfinite(difference).sum()))
                estimate = s.pop('estimate')
                p = centred_p(draws, estimate) if s['n'] > 1 else np.nan
                contrasts.append(dict(family=family, severity=severity, method=method, comparator=comparator,
                                      metric='selection_error', improvement=estimate, **s, p_two_sided=p))
                if method == primary and family != 'null_observability':
                    primary_effect.append(estimate)
                    primary_draws.append(draws)
                    primary_mcse.append(s['mcse'])
            if family in cfg['simulation']['detection_families']:
                for metric in DIAGNOSTICS:
                    value = reference[metric].to_numpy()
                    s, _ = summary(value, indices(np.isfinite(value).sum()))
                    diagnostics.append(dict(family=family, severity=severity, metric=metric, **s))
    results = pd.DataFrame(contrasts)
    results['q_bh'] = np.nan
    for group in [results.method.eq(primary), results.method.ne(primary)]:
        active = group & results.p_two_sided.notna()
        if active.any():
            results.loc[active, 'q_bh'] = false_discovery_control(results.loc[active, 'p_two_sided'])
    complete_design = bool(results.loc[results.method.eq(primary) & results.family.ne('null_observability'), 'n'].eq(extension['replicates']).all())
    if len(primary_effect) != 22:
        raise ValueError('Expected 22 nonconstant scenarios')
    pooled = dict(estimate=np.nan, ci_low=np.nan, ci_high=np.nan, mcse=np.nan, p_two_sided=np.nan,
                  complete_design=complete_design, eligible_scenarios=len(primary_effect),
                  paired_datasets=int(results.loc[results.method.eq(primary) & results.family.ne('null_observability'), 'n'].sum()))
    if all(x is not None for x in primary_draws):
        draws = np.stack(primary_draws).mean(axis=0)
        estimate = np.mean(primary_effect)
        lo, hi = np.quantile(draws, [.025, .975])
        pooled.update(estimate=estimate, ci_low=lo, ci_high=hi,
                      mcse=np.linalg.norm(primary_mcse)/len(primary_effect),
                      p_two_sided=centred_p(draws, estimate))
    return pd.DataFrame(performance), results, pd.DataFrame(diagnostics), pooled


def primary_table(cfg, extension, pooled):
    if hashlib.sha256(ARCHIVED.read_bytes()).hexdigest() != ARCHIVED_SHA256:
        raise ValueError('Archived CD4 bootstrap checksum mismatch')
    ridge = cfg['methods'].index(cfg['primary_comparator'])
    candidate = cfg['methods'].index(cfg['primary_candidate'])
    with np.load(ARCHIVED) as archive:
        obs = archive['observed']
        boot = archive['estimates']
        real_est = (obs[ridge, :, 1] - obs[candidate, :, 1]).mean()
        real_boot = (boot[:, ridge, :, 1] - boot[:, candidate, :, 1]).mean(axis=1)
    lo, hi = np.quantile(real_boot, [.025, .975])
    frame = pd.DataFrame([
        dict(endpoint='known_truth_selection_error', **pooled, paired_targets=np.nan,
             planned_datasets=22*extension['replicates'], resamples=extension['resamples'],
             margin=cfg['simulation']['practical_margin'], evidence='prospective_simulation'),
        dict(endpoint='CD4_held_state_prioritisation', estimate=real_est, ci_low=lo, ci_high=hi,
             mcse=np.nan, p_two_sided=centred_p(real_boot, real_est), complete_design=True,
             paired_targets=4399, paired_datasets=np.nan, eligible_scenarios=np.nan,
             planned_datasets=np.nan, resamples=len(real_boot), margin=cfg['real_comparison']['practical_margin'],
             evidence='previously_evaluated_fixed_score_CD4_bootstrap')
    ])
    frame['p_holm'] = two_holm(frame.p_two_sided) if pooled['complete_design'] else np.nan
    frame['candidate_exceeds_margin'] = frame.complete_design & frame.ci_low.gt(frame.margin) & frame.p_holm.lt(.05)
    frame['upper_ci_below_margin'] = frame.ci_high.lt(frame.margin)
    return frame


def main():
    cfg, jobs = specifications()
    extension = json.loads(EXTENSION.read_text())
    source = OUT / 'all_simulation_results.parquet'
    receipt = json.loads((OUT/'completion.json').read_text())
    actual_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    if actual_hash != receipt['results_sha256']:
        raise ValueError('Production results checksum mismatch')
    data = pd.read_parquet(source)
    lock_hash = digest(EXTENSION)
    grouped = data.groupby('seed', sort=False)
    if set(grouped.groups) != {j[3] for j in jobs}:
        raise ValueError('Incomplete production seed inventory')
    for job in jobs:
        validate_rows(grouped.get_group(job[3]), job, cfg['methods'], lock_hash)
    performance, contrasts, diagnostics, pooled = scenario_tables(data, cfg, extension)
    primary = primary_table(cfg, extension, pooled)
    performance.to_csv(OUT/'scenario_performance.csv', index=False)
    contrasts.to_csv(OUT/'scenario_contrasts.csv', index=False)
    diagnostics.to_csv(OUT/'detection_diagnostics.csv', index=False)
    primary.to_csv(OUT/'primary_comparisons.csv', index=False)
    resources = data.drop_duplicates('seed').groupby(['family', 'severity'], sort=False).agg(
        planned_datasets=('seed', 'size'), failures=('status', lambda x: (x != 'complete').sum()),
        median_dataset_seconds=('dataset_seconds', 'median'), sum_dataset_seconds=('dataset_seconds', 'sum'),
        maximum_worker_rss_after_bytes=('worker_rss_after_bytes', 'max')).reset_index()
    bounds = [binomtest(int(x.failures), int(x.planned_datasets)).proportion_ci(method='exact')
              for x in resources.itertuples()]
    resources['failure_rate'] = resources.failures/resources.planned_datasets
    resources['failure_ci_low'] = [b.low for b in bounds]
    resources['failure_ci_high'] = [b.high for b in bounds]
    resources.to_csv(OUT/'scenario_resources.csv', index=False)
    print(primary.to_string(index=False))


if __name__ == '__main__':
    main()
