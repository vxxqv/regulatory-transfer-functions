"""Fixed-score prioritisation with paired target resampling."""
from pathlib import Path
import json
import time

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'analyses/score_benchmark/results'
STATES = ['Rest', 'Stim8hr', 'Stim48hr']
METHODS = ['raw', 'state', 'efficacy', 'ridge', 'historical_hgb', 'calibrated_hgb']


def weighted_percentile(values, weights):
    unique, inverse = np.unique(values, return_inverse=True)
    mass = np.bincount(inverse, weights=weights, minlength=len(unique))
    return ((np.cumsum(mass) - .5 * mass) / weights.sum())[inverse]


def doubled_midranks(values, counts):
    _, inverse = np.unique(values, return_inverse=True)
    mass = np.zeros(int(inverse.max()) + 1, dtype=np.int64)
    np.add.at(mass, inverse, counts)
    return (2 * np.cumsum(mass) - mass)[inverse]


def evaluate(scores, outcomes, weights):
    """Select held-state outcomes. The target axis must be in identifier order."""
    n = scores.shape[1]
    w = np.asarray(weights)
    if w.shape != (n,) or not np.isfinite(w).all() or (w < 0).any() or np.any(w != np.floor(w)):
        raise ValueError('Bootstrap counts must be nonnegative integers, one per target')
    weights = w.astype(np.int64)
    total = int(weights.sum())
    if total < 1:
        raise ValueError('At least one target must be sampled')
    means = np.empty((len(METHODS), 3, 2))
    selected = np.zeros((len(METHODS), n, 3))
    budget = (total + 9) // 10
    for m in range(len(METHODS)):
        ranks = np.column_stack([doubled_midranks(scores[m, :, h], weights) for h in range(3)])
        for h in range(3):
            training_rank = ranks[:, np.arange(3) != h].sum(axis=1)
            order = np.argsort(training_rank, kind='stable')
            allocated = np.minimum(weights[order], np.maximum(0, budget - np.r_[0, np.cumsum(weights[order])[:-1]]))
            selected[m, order, h] = allocated
            means[m, h] = allocated @ outcomes[order, h] / budget
    return means, selected


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / 'summary.json').exists():
        raise SystemExit('Completed output exists; refusing unneeded rerun.')
    started = time.perf_counter()
    frame = pd.read_parquet(ROOT / 'analyses/response_calibration/results/all_method_scores.parquet')
    source = pd.read_parquet(ROOT / 'analyses/primary/results/transfer_phenotypes.parquet')
    counts = frame.loc[frame.method.eq('raw')].groupby('target').state.nunique()
    targets = np.array(sorted(counts[counts.eq(3)].index))
    assert len(targets) == 4399
    scores = np.stack([frame.loc[frame.method.eq(m)].pivot(index='target', columns='state', values='score').loc[targets, STATES].to_numpy() for m in METHODS])
    raw = frame.loc[frame.method.eq('raw')].pivot(index='target', columns='state', values='observed_log_burden').loc[targets, STATES].to_numpy()
    ridge = frame.loc[frame.method.eq('ridge')].pivot(index='target', columns='state', values='residual').loc[targets, STATES].to_numpy()
    ridge = ridge / ridge.std(axis=0, ddof=1)
    outcomes = np.stack([raw, ridge], axis=2)
    observed, selected = evaluate(scores, outcomes, np.ones(len(targets)))
    rng = np.random.default_rng(20261205)
    boot = np.empty((2000, len(METHODS), 3, 2))
    for b in range(len(boot)):
        weights = np.bincount(rng.integers(len(targets), size=len(targets)), minlength=len(targets))
        boot[b] = evaluate(scores, outcomes, weights)[0]
    np.savez_compressed(OUT / 'paired_bootstrap.npz', estimates=boot, observed=observed)
    rows, selection_rows = [], []
    for m, method in enumerate(METHODS):
        for h, state in enumerate(STATES):
            for k, metric in enumerate(['log_burden', 'ridge_adjusted_burden']):
                low, high = np.quantile(boot[:, m, h, k], [.025, .975])
                rows.append({'method': method, 'held_state': state, 'metric': metric,
                             'targets': len(targets), 'selected_targets': int(selected[m, :, h].sum()),
                             'estimate': observed[m, h, k], 'ci_low': low, 'ci_high': high})
            for t, target in enumerate(targets):
                selection_rows.append({'target': target, 'held_state': state, 'method': method,
                                       'selected': bool(selected[m, t, h]),
                                       'held_log_burden': raw[t, h], 'held_adjusted_burden': ridge[t, h]})
    pd.DataFrame(rows).to_csv(OUT / 'held_state_performance.csv', index=False)
    pd.DataFrame(selection_rows).to_parquet(OUT / 'all_target_selections.parquet', index=False)
    effects = []
    for m, method in enumerate(METHODS):
        for k, metric in enumerate(['log_burden', 'ridge_adjusted_burden']):
            difference = (boot[:, 3, :, k] - boot[:, m, :, k]).mean(axis=1)
            estimate = (observed[3, :, k] - observed[m, :, k]).mean()
            low, high = np.quantile(difference, [.025, .975])
            effects.append({'method': method, 'comparator': 'ridge', 'metric': metric,
                            'improvement': estimate, 'ci_low': low, 'ci_high': high,
                            'fraction_selected_different_from_ridge': float(np.mean(np.sum(np.abs(selected[m]-selected[3]), axis=0)/880))})
    pd.DataFrame(effects).to_csv(OUT / 'paired_method_differences.csv', index=False)
    # State-wise exchangeability checks do not assume independent state outcomes.
    cov = source.rename(columns={'target_contrast': 'target', 'culture_condition': 'state'})
    null_rows, diagnostics = [], []
    for h, state in enumerate(STATES):
        train_states = [s for s in STATES if s != state]
        cc = cov.loc[cov.state.isin(train_states)].groupby('target')[['cis_magnitude', 'target_baseMean']].mean().loc[targets]
        labels = pd.qcut(cc.cis_magnitude, 5, labels=False, duplicates='drop').to_numpy()*5 + pd.qcut(cc.target_baseMean, 5, labels=False, duplicates='drop').to_numpy()
        groups = [np.flatnonzero(labels == lab) for lab in np.unique(labels)]
        diagnostics.append({'held_state': state, 'strata': len(groups), 'singleton_strata': sum(len(g)==1 for g in groups),
                            'smallest_stratum': min(map(len, groups)), 'largest_stratum': max(map(len, groups))})
        contrasts = (selected[3, :, h] - selected[5, :, h]) / selected[3, :, h].sum()
        for b in range(1000):
            permutation = np.arange(len(targets))
            for group in groups:
                permutation[group] = rng.permutation(group)
            null_rows.append({'held_state': state, 'replicate': b,
                              'difference': contrasts @ ridge[permutation, h]})
    nulls = pd.DataFrame(null_rows)
    nulls.to_parquet(OUT / 'matched_permutations.parquet', index=False)
    pd.DataFrame(diagnostics).to_csv(OUT / 'matching_diagnostics.csv', index=False)
    tests = []
    for h, state in enumerate(STATES):
        delta = observed[3, h, 1] - observed[5, h, 1]
        null = nulls.loc[nulls.held_state.eq(state), 'difference'].to_numpy()
        tests.append({'held_state': state, 'difference': delta,
                      'p_absolute_statistic': (1+np.sum(np.abs(null) >= abs(delta)))/(len(null)+1)})
    p = np.array([t['p_absolute_statistic'] for t in tests]); order = np.argsort(p)
    q = np.empty(3); q[order] = np.minimum(1., np.minimum.accumulate((p[order]*3/np.arange(1,4))[::-1])[::-1])
    for t, value in zip(tests, q):
        t['q_bh_three_state_tests'] = value
    pd.DataFrame(tests).to_csv(OUT / 'state_permutation_tests.csv', index=False)
    primary = [d for d in effects if d['method']=='calibrated_hgb' and d['metric']=='ridge_adjusted_burden'][0]
    summary = {'complete_targets': len(targets), 'selected_per_state': 440, 'bootstrap_replicates': len(boot),
               'selection_recomputed_in_bootstrap': True, 'primary_comparison': primary,
               'rank_ties': 'Integer doubled midranks summed over training states; ties use ascending target identifier.',
               'status': 'previously_evaluated_CD4_fixed_score_comparison',
               'confirmatory_family_status': 'joint_results_in_analyses/response_simulation/results/primary_comparisons.csv',
               'inference': 'fixed-score target bootstrap, not model-fit or measurement uncertainty',
               'held_state_scope': 'selection withheld; nuisance models contain other targets in every state',
               'permutation_assumption': 'held-state outcomes exchangeable within quintile intersections of training-state covariates; residual confounding remains possible',
               'seconds': time.perf_counter()-started}
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
