"""Compare exact held-state ranks to the archived floating-rank bootstrap."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd

from analyses.score_benchmark.run_analysis import METHODS, OUT, ROOT, STATES, evaluate

HISTORY = OUT.parent / 'historical_floating_ranks'
SIM = ROOT / 'analyses/response_simulation/results'
OLD_DRAW_HASH = '9f1f8e8eedbc7a89dfa6f63ae48e0376d3d9cd3c672e9ea9b646c968aff9dea5'
CHANGED = ['held_state_performance.csv', 'paired_method_differences.csv', 'paired_bootstrap.npz', 'summary.json']
UNCHANGED = ['all_target_selections.parquet', 'matched_permutations.parquet', 'state_permutation_tests.csv',
             'matching_diagnostics.csv', 'permutation_diagnostics.csv']


def digest(path):
    data = path.read_bytes()
    if path.suffix in ['.json', '.csv', '.py']:
        data = data.replace(b'\r\n', b'\n')
    return hashlib.sha256(data).hexdigest()


def freeze_history():
    HISTORY.mkdir(exist_ok=True)
    for name in CHANGED + ['primary_comparisons.csv']:
        old = HISTORY / name
        canonical = (SIM if name == 'primary_comparisons.csv' else OUT) / name
        if not old.exists():
            shutil.copyfile(canonical, old)
    if digest(HISTORY / 'paired_bootstrap.npz') != OLD_DRAW_HASH:
        raise RuntimeError('Expected the verified pre-correction CD4 draws')


def refresh_coprimary(receipt):
    from analyses.response_simulation.run_production import EXTENSION, specifications
    from analyses.response_simulation.summarize_production import primary_table

    source = HISTORY / 'primary_comparisons.csv'
    if digest(source) != receipt['historical_coprimary_table_sha256']:
        raise ValueError('Historical comparison checksum mismatch')
    historical = pd.read_csv(source, float_precision='round_trip').set_index('endpoint')
    old_sim = historical.loc['known_truth_selection_error']
    keys = ['estimate', 'ci_low', 'ci_high', 'mcse', 'p_two_sided', 'complete_design',
            'eligible_scenarios', 'paired_datasets']
    cfg, _ = specifications()
    extension = json.loads(EXTENSION.read_text())
    primary = primary_table(cfg, extension, old_sim[keys].to_dict())
    path = SIM / 'primary_comparisons.csv'
    primary.to_csv(path, index=False, lineterminator='\n')
    receipt['corrected_coprimary_table_sha256'] = digest(path)
    receipt['coprimary_reconstruction'] = 'Reused the historical simulation endpoint and corrected fixed-score CD4 draws.'


def run():
    receipt_path = OUT / 'rank_tie_correction.json'
    if receipt_path.exists():
        receipt = json.loads(receipt_path.read_text())
        for folder, source in [(HISTORY, 'original_hashes'), (OUT, 'corrected_hashes'), (OUT, 'unchanged_hashes')]:
            if any(digest(folder / filename) != expected for filename, expected in receipt[source].items()):
                raise RuntimeError(f'Files differ from their audit: {source}')
        if digest(SIM/'all_simulation_results.parquet') != receipt['prior_simulation_result_sha256']:
            raise RuntimeError('Simulation results differ from the pre-correction archive')
        if 'corrected_coprimary_table_sha256' not in receipt:
            refresh_coprimary(receipt)
            receipt_path.write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8', newline='\n')
        if digest(SIM/'primary_comparisons.csv') != receipt['corrected_coprimary_table_sha256']:
            raise RuntimeError('Corrected primary comparison differs from its audit')
        print('Verified corrected CD4 selections. No resampling needed.')
        return
    freeze_history()
    score_file = ROOT / 'analyses/response_calibration/results/all_method_scores.parquet'
    source_hash = digest(score_file)
    old_hashes = {k: digest(HISTORY / k) for k in CHANGED}
    conserved = {k: digest(OUT / k) for k in UNCHANGED}
    frame = pd.read_parquet(score_file)
    complete = frame.loc[frame.method.eq('raw')].groupby('target').state.nunique()
    targets = sorted(complete[complete.eq(3)].index)
    n = len(targets)
    if n != 4399:
        raise ValueError('Unexpected target inventory')

    def rect(method, col):
        return frame.loc[frame.method.eq(method)].pivot(index='target', columns='state', values=col).loc[targets, STATES].to_numpy()

    scores = np.stack([rect(m, 'score') for m in METHODS])
    adjusted = rect('ridge', 'residual')
    adjusted /= adjusted.std(axis=0, ddof=1)
    outcomes = np.stack([rect('raw', 'observed_log_burden'), adjusted], axis=2)
    observed_new, selection = evaluate(scores, outcomes, np.ones(n, dtype=int))
    prior_selections = pd.read_parquet(OUT / 'all_target_selections.parquet')
    for m, method in enumerate(METHODS):
        saved = prior_selections.loc[prior_selections.method.eq(method)].pivot(
            index='target', columns='held_state', values='selected').loc[targets, STATES]
        if not np.array_equal(saved.to_numpy(), selection[m].astype(bool)):
            raise RuntimeError('Observed CD4 target membership changed; matched tests need reconstruction')
    with np.load(HISTORY/'paired_bootstrap.npz') as saved:
        observed = saved['observed']
        previous = saved['estimates']
    np.testing.assert_allclose(observed_new, observed, rtol=0, atol=1e-13)
    rng = np.random.default_rng(20261205)
    estimates = np.empty_like(previous)
    for b in range(len(estimates)):
        counts = np.bincount(rng.integers(n, size=n), minlength=n)
        estimates[b] = evaluate(scores, outcomes, counts)[0]
    np.savez_compressed(OUT / 'paired_bootstrap.npz', estimates=estimates, observed=observed)
    rows = []
    perf = pd.read_csv(HISTORY / 'held_state_performance.csv', float_precision='round_trip')
    for mi, method in enumerate(METHODS):
        for si, state in enumerate(STATES):
            for oi, metric in enumerate(['log_burden', 'ridge_adjusted_burden']):
                val = estimates[:, mi, si, oi]
                old = previous[:, mi, si, oi]
                delta = np.abs(val - old)
                keep = perf.method.eq(method) & perf.held_state.eq(state) & perf.metric.eq(metric)
                old_row = perf.loc[keep].iloc[0]
                low, high = np.quantile(val, [.025, .975])
                perf.loc[keep, ['ci_low', 'ci_high']] = [low, high]
                rows.append(dict(method=method, held_state=state, metric=metric, targets=n,
                                 selected=440, observed_membership_changes=0, bootstrap_replicates=len(val),
                                 changed_bootstrap_means_above_1e_minus12=int(np.sum(delta > 1e-12)),
                                 max_absolute_bootstrap_mean_change=float(delta.max()), estimate=observed[mi, si, oi],
                                 old_ci_low=old_row.ci_low, old_ci_high=old_row.ci_high, ci_low=low, ci_high=high))
    perf.to_csv(OUT / 'held_state_performance.csv', index=False, lineterminator='\n')
    pd.DataFrame(rows).to_csv(OUT / 'rank_tie_by_method.csv', index=False, lineterminator='\n')
    eff = pd.read_csv(HISTORY / 'paired_method_differences.csv', float_precision='round_trip')
    source_effects = []
    for mi, method in enumerate(METHODS):
        for oi, metric in enumerate(['log_burden', 'ridge_adjusted_burden']):
            delta = (estimates[:, 3, :, oi] - estimates[:, mi, :, oi]).mean(axis=1)
            loc = eff.method.eq(method) & eff.metric.eq(metric)
            old_row = eff.loc[loc].iloc[0]
            low, high = np.quantile(delta, [.025, .975])
            eff.loc[loc, ['ci_low', 'ci_high']] = [low, high]
            source_effects.append(dict(method=method, metric=metric, estimate=old_row.improvement,
                                       old_ci_low=old_row.ci_low, old_ci_high=old_row.ci_high,
                                       ci_low=low, ci_high=high))
    eff.to_csv(OUT / 'paired_method_differences.csv', index=False, lineterminator='\n')
    pd.DataFrame(source_effects).to_csv(OUT/'rank_tie_paired_contrasts.csv', index=False, lineterminator='\n')
    key = eff.method.eq('calibrated_hgb') & eff.metric.eq('ridge_adjusted_burden')
    old_summary = json.loads((HISTORY / 'summary.json').read_text())
    old_summary.pop('seconds', None)
    old_summary.update(primary_comparison=eff.loc[key].iloc[0].to_dict(),
                       rank_ties='Integer doubled midranks summed over training states; ties use ascending target identifier.',
                       status='previously_evaluated_CD4_fixed_score_comparison',
                       confirmatory_family_status='joint_results_in_analyses/response_simulation/results/primary_comparisons.csv')
    (OUT / 'summary.json').write_text(json.dumps(old_summary, indent=2) + '\n', encoding='utf-8', newline='\n')
    hashes = {k: digest(OUT / k) for k in CHANGED}
    if any(digest(OUT/k) != raw for k, raw in conserved.items()):
        raise RuntimeError('Observed selection or matched tests unexpectedly changed')
    receipt = dict(reason='Binary floating rounding of exact ties at a weighted two-condition rank cutoff.',
                   frozen_scores_sha256=source_hash, original_draws_sha256=OLD_DRAW_HASH,
                   original_hashes=old_hashes, corrected_hashes=hashes, unchanged_hashes=conserved,
                   hash_convention='SHA-256, LF for text, bytes for binary',
                   historical_coprimary_table_sha256=digest(HISTORY/'primary_comparisons.csv'),
                   targets=n, methods=len(METHODS), states=3, observed_method_state_membership_changes=0,
                   bootstrap_draws=len(estimates), bootstrap_seed=20261205, model_refits=0,
                   permutation_recomputations=0, permutation_reason='Every observed selection is identical.',
                   prior_simulation_result_sha256=digest(SIM / 'all_simulation_results.parquet'))
    refresh_coprimary(receipt)
    receipt_path.write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8', newline='\n')
    print(eff.loc[eff.method.eq('calibrated_hgb')].to_string(index=False))


if __name__ == '__main__':
    run()
