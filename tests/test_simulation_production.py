import json

import numpy as np
import pandas as pd
import pytest

from analyses.response_simulation.run_production import EXTENSION, OUT, digest, specifications, validate_rows
from analyses.response_simulation.run_simulation import generate
from analyses.response_simulation.summarize_production import centred_p, summary, two_holm
from src.models.response_scoring import crossfit
from threadpoolctl import threadpool_limits


def test_seed_inventory_and_checksum_gate():
    cfg, jobs = specifications()
    extension = json.loads(EXTENSION.read_text())
    assert len(jobs) == len(set(j[3] for j in jobs)) == 960
    assert extension['replicates'] == cfg['simulation']['minimum_replicates'] == 40
    assert jobs[0][:3] == (0, 'null_observability', 'baseline')
    assert jobs[-1][3] == cfg['simulation']['production_seed'] + 3900 + 23
    assert digest(OUT/'production_freeze.json') == extension['pilot_lock_sha256']


def test_paired_bootstrap_and_multiplicity():
    values = [0.125, np.nan, -0.25]
    indices = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    result, distribution = summary(values, indices)
    np.testing.assert_allclose(distribution, [0.125, -0.0625, -0.0625, -0.25])
    assert result['n'] == 2 and result['estimate'] == -0.0625
    assert result['mcse'] == pytest.approx(.1875)
    assert centred_p(distribution, -.0625) == .6
    assert centred_p(np.zeros(50), 0) == 1.
    np.testing.assert_allclose(two_holm([.032, .004]), [.032, .008])


def test_published_denominators_and_pooled_effect():
    cfg, jobs = specifications()
    frame = pd.read_parquet(OUT/'all_simulation_results.parquet')
    key = ['seed', 'method']
    assert len(frame) == 5760 and not frame.duplicated(key).any()
    assert (set(frame.seed) == {j[3] for j in jobs}
            and set(frame.method) == set(cfg['methods']))
    nulls = frame.family.eq('null_observability')
    assert frame.loc[nulls, ['rank_rho', 'selection_error']].isna().all().all()
    contrasts = pd.read_csv(OUT/'scenario_contrasts.csv')
    q_tests = contrasts.loc[contrasts.method.eq('calibrated_hgb') & ~contrasts.family.eq('null_observability')]
    assert len(q_tests) == 22 and q_tests.q_bh.notna().sum() == q_tests.p_two_sided.notna().sum()
    metric = frame.pivot(index=['family', 'severity', 'seed'], columns='method', values='selection_error')
    differences = metric.ridge - metric.calibrated_hgb
    scenario_means = differences.groupby(['family', 'severity']).mean().dropna()
    primary = pd.read_csv(OUT/'primary_comparisons.csv').set_index('endpoint')
    estimate = primary.loc['known_truth_selection_error']
    assert estimate.estimate == pytest.approx(scenario_means.groupby(level='family').mean().mean())
    assert int(estimate.paired_datasets) == int(differences.count())
    assert estimate.ci_low <= estimate.estimate <= estimate.ci_high
    assert primary.loc['CD4_held_state_prioritisation', 'estimate'] == pytest.approx(-.03933276213199951)
    np.testing.assert_allclose(two_holm(primary.p_two_sided), primary.p_holm)


def test_known_null_and_covariate_shift_samples():
    cfg, jobs = specifications()
    archived = pd.read_parquet(OUT/'all_simulation_results.parquet')
    for family in ('null_observability', 'covariate_shift', 'composition_change'):
        job = next(j for j in jobs if j[0] == 7 and j[1] == family and j[2] == 'stress')
        rep, family, severity, seed = job
        f, diagnostics = generate(family, severity, seed, cfg['simulation']['targets'], cfg['simulation']['gene_count'])
        rows = archived.query('seed == @seed')
        validate_rows(rows, job, cfg['methods'], digest(EXTENSION))
        if rows.status.eq('failed').any():
            assert rows.error.ne('').all()
            continue
        use = f[f.evaluation_row].copy()
        assert set(rows.evaluated_targets) == {use.target.nunique()}
        assert set(rows.evaluated_rows) == {len(use)}
        if family == 'null_observability':
            assert use.latent_truth.nunique() == 1
            assert rows.selection_error.isna().all()
        else:
            # Independent slow reference for the raw bottom-decile error.
            e = []
            for _, state in use.groupby('state'):
                k = int(np.ceil(len(state)*.1))
                selected = state.sort_values(['distal_count', 'target']).head(k).target
                truth = state.sort_values(['latent_truth', 'target']).head(k).target
                e.append(1. - len(set(selected) & set(truth))/k)
            assert rows.loc[rows.method.eq('raw'), 'selection_error'].iloc[0] == pytest.approx(np.mean(e))
        if family == 'composition_change':
            assert rows.true_mean_module_js.iloc[0] == pytest.approx(diagnostics['true_mean_module_js'])


def test_replay_one_paired_dataset():
    cfg, jobs = specifications()
    rep, family, severity, seed = next(
        j for j in jobs if j[:3] == (17, 'guide_error', 'stress'))
    frame, _ = generate(family, severity, seed, cfg['simulation']['targets'], cfg['simulation']['gene_count'])
    with threadpool_limits(limits=1):
        scores, _ = crossfit(frame, folds=cfg['simulation_folds'], seed=cfg['seed'])
    saved = pd.read_parquet(OUT/'all_simulation_results.parquet', filters=[('seed', '==', seed)]).set_index('method')
    joined = scores.merge(frame[['target', 'state', 'latent_truth']], on=['target', 'state'], validate='many_to_one')
    for method in [cfg['primary_comparator'], cfg['primary_candidate']]:
        fit = joined[joined.method.eq(method)]
        errors = []
        for _, sub in fit.groupby('state'):
            k = int(np.ceil(.1*len(sub)))
            selected = sub.sort_values(['score', 'target']).head(k).target
            truth = sub.sort_values(['latent_truth', 'target']).head(k).target
            errors.append(len(set(selected)-set(truth))/k)
        assert np.mean(errors) == pytest.approx(saved.at[method, 'selection_error'])
        assert np.mean((fit.observed_log_burden-fit.prediction)**2) == pytest.approx(saved.at[method, 'mse'])
    c = joined[joined.method.eq(cfg['primary_candidate'])]
    v = c.observed_log_burden.between(c.lower_log_burden, c.upper_log_burden)
    failed_ids = set(c.loc[~v, 'target'])
    coverage = 1.-len(failed_ids)/c.target.nunique()
    assert coverage == pytest.approx(saved.at[cfg['primary_candidate'], 'coverage'])
