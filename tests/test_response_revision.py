from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from scipy.stats import rankdata

from analyses.score_benchmark.run_analysis import METHODS, STATES, weighted_percentile, evaluate

ROOT = Path(__file__).resolve().parents[1]


def test_weighted_ranks_equal_explicit_target_resampling():
    values = np.array([2., 1., 1., 4.])
    weights = np.array([2, 1, 3, 0])
    expanded = np.repeat(values, weights)
    for i in np.flatnonzero(weights):
        expected = (np.sum(expanded < values[i]) + .5*np.sum(expanded == values[i]))/len(expanded)
        assert weighted_percentile(values, weights)[i] == pytest.approx(expected)


def test_selection_recomputes_and_respects_target_budget():
    scores = np.tile(np.arange(20.)[None, :, None], (6, 1, 3))
    outcomes = np.tile(np.arange(20.)[:, None, None], (1, 3, 2))
    weights = np.ones(20)
    values, selected = evaluate(scores, outcomes, weights)
    assert np.all(selected.sum(axis=1) == 2)
    assert np.all(values == .5)
    weights[:2] = 0; weights[2:4] = 2
    values2, selected2 = evaluate(scores, outcomes, weights)
    assert np.all(selected2.sum(axis=1) == 2)
    assert np.all(values2 == 2)


def test_exact_midrank_sums_use_target_order_at_the_cutoff():
    one = np.column_stack([np.arange(7), [2, 1, 0, 3, 4, 5, 6], np.arange(7)])
    scores = np.broadcast_to(one, (6, 7, 3))
    outcomes = np.zeros((7, 3, 2))
    for weights in [np.ones(7, dtype=int), np.array([2, 0, 2, 1, 1, 1, 0])]:
        _, selected = evaluate(scores, outcomes, weights)
        ids = np.repeat(np.arange(7), weights)
        doubled = []
        for state in [0, 1]:
            values = one[ids, state]
            doubled.append(np.array([2*(values < v).sum() + (values == v).sum() for v in values]))
        order = np.lexsort((ids, np.sum(doubled, axis=0)))
        chosen = ids[order[0]]
        assert np.all(selected[:, chosen, 2] == 1)
    assert evaluate(scores, outcomes, np.ones(7, dtype=int))[1][0, 0, 2] == 1


def test_corrected_cd4_draw_against_expanded_target_ranks():
    base = ROOT/'analyses/score_benchmark'
    with np.load(base/'results/paired_bootstrap.npz') as f, np.load(base/'historical_floating_ranks/paired_bootstrap.npz') as h:
        updated, old = f['estimates'], h['estimates']
    changes = np.any(np.abs(updated-old) > 1e-12, axis=(1, 2, 3))
    index = int(np.flatnonzero(changes)[0])
    p = pd.read_parquet(ROOT/'analyses/response_calibration/results/all_method_scores.parquet')
    counts = p[p.method.eq('raw')].groupby('target').state.nunique()
    targets = sorted(counts[counts.eq(3)].index)
    rng = np.random.default_rng(20261205)
    for _ in range(index+1):
        sample = rng.integers(len(targets), size=len(targets))

    def matrix(method, name):
        return p[p.method.eq(method)].pivot(index='target', columns='state', values=name).loc[targets, STATES].to_numpy()

    raw = matrix('raw', 'observed_log_burden')
    adj = matrix('ridge', 'residual')
    adj /= adj.std(axis=0, ddof=1)
    budget = (len(targets)+9)//10
    for mi, method in enumerate(METHODS):
        doubled = (2 * rankdata(matrix(method, 'score')[sample], axis=0, method='average')).astype(int)
        for si in range(3):
            keys = doubled[:, np.arange(3) != si].sum(axis=1)
            chosen = sample[np.lexsort((sample, keys))[:budget]]
            expected = [raw[chosen, si].mean(), adj[chosen, si].mean()]
            np.testing.assert_allclose(updated[index, mi, si], expected, rtol=0, atol=1e-13)


def test_historical_predictions_reused_exactly():
    result = ROOT/'analyses/response_calibration/results/all_method_scores.parquet'
    if not result.exists():
        pytest.skip('Saved comparison is not installed')
    p = pd.read_parquet(result).query("method == 'historical_hgb'").sort_values('row')
    original = pd.read_parquet(ROOT/'analyses/primary/results/transfer_phenotypes.parquet')
    np.testing.assert_array_equal(p.prediction.to_numpy(), original.expected_log1p_n_downstream.to_numpy())


def test_calibration_never_uses_test_targets():
    path = ROOT/'analyses/response_calibration/results/fold_manifest.parquet'
    if not path.exists():
        pytest.skip('Fold manifest is not installed')
    for row in pd.read_parquet(path).itertuples():
        train, test, calibration = map(lambda s:set(s.split(';')), [row.training_target_ids, row.test_target_ids, row.calibration_target_ids])
        assert not train & test
        assert calibration <= train
        assert not calibration & test
