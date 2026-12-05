from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from analyses.score_benchmark.run_analysis import weighted_percentile, evaluate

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
