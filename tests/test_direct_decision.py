import numpy as np

from analyses.direct_decision import run


def test_other_conditions_are_the_only_source_features():
    log_count = np.log1p([[0, 3, 7], [1, 2, 0]])
    cis = np.array([[1., 2., 3.], [2., 4., 8.]])
    expr = np.array([[2., 3., 6.], [4., 9., 1.]])
    before = run.source_features(log_count, cis, expr)
    np.testing.assert_allclose(before[0, 0], [(np.log(4) + np.log(8)) / 2,
                               np.log(8) - np.log(4), 0., 2.5, 4.5])
    for held in range(3):
        raw2, cis2, expr2 = (a.copy() for a in (log_count, cis, expr))
        raw2[0, held], cis2[0, held], expr2[0, held] = 822., 931., 126.
        np.testing.assert_array_equal(before[0, held],
                                      run.source_features(raw2, cis2, expr2)[0, held])


def test_tied_cutoff_and_weighted_reselection():
    scores = np.array([.9, .8, .8, .1])
    weights = np.array([1, 2, 1, 0])
    levels = np.unique(-scores, return_inverse=True)[1]
    credit = run.fractional_selection(levels, weights, 2.)
    np.testing.assert_allclose(credit, [1., 2 / 3, 1 / 3, 0.])
    assert abs(credit @ np.array([1, 0, 1, 0]) / 2. - 2 / 3) < 1e-13
    chance = run.fractional_selection(np.zeros(4, dtype=int), weights, 1.5)
    np.testing.assert_allclose(chance, weights * 1.5 / 4.)


def test_training_only_smoothing():
    training_zeros = np.array([0] * 12 + [1] * 2)
    events = np.array([0] * 9 + [1] * 5)
    prevalence, conditional, counts = run.history_probabilities(training_zeros, events,
                                                                 np.array([0, 1, 2]))
    np.testing.assert_allclose(prevalence, 5.5 / 15)
    np.testing.assert_allclose(conditional, [3.5 / 13, 5.5 / 15, 5.5 / 15])
    np.testing.assert_array_equal(counts, [12, 2, 0])


def test_fold_exclusion_and_held_response_invariance():
    rng = np.random.default_rng(101)
    n = 60
    counts = rng.integers(0, 4, size=(n, 3))
    cis = rng.uniform(size=(n, 3))
    expr = rng.uniform(size=(n, 3))
    folds = np.arange(n) % 3
    ids = np.arange(n).astype(str)
    states = ['first', 'second', 'third']
    p, _, checks = run.cross_fit(ids, folds, states, np.log1p(counts), cis, expr)
    for a in checks:
        assert a['training_targets'] + a['test_targets'] == n
        assert a['overlap_targets'] == 0
    counts[0, 1] = 1000
    cis[0, 1] = 100.
    expr[0, 1] = 200.
    q, _, _ = run.cross_fit(ids, folds, states, np.log1p(counts), cis, expr)
    np.testing.assert_allclose(p[0, 1], q[0, 1], atol=1e-12, rtol=0.)
    assert np.isfinite(p).all() and ((0 < p) & (p < 1)).all()


def test_gate_is_state_specific_without_substitution():
    assert not run.eligible(19, 201)
    assert not run.eligible(190, 201)
    assert run.eligible(20, 201)
    assert run.eligible(181, 201)
