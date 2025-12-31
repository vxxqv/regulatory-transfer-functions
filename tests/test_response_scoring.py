import numpy as np
import pandas as pd
import pytest

from src.models.response_scoring import conformal_radius, fit_calibrated, prepare, validate, estimator


def example(n=100):
    rng = np.random.default_rng(17)
    target = np.repeat(np.arange(n), 3)
    return pd.DataFrame({'target': target.astype(str), 'state': np.tile(['rest', 'early', 'late'], n),
        'cis_effect': -rng.uniform(.2, 2., n*3), 'expression': rng.uniform(1, 100, n*3),
        'cell_count': rng.integers(200, 1000, n*3), 'guide_count': 2,
        'distal_count': rng.poisson(20, n*3)})


def test_invalid_inputs_fail():
    f = example()
    with pytest.raises(ValueError, match='Duplicate'):
        validate(pd.concat([f, f.iloc[:1]]))
    for col, value in [('distal_count', -.1), ('guide_count', 1.5), ('expression', np.inf), ('target', None)]:
        broken = f.copy()
        if col in ['distal_count', 'guide_count']:
            broken[col] = broken[col].astype(float)
        broken.loc[0, col] = value
        with pytest.raises(ValueError):
            validate(broken)


def test_efficacy_design_is_full_rank_and_matches_independent_solution():
    frame = prepare(example(70))
    model = estimator('efficacy', 17, 0.).fit(frame, frame.outcome)
    transformed = model.named_steps['prepare'].transform(frame)
    design = np.column_stack([np.ones(len(frame)), transformed])
    assert np.linalg.matrix_rank(design) == design.shape[1]
    reference = design @ np.linalg.lstsq(design, frame.outcome, rcond=None)[0]
    np.testing.assert_allclose(model.predict(frame), reference, atol=1e-12, rtol=1e-12)


def test_conformal_order_statistic_includes_finite_sample_correction():
    assert np.isinf(conformal_radius(np.arange(10.)))
    assert conformal_radius(np.arange(20.)) == 19.
    assert conformal_radius(np.arange(100.)) == 95.


def test_calibration_split_and_test_outcomes_are_isolated():
    f = example()
    fitted = fit_calibrated(f, 11)
    assert not set(fitted.fit_targets) & set(fitted.calibration_targets)
    assert set(fitted.fit_targets) | set(fitted.calibration_targets) == set(f.target)
    test = example(5)
    test.target = 'new_' + test.target
    first = fitted.predict(test)
    test.distal_count = 10000
    second = fitted.predict(test)
    assert np.array_equal(first.prediction, second.prediction)
    assert np.array_equal(first.upper_log_burden, second.upper_log_burden)
    assert not np.array_equal(first.score, second.score)


def test_unknown_state_is_flagged_and_zero_response_is_valid():
    f = example()
    fitted = fit_calibrated(f, 8)
    test = example(1)
    test.loc[0, 'state'] = 'unseen'
    test.distal_count = 0
    output = fitted.predict(test)
    assert output.loc[0, 'support_status'] == 'unseen_state'
    assert np.isfinite(output.score).all()
    assert (output.lower_log_burden >= 0).all()


def test_measured_gene_universe_is_not_silently_overrun():
    f = example()
    f['tested_gene_count'] = 1
    with pytest.raises(ValueError, match='universe'):
        prepare(f)
