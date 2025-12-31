from itertools import product

import numpy as np
import pandas as pd
import pytest

from analyses.donor_validation.evaluate import (
    CELLS, PAIRS, bootstrap_rates, bound_difference, evaluate, join_outcomes, verify_locks,
)


def fixture(n=40):
    targets = [f"T{i:03d}" for i in range(n)]
    index = np.arange(n)
    k = (n + 9) // 10
    history = 2 - np.minimum(index // max(1, n // 3), 2)
    credits = k * (history == 2) / (history == 2).sum()
    lists = []
    rows = []
    for pair, state in CELLS:
        lists.append(pd.DataFrame(dict(
            source_pair=pair, held_state=state, target=targets, budget=k, prior_zeros=history,
            weight_zero_history=credits, weight_raw=(index < k).astype(float),
            weight_uniform=k/n, weight_direct=np.nan,
        )))
        rows.append(pd.DataFrame(dict(pair=pair, state=state, target=targets,
                                      count=(index % 3 == 0).astype(float))))
    return pd.concat(lists, ignore_index=True), pd.concat(rows, ignore_index=True)


def test_paired_bounds_match_every_possible_completion():
    a = np.array([.40, .20, .20, .20])
    b = np.array([.25, .25, .25, .25])
    y = np.array([np.nan, np.nan, 1., 0.])
    gaps = []
    for unknown in product((0, 1), repeat=2):
        complete = y.copy()
        complete[:2] = unknown
        gaps.append(a @ complete - b @ complete)
    np.testing.assert_allclose(bound_difference(a, b, y), [min(gaps), max(gaps)])
    np.testing.assert_allclose(bound_difference(a, a, y), [0, 0])
    np.testing.assert_allclose(bound_difference(b, a, y), [-max(gaps), -min(gaps)])


def test_complement_directions_missingness_and_unavailable_rule():
    lists, rows = fixture()
    removed = (rows.pair == "CD") & (rows.state == "Rest") & (rows.target == "T001")
    rows = rows[~removed].copy()
    rows.loc[(rows.pair == "CD") & (rows.state == "Rest") & (rows.target == "T002"), "count"] = np.nan
    joined = join_outcomes(lists, rows)
    assert len(joined) == len(lists)
    pairs = set(zip(joined.source_pair, joined.destination_pair))
    assert pairs == set(PAIRS.items()) and all(not set(a) & set(b) for a, b in pairs)
    held = joined[(joined.source_pair == "AB") & (joined.held_state == "Rest")].set_index("target")
    assert not held.loc["T001", "has_destination_row"] and held.loc["T002", "has_destination_row"]
    assert held.loc[["T001", "T002"], "zero"].isna().all()
    assert held.evaluated.sum() == 38
    y, d, exp = evaluate(joined, draws=31, minimum=20, seed=4)
    assert len(y) == 19 * 4 and len(d) == 19 * 6 and len(exp) == 19 * 3
    assert y[y.rule == "direct"].status.eq("unavailable").all()
    assert d[d.contrast == "direct_minus_uniform"].valid_draws.eq(0).all()
    assert y.groupby(["source_pair", "held_state"]).rule.nunique().eq(4).all()
    uniform = y[(y.rule == "uniform") & (y.source_pair == "AB") & (y.held_state == "Rest")].iloc[0]
    zeros = int(held.zero.sum())
    np.testing.assert_allclose([uniform.budget, uniform.selected_observed, uniform.selected_missing,
                                uniform.yield_pct, uniform.full_low_pct, uniform.full_high_pct],
                               [4, 3.8, .2, 100*zeros/38, 100*zeros/40, 100*(zeros+2)/40])
    subset = exp[(exp.scope == "cell") & (exp.source_pair == "AB") & (exp.held_state == "Rest")]
    assert subset.exposure_evaluated.sum() == 38 and subset.exposure_candidates.sum() == 40
    comp = d[d.contrast == "zero_history_minus_uniform"]
    a = comp[comp.scope == "all"].iloc[0]
    assert a.cells_estimated == 18 and a.cells_passing == 0 and a.status == "underpowered"
    np.testing.assert_allclose(a.difference_pp, comp[comp.scope == "cell"].difference_pp.mean())


def test_shared_bootstrap_recomputes_ratios_with_identical_target_multiplicities():
    n = 22
    design = np.zeros((n, 2, 2, 2))
    idx = np.arange(n)
    observed = np.ones(n, dtype=bool)
    observed[[5, 12, 21]] = False
    first = np.where(idx < 4, .75, .125)
    y = (idx % 3 == 0).astype(float)
    for cell in range(2):
        for rule, w in enumerate((first, np.full(n, .5))):
            design[:, cell, rule, 0] = w * observed * y
            design[:, cell, rule, 1] = w * observed
    rates = bootstrap_rates(design, 134, 81)
    rng = np.random.default_rng(81)
    expected = []
    for _ in range(134):
        draw = rng.integers(n, size=n)
        sums = design[draw].sum(axis=0)
        expected.append(100*sums[..., 0] / sums[..., 1])
    np.testing.assert_allclose(rates, expected, rtol=1e-14)
    np.testing.assert_array_equal(rates[:, 0], rates[:, 1])


def test_complete_cell_and_aggregate_do_not_pretend_cells_are_independent():
    lists, rows = fixture(240)
    joined = join_outcomes(lists, rows)
    _, contrasts, _ = evaluate(joined, draws=100, minimum=95, seed=18)
    runs = contrasts[contrasts.contrast == "zero_history_minus_uniform"]
    result = runs[runs.scope == "all"].iloc[0]
    assert result.cells_estimated == result.cells_passing == result.cells_planned == 18
    ref = runs[runs.scope == "cell"].iloc[0]
    np.testing.assert_allclose([ref.difference_pp, ref.difference_pp, ref.ci_low_pp, ref.ci_high_pp],
                               [result.full_low_pp, result.full_high_pp, result.ci_low_pp, result.ci_high_pp])


def test_digest_cannot_be_reused_after_modifying_source_membership():
    lists, rows = fixture(12)
    del lists
    rows["cis"] = np.nan
    rows["expr"] = np.nan
    from analyses.donor_validation.policies import build_lists
    original, audit = build_lists(rows)
    verify_locks(original, audit)
    corrupt = original.copy()
    corrupt.loc[0, "target"] += "X"
    with pytest.raises(ValueError, match="digest"):
        verify_locks(corrupt, audit)
    with pytest.raises(ValueError, match="18 unique"):
        verify_locks(original, audit.iloc[:-1])


def test_donor_inventory_absence_is_distinct_from_an_untested_row():
    lists, rows = fixture()
    rows["status"] = "measured"
    absent = (rows.pair == "CD") & (rows.state == "Rest") & (rows.target == "T001")
    untested = (rows.pair == "CD") & (rows.state == "Rest") & (rows.target == "T002")
    rows.loc[absent | untested, "count"] = np.nan
    rows.loc[absent, "status"] = "not_in_source_modality"
    rows.loc[untested, "status"] = "no_finite_distal_test"
    joined = join_outcomes(lists, rows)
    panel = joined[(joined.source_pair == "AB") & (joined.held_state == "Rest")].set_index("target")
    assert not panel.loc["T001", "has_destination_row"]
    assert panel.loc["T002", "has_destination_row"]
    assert panel.loc[["T001", "T002"], "zero"].isna().all()
