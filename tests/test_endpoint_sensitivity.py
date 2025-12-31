import json
import numpy as np
import pandas as pd

from analyses.endpoint_sensitivity.run import HERE, ROOT, digest, integer_selection, low_membership, stratified_reference


def test_boundary_gives_equal_credit_and_exact_mass():
    rank = np.array([0, 1, 1, 2, 2])
    weights = np.array([1, 2, 2, 1, 2])
    credit, boundary, below, tied, fraction = low_membership(rank, weights, 3)
    assert (boundary, below, tied, fraction) == (1, 1, 4, .5)
    np.testing.assert_equal(credit, [1, .5, .5, 0, 0])
    assert weights @ credit == 3
    for w in [np.ones(6, dtype=int), np.array([0, 2, 2, 0, 1, 1])]:
        whole, *_ = low_membership(np.zeros(6, dtype=int), w, 1)
        np.testing.assert_allclose(whole, 1 / w.sum())


def test_holdout_reference_and_fallbacks():
    folds = np.repeat([0, 1], 18)
    cis = np.tile(np.arange(18), 2).astype(float)
    expr = cis[::-1].copy()
    raw = np.tile(np.arange(18), 2).astype(float)
    cis[0] = np.nan
    expr[1] = np.nan
    cis[2] = expr[2] = np.nan
    ref, _ = stratified_reference(raw, cis, expr, folds, minimum=4)
    assert ref.reference_level[0] == "expression"
    assert ref.reference_level[1] == "cis"
    assert ref.reference_level[2] == "state"
    assert ref.reference_level[6] == "joint"
    held_fold_changed = raw.copy()
    held_fold_changed[folds == 0] += 100
    other, _ = stratified_reference(held_fold_changed, cis, expr, folds, minimum=4)
    np.testing.assert_allclose(ref.reference_mean[folds == 0], other.reference_mean[folds == 0])
    np.testing.assert_allclose(ref.stratified_burden_sd.std(), 1)


def test_weighted_selection_matches_literal_target_copies():
    from scipy.stats import rankdata
    v = np.array([[0, 2, 1], [2, 2, 0], [1, 0, 1], [1, 1, 0], [0, 2, 0], [2, 2, 1]])
    weights = np.array([2, 0, 2, 1, 1, 3])
    copies = np.repeat(np.arange(len(v)), weights)
    ranks = rankdata(v[copies], axis=0)
    expected = np.zeros_like(v)
    k = 3
    for h in range(3):
        take = np.argsort(ranks[:, np.arange(3) != h].sum(axis=1), kind="stable")[:k]
        expected[:, h] = np.bincount(copies[take], minlength=len(v))
    levels = [np.unique(v[:, j], return_inverse=True)[1] for j in range(3)]
    np.testing.assert_equal(integer_selection(levels, weights, k), expected)


def test_archived_selections_reproduce_endpoints():
    output = HERE / "results"
    config = json.loads((HERE / "protocol.json").read_text())
    receipt = json.loads((output / "verification.json").read_text())
    facts = pd.read_parquet(output / "target_endpoints.parquet")
    estimates = pd.read_csv(output / "contrasts.csv")
    yields = pd.read_csv(output / "decision_yields.csv")
    coverage = pd.read_csv(output / "reference_coverage.csv")
    assert digest(HERE / "protocol.json") == receipt["protocol_sha256"]
    assert len(estimates) == 2 * 4 * 6 * 4
    assert len(yields) == 2 * 3 * 6
    assert len(coverage) == 6
    np.testing.assert_equal(coverage.iloc[:, 3:7].sum(axis=1).to_numpy(), coverage.targets.to_numpy())
    assert len(facts) == (4399 + 201) * 3
    assert not facts.duplicated(["cohort", "held_state", "target"]).any()
    assert all(digest(output / f) == h for f, h in receipt["output_sha256"].items())
    for cohort, spec in config["cohorts"].items():
        targets = spec["targets"]
        k = int(np.ceil(targets * .1))
        record = receipt["cohorts"][cohort]
        assert record["archived_selection_flags_checked"] == targets * 3 * 6
        assert record["archived_bootstrap_max_abs_error"] < 1e-11
        assert record["archived_summary_max_abs_error"] < 1e-11
        if cohort == "CD4":
            archived = pd.read_parquet(ROOT / "analyses/score_benchmark/results/all_target_selections.parquet")
        else:
            archived = pd.read_parquet(ROOT / "analyses/independent_prioritisation/results/all_selections.parquet")
            assert set(archived.panel) == {"native"}
            archived = archived.rename(columns={"condition": "held_state"})
        subset = facts.query("cohort == @cohort")
        np.testing.assert_allclose(subset.groupby("held_state").bottom_decile_membership.sum(), k)
        full = archived.loc[archived.selected].merge(subset, on=["target", "held_state"], validate="many_to_one")
        assert len(full) == k * 3 * 6
        for state in spec["states"]:
            held = subset.query("held_state == @state")
            ref = coverage.query("cohort == @cohort and held_state == @state").iloc[0]
            assert int(held.reference_level.eq("joint").sum()) == ref.joint
            assert held.reference_targets.min() == ref.smallest_reference_n >= 10
            cutoff = np.sort(held.raw_log_burden.to_numpy())[k - 1]
            # Literal ties divide the remaining observed low-burden places equally.
            fraction = (k - (held.raw_log_burden < cutoff).sum()) / (held.raw_log_burden == cutoff).sum()
            np.testing.assert_allclose(held.bottom_decile_membership,
                np.where(held.raw_log_burden < cutoff, 1, np.where(held.raw_log_burden == cutoff, fraction, 0)))
            for method in config["methods"]:
                sample = full.query("held_state == @state and method == @method")
                row = estimates.query("cohort == @cohort and held_state == @state and method == @method and endpoint == 'stratified_burden_sd'").iloc[0]
                expected = full.query("held_state == @state and method == 'ridge'").stratified_burden_sd.mean()
                np.testing.assert_allclose(expected - sample.stratified_burden_sd.mean(), row.benefit, atol=2e-12)
                y = yields.query("cohort == @cohort and held_state == @state and method == @method").iloc[0]
                np.testing.assert_allclose(y.credited_hits, sample.bottom_decile_membership.sum(), atol=2e-12)
                assert y.shared_with_ridge + y.replaced == k
                assert y.selected == k and y.targets == targets
                np.testing.assert_allclose(y.random_hit_fraction, k / targets)
