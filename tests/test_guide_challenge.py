from pathlib import Path
import numpy as np
import pandas as pd
from analyses.paired_guide_validation.run import STATES, assemble, analyse, observations
from analyses.paired_guide_validation.permutation_sensitivity import paired_difference

OUT = Path(__file__).resolve().parents[1]/"analyses/paired_guide_validation/results"


def test_source_guide_and_held_state_are_disjoint():
    x = np.array([[[0, 8], [2, 0], [0, 1]], [[4, 0], [1, 2], [9, 5]]])
    history, cross, same = observations(x)
    for h in range(3):
        for g in range(2):
            j = 2*h+g
            np.testing.assert_array_equal(history[:,j], (x[:,np.arange(3)!=h,g] == 0).sum(axis=1))
            np.testing.assert_array_equal(cross[:,j], x[:,h,1-g] == 0)
            np.testing.assert_array_equal(same[:,j], x[:,h,g] == 0)


def test_guide_identity_can_swap_input_columns_and_missingness_is_explicit():
    rows = []
    for name in ["complete", "missing", "changes"]:
        for i,state in enumerate(STATES):
            if name == "missing" and i == 2:
                continue
            a = dict(guide_id="A", n_signif=0, guide_n=125, ntc_mean_expr=.2)
            b = dict(guide_id=("C" if name=="changes" and i==2 else "B"), n_signif=3,
                     guide_n=175, ntc_mean_expr=.4)
            row = dict(target=name, culture_condition=state, eligible_pair=True)
            for j,vals in enumerate([b,a] if i==1 else [a,b],1):
                row.update({f"{k}_{j}":v for k,v in vals.items()})
            rows.append(row)
    inv,quality,counts = assemble(pd.DataFrame(rows),["complete","missing","changes","absent"])
    assert inv.set_index("target").status.to_dict() == {"complete":"included","missing":"incomplete eligible pair",
        "changes":"guide identities differ","absent":"incomplete eligible pair"}
    np.testing.assert_array_equal(counts,[[[0,3],[0,3],[0,3]]])
    assert len(quality) == 1 and quality.median_guide_cells.iloc[0] == 150
    g, _, vals, null, _ = analyse(counts,quality)
    assert not g.eligible.any() and vals.empty and null.empty


def test_published_persistence_and_null():
    rows = pd.read_parquet(OUT/"guide_counts.parquet")
    inv = pd.read_csv(OUT/"inventory.csv")
    assert set(rows.target) == set(inv.loc[inv.status.eq("included"),"target"])
    rates = pd.read_csv(OUT/"rates.csv")
    assert rates.groupby(["held_state","source_guide","challenge"]).targets.sum().eq(len(rows)).all()
    partners = rates[rates.challenge.eq("partner guide")].pivot(index=["held_state","source_guide"],
                                                                columns="zero_history",values="rate_pc")
    delta = (partners[2]-partners[0]).mean()
    actual = pd.read_csv(OUT/"matched_test.csv").iloc[0]
    np.testing.assert_allclose(actual.observed_pp,delta)
    null = pd.read_csv(OUT/"matched_null.csv").difference_pp
    assert len(null) == 1999
    np.testing.assert_allclose(actual.two_sided_p,(1+((null-null.mean()).abs() >= abs(delta-null.mean())).sum())/2000)


def test_shuffle_reuses_each_pair_in_both_directions():
    rng = np.random.default_rng(72)
    counts = rng.integers(2, size=(48, 3, 2))
    perm = np.roll(np.arange(len(counts)), 7)
    actual = paired_difference(*observations(counts)[:2], perm)
    rematched = counts.copy()
    rematched[:, :, 1] = counts[perm, :, 1]
    effects = []
    for s in range(3):
        for g in range(2):
            history = (rematched[:, np.arange(3) != s, g] == 0).sum(axis=1)
            outcome = rematched[:, s, 1-g] == 0
            effects.append(outcome[history == 2].mean() - outcome[history == 0].mean())
    np.testing.assert_allclose(actual, 100 * np.mean(effects))


def test_matched_tests_use_their_own_null_distributions():
    ref = pd.read_csv(OUT / "permutation_comparison.csv").set_index("scheme")
    for scheme, name, extreme in [("Outcome block", "matched_null", 57), ("Guide pair", "reciprocal_null", 205)]:
        draws = pd.read_csv(OUT / f"{name}.csv").difference_pp
        result = ref.loc[scheme]
        assert result.targets == 2878 and len(draws) == result.draws == 1999
        assert ((draws-draws.mean()).abs() >= abs(result.observed_pp-draws.mean())).sum() == result.extreme_draws == extreme
        np.testing.assert_allclose([result.matched_mean_pp, result.null_low_pp, result.null_high_pp, result.two_sided_p],
                                   [draws.mean(), *np.quantile(draws, [.025, .975]), (extreme+1)/2000])
