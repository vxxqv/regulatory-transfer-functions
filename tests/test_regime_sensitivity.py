"""Check the regime comparison against the independent archived summaries."""

import json

import numpy as np
import pandas as pd
import pytest

from analyses.regime_sensitivity.calculate import HERE, NULL, OUT, SIM, crossing, verify_inputs


def test_inventory_matches_the_frozen_design():
    verify_inputs()
    inventory = pd.read_csv(OUT / "scenario_inventory.csv")
    design = pd.read_csv(HERE / "design_features.tsv", sep="\t")
    assert len(inventory) == 24
    assert set(inventory[["family", "group"]].itertuples(index=False, name=None)) == set(
        design[["family", "group"]].itertuples(index=False, name=None))
    assert design.family.is_unique
    assert sorted(inventory.groupby("family").severity.nunique().unique()) == [2]
    assert inventory.planned.sum() == 960
    assert inventory.failed_method_rows.sum() == 0
    null = inventory.family.eq(NULL)
    assert inventory.loc[null, "planned"].sum() == 80
    assert inventory.loc[null, "estimate_pp"].isna().all()
    assert inventory.loc[null, "paired_ranked"].eq(0).all()
    assert inventory.loc[~null, "paired_ranked"].eq(40).all()
    assert inventory.paired_ranked.sum() == 880


def test_all_weights_recover_the_archived_contrasts():
    archive = pd.read_csv(SIM / "results/scenario_contrasts.csv")
    archive = archive[(archive.method == "calibrated_hgb") & archive.family.ne(NULL)]
    groups = pd.read_csv(HERE / "design_features.tsv", sep="\t").set_index("family").group
    means = archive.groupby("family").improvement.mean().mul(100).to_frame("pp").join(groups)
    by_group = means.groupby("group").pp.mean()
    curve = pd.read_csv(OUT / "weight_curve.csv").sort_values("detection_weight")
    assert len(curve) == 102 and curve.detection_weight.is_unique
    w = curve.detection_weight.to_numpy()
    expected = by_group["burden"] * (1 - w) + by_group["detection"] * w
    np.testing.assert_allclose(curve.estimate_pp, expected, atol=1e-10, rtol=0)
    assert w[0] == 0 and w[-1] == 1
    assert (curve.ci_low_pp <= curve.estimate_pp).all() and (curve.estimate_pp <= curve.ci_high_pp).all()
    assert (curve.simultaneous_low_pp <= curve.ci_low_pp).all()
    assert (curve.simultaneous_high_pp >= curve.ci_high_pp).all()
    assert curve.original_mix.sum() == 1
    base = pd.read_csv(SIM / "results/primary_comparisons.csv").query("endpoint == 'known_truth_selection_error'").iloc[0]
    original = curve[curve.original_mix].iloc[0]
    assert original.detection_weight == pytest.approx(3 / 11)
    assert original.estimate_pp == pytest.approx(base.estimate * 100, abs=1e-10)
    audit = json.loads((OUT / "verification.json").read_text())
    assert audit["intercept_pp"] == pytest.approx(by_group["burden"])
    assert audit["slope_pp"] == pytest.approx(by_group["detection"] - by_group["burden"])


def test_crossings_and_leave_one_out_from_archive():
    family = pd.read_csv(SIM / "results/scenario_contrasts.csv").query("method == 'calibrated_hgb'").groupby("family").improvement.mean().dropna().mul(100)
    group = pd.read_csv(HERE / "design_features.tsv", sep="\t").set_index("family").group
    tables = [
        (pd.read_csv(OUT / "crossings.csv"), None),
        (pd.read_csv(OUT / "leave_one_family_out.csv"), "omitted_family"),
    ]
    for table, omit_col in tables:
        assert set(table.margin_pp) == {0.0, 5.0}
        if omit_col:
            assert len(table) == 22
            assert set(table[omit_col]) == set(family.index)
        for row in table.itertuples(index=False):
            kept = family.drop(getattr(row, omit_col)) if omit_col else family
            b = kept[group[kept.index].eq("burden")].mean()
            d = kept[group[kept.index].eq("detection")].mean()
            expected = (row.margin_pp - b) / (d - b)
            if 0 <= expected <= 1:
                assert row.crossing_weight == pytest.approx(expected, abs=1e-10)
                assert b * (1 - row.crossing_weight) + d * row.crossing_weight == pytest.approx(row.margin_pp, abs=1e-10)
            else:
                assert np.isnan(row.crossing_weight)
            if omit_col:
                assert row.remaining_estimate_pp == pytest.approx(kept.mean())
                assert row.fixed_estimate_pp == pytest.approx((8 * b + 3 * d) / 11)
            assert row.draws == 10_000
            assert row.fraction_without_unique_crossing == pytest.approx(1 - row.draws_with_crossing / row.draws)
            if row.draws_with_crossing:
                assert 0 <= row.conditional_ci_low <= row.conditional_ci_high <= 1


def test_crossings_outside_range_or_without_unique_solution():
    actual = crossing(np.array([-4., 2., 0., 2., 2., -1.]), np.array([4., -2., 3., 2., 1., 0.]), 0)
    np.testing.assert_allclose(actual, [.5, .5, 0, np.nan, np.nan, 1], equal_nan=True)
    assert np.isnan(crossing(5., 5., 5.))


def test_intervals_against_an_independent_paired_replay():
    seeds = pd.read_parquet(SIM / "results/all_simulation_results.parquet",
                            columns=["family", "severity", "replicate", "method", "selection_error"])
    contrasts = seeds.pivot(index=["family", "severity", "replicate"], columns="method", values="selection_error")
    differences = (contrasts.ridge - contrasts.calibrated_hgb).mul(100)
    inventory = pd.read_csv(OUT / "scenario_inventory.csv")
    rng = np.random.default_rng(202612062)
    groups = {"detection": [], "burden": []}
    for row in inventory[inventory.group != "constant_truth"].itertuples(index=False):
        values = differences.loc[(row.family, row.severity)].sort_index().to_numpy()
        groups[row.group].append(rng.choice(values, size=(10000, len(values)), replace=True).mean(axis=1))
    burden, detection = (np.mean(groups[g], axis=0) for g in ("burden", "detection"))
    table = pd.read_csv(OUT / "crossings.csv")
    for row in table.itertuples(index=False):
        roots = (row.margin_pp - burden) / (detection - burden)
        within = (roots >= 0) & (roots <= 1)
        assert row.draws_with_crossing == int(within.sum())
        np.testing.assert_allclose([row.conditional_ci_low, row.conditional_ci_high],
                                   np.quantile(roots[within], [0.025, 0.975]), atol=1e-10, rtol=0)
    curve = pd.read_csv(OUT / "weight_curve.csv")
    original = curve[curve.original_mix].iloc[0]
    np.testing.assert_allclose([original.ci_low_pp, original.ci_high_pp],
                               np.quantile((8 * burden + 3 * detection) / 11, [0.025, 0.975]), atol=1e-10, rtol=0)
