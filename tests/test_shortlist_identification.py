import itertools
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from analyses.shortlist_identification.run import empirical_cutoffs, paired_bounds


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "analyses/shortlist_identification/results"


def mask(n, members):
    a = np.zeros(n, dtype=int)
    a[list(members)] = 1
    return a


@pytest.mark.parametrize("counts,k", [
    ([0, 0, 0, 0, 0], 2), ([0, 1, 1, 1, 2], 2), ([0, 1, 2, 3, 4], 2),
    ([0, 0, 1, 1, 1], 2), ([0, 0, 1, 1, 1], 4), ([2], 1)])
def test_every_small_common_resolution(counts, k):
    n = len(counts)
    options = [mask(n, group) for group in itertools.combinations(range(n), k)]
    totals = [a @ counts for a in options]
    true = np.array([a for a, v in zip(options, totals) if v == min(totals)])
    for a, b in itertools.product(options, repeat=2):
        result = paired_bounds(counts, a, b)
        observed = (true @ (a - b)) * (100 / k)
        np.testing.assert_allclose([result[key] for key in ("lower_pp", "uniform_pp", "upper_pp", "tie_sd_pp")],
                                   [observed.min(), observed.mean(), observed.max(), observed.std()],
                                   rtol=0, atol=1e-12)
        if np.array_equal(a, b) or len(true) == 1:
            assert result["lower_pp"] == result["upper_pp"]


def test_shared_outcome_is_tighter_than_separate_allocations():
    result = paired_bounds([0] * 5, [1, 1, 0, 0, 0], [0, 1, 1, 0, 0])
    assert (result["lower_pp"], result["upper_pp"]) == (-50, 50)
    assert result["direction"] == "either direction"


@pytest.mark.parametrize("counts,a,b", [
    ([], [], []), ([0, 1], [1], [1, 0]), ([0, 1], [0, 0], [1, 0]),
    ([1.2, 0], [1, 0], [1, 0]), ([0, -1], [1, 0], [1, 0]), ([0, 1], [2, 0], [1, 1]),
    ([0, np.nan], [1, 0], [1, 0]), ([0, np.inf], [1, 0], [1, 0])])
def test_invalid_inputs(counts, a, b):
    with pytest.raises(ValueError):
        paired_bounds(counts, a, b)


def test_weighted_cutoff_matches_literal_target_duplication():
    counts = np.array([[1, 3, 0], [0, 1, 2], [3, 2, 1], [2, 0, 1]])
    weights = [0, 2, 1, 1]
    weighted = np.repeat(counts, weights, axis=0)
    groups = [np.unique(col, return_inverse=True) for col in counts.T]
    for k in range(1, 5):
        np.testing.assert_array_equal(empirical_cutoffs(groups, weights, k), np.sort(weighted, axis=0)[k - 1])


def test_binary_interval_reselection_against_literal_target_copies(monkeypatch):
    from scipy.stats import rankdata
    from analyses.shortlist_identification import run

    draws, n, k = 9, 10, 3
    rng = np.random.default_rng(244)
    scores = rng.integers(4, size=(len(run.METHODS), n, 3))
    counts = rng.integers(6, size=(n, 3))
    groups = [[np.unique(v, return_inverse=True)[1] for v in cube.T] for cube in scores]
    expected = []
    rng = np.random.default_rng(run.SEED)
    for _ in range(draws):
        copies = np.sort(rng.integers(n, size=n))
        outcomes = counts[copies]
        cutoff = np.sort(outcomes, axis=0)[k - 1]
        values = np.empty((len(run.METHODS), 4, 2))
        for m, cube in enumerate(scores):
            ranks = rankdata(cube[copies], axis=0)
            for h in range(3):
                order = np.argsort(ranks.sum(axis=1) - ranks[:, h], kind="stable")
                selected_values = outcomes[order[:k], h]
                values[m, h] = [(selected_values == 0).mean(), (selected_values <= cutoff[h]).mean()]
            values[m, 3] = values[m, :3].mean(axis=0)
        expected.append(100 * (values - values[run.RIDGE]))
    monkeypatch.setattr(run, "DRAWS", draws)
    np.testing.assert_allclose(run.binary_intervals(counts, groups, k), np.quantile(expected, [.025, .975], axis=0),
                               rtol=0, atol=1e-12)


def test_archived_common_bounds_and_identified_recovery_from_sources():
    pair = pd.read_csv(RESULTS / "paired_bounds.csv").set_index(["cohort", "held_state", "method"])
    abs_bounds = pd.read_csv(RESULTS / "list_bounds.csv").set_index(pair.index.names)
    binary = pd.read_csv(RESULTS / "threshold_recovery.csv").set_index([*pair.index.names, "endpoint"])
    assert len(pair) == len(abs_bounds) == 48 and len(binary) == 96
    for cohort in ("CD4", "melanoma"):
        if cohort == "CD4":
            raw = pd.read_parquet(ROOT / "analyses/primary/results/transfer_phenotypes.parquet",
                                  columns=["target_contrast", "culture_condition", "n_downstream"])
            raw.columns = ["target", "held_state", "count"]
            flags = pd.read_parquet(ROOT / "analyses/score_benchmark/results/all_target_selections.parquet")
        else:
            home = ROOT / "analyses/independent_prioritisation/results"
            raw = pd.read_csv(home / "target_condition_response.csv").rename(
                columns={"distal_count": "count", "state": "held_state"})
            flags = pd.read_parquet(home / "all_selections.parquet", filters=[("panel", "=", "native")])
            flags = flags.rename(columns={"condition": "held_state"})
        tall = flags.merge(raw[["target", "held_state", "count"]], on=["target", "held_state"], validate="m:1")
        for state, one in tall.groupby("held_state", observed=True):
            selected = one.pivot(index="target", columns="method", values="selected").astype(int)
            counts = one.drop_duplicates("target").set_index("target")["count"].reindex(selected.index)
            n, k = len(counts), int(selected.ridge.sum())
            cutoff = sorted(counts)[k - 1]
            fixed, tied = (counts < cutoff), (counts == cutoff)
            r, size = int(k - fixed.sum()), int(tied.sum())
            for method, shortlist in selected.items():
                index = (cohort, state, method)
                gain = shortlist - selected.ridge
                positive, negative = int((gain[tied] == 1).sum()), int((gain[tied] == -1).sum())
                observed = int(gain[fixed].sum())
                lo = observed - min(r, negative) + max(0, r - (size - positive))
                hi = observed + min(r, positive) - max(0, r - (size - negative))
                mean = observed + r * (positive - negative) / size
                expected = [100 * v / k for v in (lo, mean, hi)]
                record = pair.loc[index]
                np.testing.assert_allclose(record[["lower_pp", "uniform_pp", "upper_pp"]].astype(float),
                                           expected, rtol=0, atol=1e-10)
                hard, soft = int(shortlist[fixed].sum()), int(shortlist[tied].sum())
                assert abs_bounds.loc[index, "lower_hits"] == hard + max(0, r + soft - size)
                assert abs_bounds.loc[index, "upper_hits"] == hard + min(r, soft)
                for name, active in (("zero_count", counts == 0), ("inclusive_cutoff", counts <= cutoff)):
                    item = binary.loc[(*index, name)]
                    hits = int(shortlist[active].sum())
                    assert item.positive_slots == active.sum() and item.target_state_slots == n
                    assert item.selected_positive_slots == hits and item.selected_slots == k
                    assert item.precision == pytest.approx(hits / k)
                    if active.any():
                        assert item.recall == pytest.approx(hits / active.sum())
                    else:
                        assert np.isnan(item.recall)
        for method in flags.method.unique():
            rows = pair.xs((cohort, method), level=("cohort", "method"))
            sample = rows.drop("All")
            for col in ("lower_pp", "uniform_pp", "upper_pp"):
                assert rows.loc["All", col] == pytest.approx(sample[col].mean(), abs=1e-11)
            assert rows.loc["All", "tie_sd_pp"] == pytest.approx(np.linalg.norm(sample.tie_sd_pp) / 3)
            for endpoint in ("zero_count", "inclusive_cutoff"):
                rows = binary.xs((cohort, method, endpoint), level=("cohort", "method", "endpoint"))
                slots = rows.drop("All")
                pooled = rows.loc["All"]
                for col in ("target_state_slots", "positive_slots", "selected_slots", "selected_positive_slots"):
                    assert pooled[col] == slots[col].sum()
                assert pooled.gain_pp == pytest.approx(slots.gain_pp.mean(), abs=1e-10)
                assert pooled.recall == pytest.approx(slots.selected_positive_slots.sum() / slots.positive_slots.sum())
