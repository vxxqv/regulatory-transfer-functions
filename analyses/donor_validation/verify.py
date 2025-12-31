"""Check donor shortlist calculations against the source rows."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent / "results"
RULES = ("zero_history", "raw", "uniform")


def coverage(rows, receipt):
    sample = pd.DataFrame(receipt["checked_rows"])
    parts = []
    for (pair, state), group in rows.groupby(["pair", "state"], sort=True):
        tested = group[group.status == "measured"]
        finite = tested.n_finite_distal
        checked = sample[(sample.pair == pair) & (sample.state == state)]
        assert len(checked) == min(12, group.source_row.notna().sum())
        parts.append(dict(pair=pair, state=state, inventory=len(group),
                          published_rows=int(group.source_row.notna().sum()), measured_targets=len(tested),
                          missing_row=int(group.source_row.isna().sum()),
                          no_finite_distal=int((group.status == "no_finite_distal_test").sum()),
                          targets_with_zero=int((tested["count"] == 0).sum()),
                          min_tested_distal=int(finite.min()) if len(tested) else None,
                          median_tested_distal=finite.median(), max_tested_distal=int(finite.max()) if len(tested) else None,
                          checked_rows=len(checked),
                          published_count_disagreements=int(tested["count"].ne(tested.published_n_downstream).sum())))
    return pd.DataFrame(parts)


def verify(results):
    source = results / "donor_rows.parquet"
    receipt = json.loads((results / "source.json").read_text(encoding="utf-8"))
    assert hashlib.sha256(source.read_bytes()).hexdigest() == receipt["parquet_sha256"]
    rows = pd.read_parquet(source)
    assert not rows.duplicated(["pair","state","target"]).any()
    assert (rows.status.eq("measured") == rows["count"].notna()).all()
    summary = coverage(rows,receipt)
    assert len(summary) == 18
    tests = pd.read_parquet(results / "donor_evaluated.parquet")
    yields = pd.read_csv(results / "donor_yields.csv").set_index(["source_pair","held_state","rule"])
    contrasts = pd.read_csv(results / "donor_contrasts.csv").set_index(["source_pair","held_state","contrast"])
    for (pair,state), group in tests.groupby(["source_pair","held_state"]):
        group = group.set_index("target").sort_index()
        rest = "".join(sorted(set("ABCD") - set(pair)))
        assert set(group.destination_pair) == {rest}
        counts = rows[rows.pair == pair].pivot(index="target",columns="state",values="count").drop(columns=state).dropna()
        assert set(counts.index) == set(group.index)
        counts = counts.loc[group.index]
        n = len(counts)
        k = (n + 9) // 10
        ranks = counts.rank().sum(axis=1)
        order = ranks.sort_values(kind="stable").index[:k]
        assert set(order) == set(group.index[group.weight_raw == 1])
        np.testing.assert_allclose((ranks-1)/(2*n),group.raw_midpercentile)
        history = counts.eq(0).sum(axis=1)
        cut = history.nlargest(k).min()
        w = (history > cut).astype(float) + (history == cut) * ((k - (history > cut).sum())/(history == cut).sum())
        np.testing.assert_allclose(w,group.weight_zero_history)
        np.testing.assert_allclose(group.weight_uniform, k/n)
        actual = rows[(rows.pair == rest) & (rows.state == state)].set_index("target").loc[group.index]
        measured = actual["count"].notna()
        zero = actual["count"].eq(0).fillna(False).astype(bool)
        np.testing.assert_array_equal(group.evaluated, measured)
        np.testing.assert_array_equal(group.has_destination_row,actual.source_row.notna())
        np.testing.assert_allclose(group.destination_count.to_numpy(float,na_value=np.nan),
                                   actual["count"].to_numpy(float,na_value=np.nan),equal_nan=True)
        aux = {}
        for key in RULES:
            weights = group["weight_"+key]
            m = weights[measured].sum()
            p = 100*weights[zero].sum()/m if m else np.nan
            obs = yields.loc[(pair,state,key)]
            np.testing.assert_allclose([p,m,k-m],obs[["yield_pct","selected_observed","selected_missing"]].to_numpy(float),atol=1e-9)
            aux[key] = p
        for a,b in [("zero_history","uniform"),("raw","uniform"),("zero_history","raw")]:
            d = (group["weight_"+a] - group["weight_"+b])/k
            ylo = zero | (~measured & (d < 0))
            yhi = zero | (~measured & (d > 0))
            row = contrasts.loc[(pair,state,a+"_minus_"+b)]
            np.testing.assert_allclose([aux[a]-aux[b],100*d[ylo].sum(),100*d[yhi].sum()],
                                       row[["difference_pp","full_low_pp","full_high_pp"]].to_numpy(float),atol=1e-9)
    for name, rows_ in contrasts.reset_index().groupby("contrast"):
        cols = ["difference_pp","full_low_pp","full_high_pp"]
        results_all = rows_.loc[rows_.scope == "all",cols].to_numpy(float)[0,:]
        np.testing.assert_allclose(results_all,rows_.loc[rows_.scope == "cell",cols].mean(skipna=False),atol=1e-9,equal_nan=True)
    return summary


if __name__ == "__main__":
    verify(HERE).to_csv(HERE / "source_coverage.csv", index=False)
