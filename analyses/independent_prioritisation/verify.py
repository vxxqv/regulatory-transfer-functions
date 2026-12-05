"""Verify the archived external comparison without fitting models or reading counts."""
import json

import numpy as np
import pandas as pd

from analyses.independent_prioritisation.prepare import CONDITIONS, OUT, digest, record


def verify():
    meta = json.loads((OUT / "metadata_lock.json").read_text())
    qc = json.loads((OUT / "numerical_checks.json").read_text())
    full = pd.read_csv(OUT / "target_condition_response.csv")
    scores = pd.read_parquet(OUT / "all_scores.parquet")
    selections = pd.read_parquet(OUT / "all_selections.parquet")
    perf = pd.read_csv(OUT / "method_performance.csv")
    effects = pd.read_csv(OUT / "paired_contrasts.csv")
    draws = np.load(OUT / "paired_draws.npz")
    nulls = pd.read_parquet(OUT / "matched_null.parquet")
    perm = pd.read_csv(OUT / "matched_tests.csv", float_precision="round_trip")
    folds = pd.read_csv(OUT / "folds.csv")
    assert digest(OUT / "target_condition_response.csv") == qc["table_sha256"]
    assert len(full) == meta["complete_native_targets"] * 3 == full.drop_duplicates(["target", "state"]).shape[0]
    assert np.all(full.distal_count.between(0, full.tested_gene_count-1))
    assert qc["cell_total_comparison"]["UMI_count"]["maximum_abs_difference"] == 0
    assert len(qc["independent_cell_vector_checks"]) == 6
    count = 0
    for panel, fitted in scores.groupby("panel"):
        assert fitted.groupby("target").fold.nunique().eq(1).all()
        subset = full if panel == "native" else full.loc[full.cd4_mapped]
        tar = sorted(subset.target.unique())
        budget = int(np.ceil(len(tar)/10))
        assert len(fitted) == 18*len(tar)
        y = subset.pivot(index="target", columns="state", values="distal_count").loc[tar, CONDITIONS]
        y = np.log1p(y)
        ref = fitted.loc[fitted.method.eq("ridge")].pivot(index="target",columns="state",values="residual").loc[tar,CONDITIONS]
        adjusted = ref/ref.std(ddof=1)
        for fold in folds.loc[folds.panel.eq(panel)].itertuples():
            train, test = set(fold.training_target_ids.split(";")), set(fold.test_target_ids.split(";"))
            assert train.isdisjoint(test) and train|test == set(tar)
            assert test == set(fitted.loc[fitted.fold.eq(fold.fold),"target"])
        for method, group in fitted.groupby("method"):
            s = group.pivot(index="target", columns="state", values="score").loc[tar,CONDITIONS]
            ranks = s.rank(method="average")
            for state in CONDITIONS:
                order = ranks.drop(columns=state).mean(axis=1).sort_values(kind="stable")
                chosen = set(order.index[:budget])
                sel = selections.loc[(selections.panel==panel)&(selections.method==method)&
                                     (selections.condition==state)]
                assert set(sel.loc[sel.selected,"target"]) == chosen
                p = perf.loc[(perf.panel==panel)&(perf.method==method)&(perf.condition==state)].iloc[0]
                assert np.isclose(y.loc[list(chosen),state].mean(), p.mean_log_burden_selected)
                assert np.isclose(adjusted.loc[list(chosen),state].mean(), p.mean_adjusted_burden_selected)
                count += len(sel)
        for x in effects.query("panel==@panel").itertuples():
            b = draws[f"{panel}_{x.comparison}"]
            if b.ndim == 2:
                b = b.mean(1) if x.condition == "All" else b[:, CONDITIONS.index(x.condition)]
            assert len(b)==2000 and np.allclose(np.quantile(b,[.025,.975]), [x.ci_low,x.ci_high])
        for x in perm.query("panel==@panel").itertuples():
            n = nulls.loc[(nulls.panel==panel)&(nulls.condition==x.condition),"contrast"]
            assert len(n)==1000 and np.isclose((1+(abs(n)>=abs(x.observed)).sum())/(len(n)+1),x.p_absolute,rtol=0,atol=1e-12)
    return {"independently_verified_selection_flags": count, "conditions": len(CONDITIONS),
            "targets": len(full.target.unique()), "methods": int(scores.method.nunique()),
            "fold_isolation": True, "bootstrap_quantiles_verified": True,
            "matched_permutation_statistics_verified": True, "all_libraries_match_source_umi_count": True}


if __name__ == "__main__":
    record(OUT / "verification.json", verify())
