from pathlib import Path
import json

import numpy as np
import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[1]
PLOT = ROOT / "analyses/validation_figures/results"
SIM = ROOT / "analyses/response_simulation/results"
EXT = ROOT / "analyses/independent_prioritisation/results"


def test_simulation_panels_match_independent_datasets():
    records = pd.read_parquet(SIM / "all_simulation_results.parquet")
    valid = records.loc[records.status.eq("complete")]
    key = ["family", "severity", "method"]
    metric = valid.groupby(key)
    errors = metric.selection_error.mean()
    heat = pd.read_csv(PLOT / "figure6_B.csv").set_index(key)
    assert heat.index.is_unique and len(heat) == 12*2*6
    np.testing.assert_allclose(heat.estimate, errors.reindex(heat.index), equal_nan=True)
    pivot = valid.pivot(index=["family","severity","seed"], columns="method", values="selection_error")
    differences = (pivot.ridge - pivot.calibrated_hgb).groupby(level=[0,1])
    forest = pd.read_csv(PLOT / "figure6_A.csv").set_index(["family","severity"])
    np.testing.assert_allclose(forest.improvement, differences.mean().reindex(forest.index), equal_nan=True)
    np.testing.assert_allclose(forest.mcse, differences.sem().reindex(forest.index), equal_nan=True)
    null = pd.read_csv(PLOT / "figure6_C.csv").set_index(key)
    assert set(null.index.get_level_values("family")) == {"null_observability"}
    np.testing.assert_allclose(null.estimate, metric.confounder_rho.mean().reindex(null.index), equal_nan=True)
    widths = pd.read_csv(PLOT / "figure6_D.csv").set_index(["family","severity"])
    means = valid.loc[valid.method.eq("calibrated_hgb")].groupby(["family","severity"])
    for col in ["interval_width","coverage"]:
        np.testing.assert_allclose(widths[col+"_estimate"],means[col].mean().reindex(widths.index))


def test_external_prediction_and_selection_are_separate():
    scores = pd.read_parquet(EXT / "all_scores.parquet")
    select = pd.read_parquet(EXT / "all_selections.parquet")
    meta = json.loads((EXT / "metadata_lock.json").read_text())
    assert meta["complete_mapped_targets"] == 99 and meta["complete_native_targets"] == 201
    assert set(scores.panel) == set(select.panel) == {"native"}
    a = pd.read_csv(PLOT / "figure7_A.csv").set_index(["panel","method"])
    for method, group in scores.groupby("method"):
        y = group.observed_log_burden.to_numpy()
        if method == "raw":
            assert pd.isna(a.loc[("native",method),"r2"])
        else:
            assert a.loc[("native",method),"r2"] == pytest.approx(1-np.sum(group.residual**2)/np.sum((y-y.mean())**2))
    pred = pd.read_csv(PLOT / "figure7_B.csv").query("panel == 'native'").set_index("condition")
    r = scores.loc[scores.method.eq("ridge")].set_index(["target","state"]).sort_index()
    c = scores.loc[scores.method.eq("calibrated_hgb")].set_index(["target","state"]).reindex(r.index)
    for state, row in pred.iterrows():
        use = np.ones(len(r),dtype=bool) if state=="All" else r.index.get_level_values("state")==state
        y = r.observed_log_burden[use]
        v = np.sum(r.residual[use]**2 - c.residual[use]**2)/np.sum((y-y.mean())**2)
        assert row.estimate == pytest.approx(v)
        if state!="All": assert pd.isna(row.ci_low) and pd.isna(row.ci_high)

    states = ["Control", "IFNg", "Co-culture"]
    results = {"raw_selection_gain":{}, "adjusted_selection_gain":{}}
    for held in states:
        endpoints = r.xs(held,level="state")
        outcomes = {"raw_selection_gain":endpoints.observed_log_burden,
                    "adjusted_selection_gain":endpoints.residual/endpoints.residual.std(ddof=1)}
        for label, endpoint in outcomes.items():
            means = []
            for table in [r,c]:
                wide = table.score.unstack("state").drop(columns=held)
                rank = (2*wide.rank(method="average")).astype(int).sum(axis=1).rename("rank").reset_index()
                ids = rank.sort_values(["rank","target"]).target.iloc[:int(np.ceil(.1*len(wide)))]
                means.append(endpoint.loc[ids].mean())
            results[label][held] = means[0] - means[1]
    with np.load(EXT/"paired_draws.npz") as draws:
        for panel, label in [("C","adjusted_selection_gain"),("D","raw_selection_gain")]:
            out = pd.read_csv(PLOT/f"figure7_{panel}.csv").query("panel == 'native'").set_index("condition")
            boot = draws["native_"+label]
            for i,s in enumerate(states+["All"]):
                match=np.mean(list(results[label].values())) if s=="All" else results[label][s]
                assert out.loc[s,"estimate"] == pytest.approx(match)
                np.testing.assert_allclose(out.loc[s,["ci_low","ci_high"]].astype(float),
                                           np.quantile(boot.mean(1) if s=="All" else boot[:,i],[.025,.975]))
