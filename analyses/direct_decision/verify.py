"""Independently replay saved probabilities, decision credits and the primary interval."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SPEC = json.loads((HERE / "protocol.json").read_text())
FEATURES = SPEC["features"]


def assert_equal(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=0., atol=1e-11)


def allocation(scores, quota):
    ordered = np.sort(scores)[::-1]
    threshold = ordered[int(np.ceil(quota)) - 1]
    weights = (scores > threshold).astype(float)
    ties = scores == threshold
    weights[ties] = (quota - weights.sum()) / ties.sum()
    return weights


def source_inputs(cohort):
    if cohort == "CD4":
        rename = {"target_contrast": "target", "culture_condition": "held_state",
                  "n_downstream": "count", "ontarget_effect_size": "cis", "target_baseMean": "expr"}
        raw = pd.read_parquet(ROOT / "analyses/primary/results/transfer_phenotypes.parquet",
                              columns=list(rename)).rename(columns=rename)
        folds = pd.read_parquet(ROOT / "analyses/response_calibration/results/all_method_scores.parquet",
                                columns=["target", "state", "fold"], filters=[("method", "=", "raw")])
        archived = pd.read_parquet(ROOT / "analyses/score_benchmark/results/all_target_selections.parquet")
    else:
        base = ROOT / "analyses/independent_prioritisation/results"
        raw = pd.read_csv(base / "target_condition_response.csv").rename(
            columns={"state": "held_state", "distal_count": "count", "cis_effect": "cis", "expression": "expr"})
        folds = pd.read_parquet(base / "all_scores.parquet", columns=["target", "state", "fold"],
                                filters=[("method", "=", "raw"), ("panel", "=", "native")])
        archived = pd.read_parquet(base / "all_selections.parquet", filters=[("panel", "=", "native")]).rename(
            columns={"condition": "held_state"})
    return raw, folds.rename(columns={"state": "held_state"}), archived


def verify(cohort, directory):
    rows = pd.read_parquet(directory / "predictions.parquet", filters=[("cohort", "=", cohort)])
    key = ["target", "held_state"]
    rows = rows.set_index(key, verify_integrity=True).sort_index()
    targets = sorted(set(rows.index.get_level_values("target")))
    states = SPEC["cohorts"][cohort]["states"]
    n = len(targets)
    assert n == SPEC["cohorts"][cohort]["targets"] and len(rows) == 3 * n
    raw, folds, archived = source_inputs(cohort)
    assert_equal(rows.fold, folds.set_index(key).loc[rows.index, "fold"])
    source = raw.set_index(key).loc[rows.index]
    assert_equal(source["count"], rows.held_distal_count)
    assert_equal(source["count"].eq(0), rows.observed_zero)
    groups = pd.read_csv(directory / "fold_fits.csv").query("cohort == @cohort").set_index("fold")
    source["log"] = np.log1p(source["count"])
    source["abs_cis"] = source.cis.abs()
    source["zero"] = source["count"].eq(0)
    k = (n + 9) // 10
    for h in states:
        part = rows.xs(h, level="held_state")
        a, b = [source.xs(s, level="held_state") for s in states if s != h]
        features = np.column_stack([(a["log"] + b["log"]) / 2, np.abs(a["log"] - b["log"]),
                                    (a["zero"].astype(int) + b["zero"].astype(int)) / 2,
                                    (a["abs_cis"] + b["abs_cis"]) / 2, (a["expr"] + b["expr"]) / 2])
        assert_equal(features, part[FEATURES])
        for fold, fit in groups.iterrows():
            test = part.fold.eq(fold)
            training = part.loc[~test]
            prevalence = (training.observed_zero.sum() + .5) / (len(training) + 1)
            assert_equal(part.loc[test, "prob_prevalence"], prevalence)
            count_by_history = training.groupby("other_zero_fraction").observed_zero.agg(["size", "sum"])
            for level, held in part.loc[test].groupby("other_zero_fraction"):
                ref_n = count_by_history.loc[level, "size"] if level in count_by_history.index else 0
                rate = (count_by_history.loc[level, "sum"] + .5) / (ref_n + 1) if ref_n >= 10 else prevalence
                assert_equal(held.prob_zero_history, rate)
                assert_equal(held.history_training_cell_n, ref_n)
            if fit.fit_status == "fit":
                params = json.loads(fit.coefficients)
                normalized = (features[test] - json.loads(fit.numeric_means)) / json.loads(fit.numeric_scales)
                logistic = expit(fit.intercept + params[f"held_{h}"] + normalized @ [params[v] for v in FEATURES])
                assert_equal(part.loc[test, "prob_direct_logistic"], logistic)
            else:
                assert_equal(part.loc[test, "prob_direct_logistic"], prevalence)
            for model in ("prevalence", "zero_history", "direct_logistic"):
                score = part.loc[test, f"prob_{model}"].to_numpy()
                assert_equal(part.loc[test, f"allocation_{model}"], allocation(score, k * test.sum() / n))
        for model in ("prevalence", "zero_history", "direct_logistic"):
            assert_equal(part[f"global_allocation_{model}"], allocation(part[f"prob_{model}"].to_numpy(), k))
    history = archived.pivot(index=key, columns="method", values="selected").loc[rows.index]
    for name in history.columns:
        assert_equal(rows[f"allocation_{name}"], history[name])
    y = rows.observed_zero.to_numpy()
    gain = (rows.prob_zero_history.to_numpy() - y) ** 2 - (rows.prob_direct_logistic.to_numpy() - y) ** 2
    by_target = pd.Series(gain, index=rows.index).unstack("held_state").loc[targets, states].to_numpy()
    gains = pd.read_csv(directory / "contrasts.csv").query(
        "cohort == @cohort and method == 'direct_logistic' and comparator == 'zero_history' and metric == 'brier_gain'"
    ).set_index("held_state")
    assert_equal(by_target.mean(axis=0), gains.loc[states, "benefit"])
    assert_equal(by_target.mean(), gains.loc["All", "benefit"])
    if bool(gains.loc["All", "eligible"]):
        rng = np.random.default_rng(SPEC["bootstrap"]["seed"])
        chunk = 100
        total = SPEC["bootstrap"]["replicates"]
        samples = []
        for offset in range(0, total, chunk):
            idx = rng.integers(0, n, size=(min(chunk, total - offset), n))
            samples.append(by_target[idx].mean(axis=1))
        sample = np.vstack(samples)
        for j, state in enumerate(states):
            assert_equal(np.quantile(sample[:, j], [.025, .975]), gains.loc[state, ["ci_low", "ci_high"]].astype(float))
        assert_equal(np.quantile(sample.mean(axis=1), [.025, .975]), gains.loc["All", ["ci_low", "ci_high"]].astype(float))
    return {"cohort": cohort, "independent_probability_values": 3 * len(rows),
            "source_feature_values": len(FEATURES) * len(rows), "replayed_archived_flags": int(history.size),
            "primary_intervals_replayed": 4 if bool(gains.loc["All", "eligible"]) else 0}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "results")
    args = parser.parse_args()
    reports = [verify(name, args.out) for name in SPEC["cohorts"]]
    receipt = json.dumps(reports, indent=2)
    (args.out / "independent_checks.json").write_text(receipt + "\n", encoding="utf-8")
    print(receipt)
