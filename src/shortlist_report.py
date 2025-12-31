"""Evaluate a fixed 10% shortlist across three measured conditions using saved scores."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from analyses.endpoint_sensitivity.run import integer_selection, low_membership
from analyses.shortlist_identification.run import paired_bounds


def report(frame, states):
    fields = ["target", "state", "method", "fold", "score", "observed_log_burden"]
    missing = set(fields).difference(frame)
    if missing or len(states) != 3 or len(set(states)) != 3:
        raise ValueError(f"Supply three distinct states and all score columns. Missing columns: {sorted(missing)}")
    frame = frame[fields].copy()
    ids = ["target", "state", "method", "fold"]
    if frame[ids].isna().any().any() or frame[ids].astype(str).apply(lambda col: col.str.strip().eq("")).any().any():
        raise ValueError("Target, state, method and target fold must be recorded")
    for col in ids:
        frame[col] = frame[col].astype(str)
    if not set(states).issubset(frame.state.unique()):
        raise ValueError("At least one requested state is absent")
    methods = sorted(frame.method.unique())
    targets = pd.Index(sorted(frame.target.unique()), name="target")
    data = frame.loc[frame.state.isin(states)].copy()
    if data.duplicated(["target", "state", "method"]).any():
        raise ValueError("Duplicate target, state and method record")
    for col in ["score", "observed_log_burden"]:
        data[col] = pd.to_numeric(data[col], errors="raise")
    if not np.isfinite(data[["score", "observed_log_burden"]]).all().all() or (data.observed_log_burden < 0).any():
        raise ValueError("Scores must be finite and observed log counts nonnegative")
    if data.groupby("target").fold.nunique().gt(1).any():
        raise ValueError("A target appears in multiple folds")
    if data.groupby(["target", "state"]).observed_log_burden.nunique().gt(1).any():
        raise ValueError("Methods disagree on the observed count for a target and state")
    rows = data.groupby("target").size().reindex(targets, fill_value=0)
    inventory = pd.DataFrame({"score_rows": rows, "expected_rows": 3 * len(methods)})
    inventory["eligible"] = inventory.score_rows.eq(inventory.expected_rows)
    complete = inventory.index[inventory.eligible]
    if len(complete) < 2 or data.loc[data.target.isin(complete), "fold"].nunique() < 2:
        raise ValueError("At least two complete targets in different held-out folds are required")
    data = data.loc[data.target.isin(complete)]
    raw = data.drop_duplicates(["target", "state"]).pivot(
        index="target", columns="state", values="observed_log_burden").loc[complete, states].to_numpy()
    n = len(complete)
    k = (n + 9) // 10
    weights = np.ones(n, dtype=int)
    truths = [low_membership(np.unique(raw[:, h], return_inverse=True)[1], weights, k) for h in range(3)]
    decisions, summaries = [], []
    for method in methods:
        scores = data.loc[data.method.eq(method)].pivot(index="target", columns="state", values="score")
        values = scores.loc[complete, states].to_numpy()
        groups = [np.unique(column, return_inverse=True)[1] for column in values.T]
        selected = integer_selection(groups, weights, k).astype(bool)
        for h, state in enumerate(states):
            credit, boundary, below, tied, share = truths[h]
            keep = selected[:, h]
            decisions.append(pd.DataFrame({"target": complete, "held_state": state, "method": method,
                                           "selected": keep, "held_log_burden": raw[:, h],
                                           "low_count_credit": credit}))
            summaries.append(dict(held_state=state, method=method, eligible=n, selected=k,
                                  mean_held_log_burden=raw[keep, h].mean(), credited_hits=credit[keep].sum(),
                                  hit_fraction=credit[keep].mean(), random_hit_fraction=k/n,
                                  boundary_log_burden=np.unique(raw[:, h])[boundary],
                                  below_boundary=below, tied_at_boundary=tied, boundary_credit=share))
    return inventory.reset_index(), pd.concat(decisions, ignore_index=True), pd.DataFrame(summaries)


def paired_report(decisions, reference=None):
    methods = sorted(decisions.method.unique())
    if reference is None:
        reference = "ridge" if "ridge" in methods else methods[0]
    if reference not in methods:
        raise ValueError(f"Reference method {reference!r} is absent from the score table")
    rows = []
    for state, group in decisions.groupby("held_state", sort=False):
        flags = group.pivot(index="target", columns="method", values="selected")
        observed = group.drop_duplicates("target").set_index("target").loc[flags.index, "held_log_burden"]
        # A monotone transform preserves the boundary and avoids rounding distinct observations together.
        levels, ranks = np.unique(observed, return_inverse=True)
        base = flags[reference].to_numpy()
        for method in methods:
            selected = flags[method].to_numpy()
            bounds = paired_bounds(ranks, selected, base)
            cutoff = levels[bounds.pop("cutoff_count")]
            zero = observed.to_numpy() == 0
            a, b = int((selected & zero).sum()), int((base & zero).sum())
            rows.append(dict(held_state=state, method=method, reference=reference, boundary_log_burden=cutoff,
                             zero_targets=int(zero.sum()), selected_zero=a, reference_zero=b,
                             zero_difference_pp=100*(a-b)/bounds["selected_per_state"], **bounds))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, required=True, help="Cross-fitted scores.csv from the scoring interface")
    parser.add_argument("--states", nargs=3, required=True, metavar=("FIRST", "SECOND", "THIRD"))
    parser.add_argument("--output", type=Path, required=True, help="New directory for the comparison")
    parser.add_argument("--reference-method", help="Paired comparison reference. Defaults to ridge when present, otherwise the first method alphabetically.")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output directory already exists")
    frame = pd.read_csv(args.scores, dtype={k: str for k in ["target", "state", "method", "fold"]},
                        keep_default_na=False, float_precision="round_trip")
    outputs = report(frame, args.states)
    comparisons = paired_report(outputs[1], args.reference_method)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temp:
        dest = Path(temp) / "report"
        dest.mkdir()
        for filename, data in zip(["inventory.csv", "decisions.csv", "summary.csv"], outputs, strict=True):
            data.to_csv(dest/filename, index=False)
        comparisons.to_csv(dest/"paired_bounds.csv", index=False)
        dest.rename(args.output)


if __name__ == "__main__":
    main()
