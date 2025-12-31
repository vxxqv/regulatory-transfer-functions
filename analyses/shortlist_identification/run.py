"""Identify recovery of low observed detection counts on the archived shortlists."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from analyses.endpoint_sensitivity.run import digest, integer_selection


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SPEC = json.loads((HERE / "protocol.json").read_text())
METHODS = SPEC["methods"]
RIDGE = METHODS.index(SPEC["comparator"])
BINARY = ("zero_count", "inclusive_cutoff")
SEED, DRAWS = 20261205, 2000


@dataclass(frozen=True)
class Allocation:
    lower: int
    expectation: float
    upper: int
    variance: float


def identify(difference, below, boundary, places):
    """Hit counts for all choices of exactly 'places' common boundary members."""
    boundary_d = difference[boundary]
    n = len(boundary_d)
    if not 0 < places <= n:
        raise ValueError("Invalid allocation at the observed cutoff")
    fixed = int(difference[below].sum())
    d = np.sort(boundary_d)
    spread = places * (n - places) * np.var(d) / (n - 1) if n > 1 else 0.0
    return Allocation(fixed + int(d[:places].sum()), fixed + places * float(d.mean()),
                      fixed + int(d[-places:].sum()), float(spread))


def direction(lo, hi):
    if lo > 0:
        return "strictly positive"
    if hi < 0:
        return "strictly negative"
    if lo == hi == 0:
        return "zero throughout"
    if lo == 0:
        return "nonnegative"
    if hi == 0:
        return "nonpositive"
    return "either direction"


def category_ranges(bounds, budget):
    count = len(bounds)
    factor = 100 / (budget * count)
    lo, hi = sum(b.lower for b in bounds), sum(b.upper for b in bounds)
    return dict(lower_pp=lo * factor, uniform_pp=sum(b.expectation for b in bounds) * factor,
                upper_pp=hi * factor, tie_sd_pp=np.sqrt(sum(b.variance for b in bounds)) * factor,
                direction=direction(lo, hi))


def paired_bounds(observed, selected, comparator):
    """Sharp single-condition percentage-point bounds under one common cutoff-tie resolution."""
    counts, a, b = (np.asarray(x) for x in (observed, selected, comparator))
    if counts.ndim != 1 or not len(counts) or counts.shape != a.shape or counts.shape != b.shape:
        raise ValueError("Supply one count and two shortlist indicators for each observed target")
    if counts.dtype.kind not in "iuf" or not np.isfinite(counts).all() or (counts < 0).any():
        raise ValueError("Observed counts must be nonnegative finite integers")
    if np.any(counts != np.floor(counts)) or not np.isin(a, (0, 1)).all() or not np.isin(b, (0, 1)).all():
        raise ValueError("Counts must be integers and shortlist masks must contain only zero or one")
    k = int(a.sum())
    if not k or k != int(b.sum()):
        raise ValueError("Both shortlists must have the same positive number of entries")
    cutoff = np.partition(counts, k - 1)[k - 1]
    below, boundary = counts < cutoff, counts == cutoff
    places = k - int(below.sum())
    result = identify(a.astype(int) - b.astype(int), below, boundary, places)
    return {**category_ranges([result], k), "cutoff_count": int(cutoff),
            "boundary_slots": int(boundary.sum()), "boundary_places": places,
            "selected_per_state": k, "targets": len(counts)}


def load_cohort(cohort, spec):
    states = spec["states"]
    if cohort == "CD4":
        base = ROOT / "analyses/score_benchmark/results"
        flags = pd.read_parquet(base / "all_target_selections.parquet").rename(columns={"held_state": "state"})
        base = ROOT / "analyses/response_calibration/results"
        scores = pd.read_parquet(base / "all_method_scores.parquet",
                                 columns=["method", "target", "state", "score"])
        columns = {"target_contrast": "target", "culture_condition": "state", "n_downstream": "distal_count"}
        counts = pd.read_parquet(ROOT / "analyses/primary/results/transfer_phenotypes.parquet",
                                 columns=list(columns)).rename(columns=columns)
    else:
        base = ROOT / "analyses/independent_prioritisation/results"
        panel = [("panel", "=", spec["panel"])]
        flags = pd.read_parquet(base / "all_selections.parquet", filters=panel).rename(columns={"condition": "state"})
        scores = pd.read_parquet(base / "all_scores.parquet", filters=panel,
                                 columns=["method", "target", "state", "score"])
        counts = pd.read_csv(base / "target_condition_response.csv", usecols=["state", "target", "distal_count"])
    endpoints = pd.read_parquet(ROOT / "analyses/endpoint_sensitivity/results/target_endpoints.parquet",
                                filters=[("cohort", "=", cohort)]).rename(columns={"held_state": "state"})
    targets = sorted(endpoints.target.unique())
    n = len(targets)
    if n != spec["targets"] or set(targets) != set(flags.target) or spec["budget"] != (n + 9) // 10:
        raise ValueError(f"Unexpected target inventory for {cohort}")

    def table(frame, column):
        active = frame[frame.target.isin(targets)]
        if len(active) != n * len(states):
            raise ValueError(f"Incorrect row count for {column} in {cohort}")
        values = active.pivot(index="target", columns="state", values=column).loc[targets, states]
        if values.isna().any().any():
            raise ValueError(f"Missing {column} in {cohort}")
        return values.to_numpy()

    counts = table(counts, "distal_count")
    if (counts < 0).any() or not np.array_equal(counts, counts.astype(np.int64)):
        raise ValueError("Detection counts must be nonnegative integers")
    counts = counts.astype(np.int64)
    np.testing.assert_allclose(np.log1p(counts), table(endpoints, "raw_log_burden"), rtol=0, atol=1e-13)
    membership = table(endpoints, "bottom_decile_membership")
    if set(flags.method) != set(METHODS) or set(scores.method) != set(METHODS):
        raise ValueError("Unexpected list of benchmark methods")
    selections = np.stack([table(flags[flags.method == m], "selected") for m in METHODS])
    if not np.isin(selections, [False, True]).all():
        raise ValueError("Invalid archived membership")
    selections = selections.astype(np.int64)
    groups = []
    for m, method in enumerate(METHODS):
        values = table(scores[scores.method == method], "score")
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite score")
        groups.append([np.unique(col, return_inverse=True)[1] for col in values.T])
        reproduced = integer_selection(groups[-1], np.ones(n, dtype=int), spec["budget"])
        np.testing.assert_array_equal(reproduced, selections[m])
    return counts, membership, selections, groups


def empirical_cutoffs(grouped_counts, weights, budget):
    cuts = []
    for levels, inverse in grouped_counts:
        mass = np.bincount(inverse, weights=weights, minlength=len(levels)).cumsum()
        cuts.append(levels[np.searchsorted(mass, budget, side="left")])
    return np.asarray(cuts)


def binary_intervals(counts, score_groups, budget):
    n, conditions = counts.shape
    grouped_counts = [np.unique(col, return_inverse=True) for col in counts.T]
    zero = counts == 0
    rng = np.random.default_rng(SEED)
    contrasts = np.empty((DRAWS, len(METHODS), conditions + 1, len(BINARY)))
    for b in range(DRAWS):
        w = np.bincount(rng.integers(n, size=n), minlength=n)
        cutoffs = empirical_cutoffs(grouped_counts, w, budget)
        selected = np.stack([integer_selection(groups, w, budget) for groups in score_groups])
        difference = selected - selected[RIDGE]
        for e, active in enumerate((zero, counts <= cutoffs)):
            contrasts[b, :, :conditions, e] = (difference * active).sum(axis=1) * (100 / budget)
        contrasts[b, :, -1, :] = contrasts[b, :, :conditions, :].mean(axis=1)
    return np.quantile(contrasts, [0.025, 0.975], axis=0)


def analyse(cohort, spec, old_yields, old_contrasts):
    counts, membership, selections, score_groups = load_cohort(cohort, spec)
    n, conditions = counts.shape
    budget = spec["budget"]
    states = spec["states"]
    cuts = np.partition(counts, budget - 1, axis=0)[budget - 1]
    below = counts < cuts
    boundary = counts == cuts
    places = budget - below.sum(axis=0)
    expected = below + boundary * (places / boundary.sum(axis=0))
    np.testing.assert_allclose(expected, membership, rtol=0, atol=1e-14)
    np.testing.assert_array_equal(selections.sum(axis=1), np.full((len(METHODS), conditions), budget))
    intervals = binary_intervals(counts, score_groups, budget)
    paired_rows, list_rows, recovery_rows = [], [], []
    for m, method in enumerate(METHODS):
        paired, absolute = [], []
        for h in range(conditions):
            observed = selections[m, :, h]
            gain = observed - selections[RIDGE, :, h]
            both = (below[:, h], boundary[:, h], int(places[h]))
            a, p = identify(observed, *both), identify(gain, *both)
            absolute.append(a)
            paired.append(p)
            prev = old_yields.loc[(cohort, states[h], method)]
            np.testing.assert_allclose([a.expectation, a.expectation / budget],
                                       [prev.credited_hits, prev.hit_fraction], rtol=0, atol=1e-10)
            np.testing.assert_array_equal([int(cuts[h]), int(below[:, h].sum()), int(boundary[:, h].sum())],
                                          [prev.boundary_distal_count, prev.below_boundary, prev.tied_at_boundary])

        for idx, state in enumerate([*states, "All"]):
            hs = list(range(conditions)) if state == "All" else [idx]
            shape = dict(cohort=cohort, held_state=state, method=method, targets=n,
                         selected_per_state=budget, target_state_slots=n * len(hs),
                         selected_slots=budget * len(hs))
            p = category_ranges([paired[h] for h in hs], budget)
            old = old_contrasts.loc[(cohort, state, method)]
            np.testing.assert_allclose(p["uniform_pp"], 100 * old.benefit, rtol=0, atol=2e-12)
            diff = selections[m] - selections[RIDGE]
            paired_rows.append({**shape, "comparator": METHODS[RIDGE], **p,
                                "target_ci_low_pp": 100 * old.ci_low, "target_ci_high_pp": 100 * old.ci_high,
                                "fixed_hit_difference": int((diff[:, hs] * below[:, hs]).sum()),
                                "boundary_candidate_only": int(((diff[:, hs] == 1) & boundary[:, hs]).sum()),
                                "boundary_ridge_only": int(((diff[:, hs] == -1) & boundary[:, hs]).sum()),
                                "boundary_equal": int(((diff[:, hs] == 0) & boundary[:, hs]).sum()),
                                "shared_selected_slots": int((selections[m][:, hs] * selections[RIDGE][:, hs]).sum())})
            a = category_ranges([absolute[h] for h in hs], budget)
            list_rows.append({**shape, "strictly_below_slots": int(below[:, hs].sum()),
                              "boundary_slots": int(boundary[:, hs].sum()),
                              "boundary_places": int(places[hs].sum()),
                              "cutoff_count": int(cuts[idx]) if state != "All" else None,
                              "lower_hits": sum(absolute[h].lower for h in hs),
                              "uniform_hits": sum(absolute[h].expectation for h in hs),
                              "upper_hits": sum(absolute[h].upper for h in hs),
                              **{k: v for k, v in a.items() if k != "direction"}})
            for e, outcome in enumerate((counts == 0, counts <= cuts)):
                positives = int(outcome[:, hs].sum())
                captured = int((outcome[:, hs] * selections[m][:, hs]).sum())
                ridge_hits = int((outcome[:, hs] * selections[RIDGE][:, hs]).sum())
                k = shape["selected_slots"]
                recovery_rows.append({**shape, "comparator": METHODS[RIDGE], "endpoint": BINARY[e],
                                      "positive_slots": positives, "selected_positive_slots": captured,
                                      "ridge_selected_positive_slots": ridge_hits, "precision": captured / k,
                                      "recall": captured / positives if positives else None,
                                      "gain_pp": (captured - ridge_hits) * 100 / k,
                                      "target_ci_low_pp": intervals[0, m, idx, e],
                                      "target_ci_high_pp": intervals[1, m, idx, e]})
    return (paired_rows, list_rows, recovery_rows), {
        "targets": n, "states": conditions, "raw_count_and_membership_rows_checked": n * conditions,
        "reconstructed_membership_flags": int(selections.size),
        "fractional_list_yields_reproduced": len(METHODS) * conditions,
        "archived_uniform_paired_estimates_reproduced": len(paired_rows)}


def write_results(output):
    for rel, wanted in SPEC["source_sha256"].items():
        if digest(ROOT / rel) != wanted:
            raise ValueError(f"Frozen input differs: {rel}")
    base = ROOT / "analyses/endpoint_sensitivity/results"
    keys = ["cohort", "held_state", "method"]
    old_yields = pd.read_csv(base / "decision_yields.csv").set_index(keys, verify_integrity=True)
    prev = pd.read_csv(base / "contrasts.csv")
    old_contrasts = prev[prev.endpoint.eq("bottom_decile_hit_fraction")].set_index(keys, verify_integrity=True)
    parts = [[], [], []]
    receipt = {}
    for cohort, spec in SPEC["cohorts"].items():
        tables, receipt[cohort] = analyse(cohort, spec, old_yields, old_contrasts)
        for rows, extra in zip(parts, tables):
            rows.extend(extra)
    output.mkdir(parents=True, exist_ok=True)
    for name, rows in zip(["paired_bounds", "list_bounds", "threshold_recovery"], parts):
        pd.DataFrame(rows).to_csv(output / f"{name}.csv", index=False, float_format="%.13g")
    receipt = {"source_hashes_verified": len(SPEC["source_sha256"]), "cohorts": receipt,
               "paired_target_bootstrap_draws_per_cohort": DRAWS, "bootstrap_seed": SEED}
    (output / "verification.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "results")
    write_results(parser.parse_args().output)
