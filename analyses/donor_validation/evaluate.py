"""Evaluate locked source shortlists in the complementary donor pair."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

PAIRS = {"AB": "CD", "CD": "AB", "AC": "BD", "BD": "AC", "AD": "BC", "BC": "AD"}
STATES = ("Rest", "Stim8hr", "Stim48hr")
CELLS = tuple(product(PAIRS, STATES))
RULES = ("zero_history", "raw", "uniform", "direct")
EXPOSURES = ("none", "one", "two")
ALL_RULES = RULES + EXPOSURES
CONTRASTS = (
    ("zero_history", "uniform"), ("raw", "uniform"), ("zero_history", "raw"),
    ("direct", "uniform"), ("direct", "zero_history"), ("two", "none"),
)
KEY = ["source_pair", "held_state"]
SEED = 202612071
DRAWS = 2000
MIN_DRAWS = 1900


def verify_locks(lists, audit):
    from analyses.donor_validation.policies import source_list_digest

    if audit.duplicated(KEY).any() or set(map(tuple, audit[KEY].to_numpy())) != set(CELLS):
        raise ValueError("Expected 18 unique pair and condition locks")
    if not set(map(tuple, lists[KEY].drop_duplicates().to_numpy())) <= set(CELLS):
        raise ValueError("Unexpected source comparison")
    if lists.target.isna().any() or lists.duplicated(KEY + ["target"]).any():
        raise ValueError("Missing or duplicate locked target")
    for row in audit.itertuples(index=False):
        group = lists[(lists.source_pair == row.source_pair) & (lists.held_state == row.held_state)]
        n, k = len(group), int(row.budget)
        if n != row.candidates or k != (n + 9) // 10 or not group.budget.eq(k).all():
            raise ValueError("Source inventory or shortlist capacity changed")
        if source_list_digest(group, row.source_pair, row.held_state) != row.list_sha256:
            raise ValueError(f"Source shortlist digest differs for {row.source_pair} {row.held_state}")
        for name in RULES:
            a = group["weight_" + name].to_numpy(float)
            if name == "direct" and row.direct_status != "available":
                if np.isfinite(a).any():
                    raise ValueError("Unavailable direct rule has selection weights")
                continue
            if (not np.isfinite(a).all() or np.any(a < -1e-12) or np.any(a > 1 + 1e-12)
                    or not np.isclose(a.sum(), k, atol=1e-9, rtol=0)):
                raise ValueError(f"Invalid fixed shortlist weights for {name}")


def join_outcomes(lists, donor_rows):
    keys = ["pair", "target", "state"]
    source = donor_rows[keys + ["count"]].copy()
    if "status" in donor_rows:
        source["destination_status"] = donor_rows["status"].to_numpy()
    else:
        source["destination_status"] = np.where(source["count"].notna(), "measured", "no_finite_distal_test")
    if source[keys].isna().any().any() or source.duplicated(keys).any():
        raise ValueError("Ambiguous donor endpoint keys")
    if not set(source.pair.unique()) <= set(PAIRS) or not set(source.state.unique()) <= set(STATES):
        raise ValueError("Unrecognized donor pair or held condition")
    count = source["count"].to_numpy(dtype=float, na_value=np.nan)
    observed = ~np.isnan(count)
    if (not np.isfinite(count[observed]).all() or np.any(count[observed] < 0)
            or np.any(count[observed] != np.floor(count[observed]))):
        raise ValueError("Destination counts must be nonnegative measured integers or missing")
    source = source.rename(columns={"pair": "destination_pair", "state": "held_state",
                                    "count": "destination_count"})
    selection = lists.assign(destination_pair=lists.source_pair.map(PAIRS))
    if selection.destination_pair.isna().any():
        raise ValueError("Unknown source pair")
    joined = selection.merge(source, on=["destination_pair", "target", "held_state"],
                             how="left", sort=False, validate="one_to_one", indicator=True)
    joined["destination_status"] = joined.destination_status.fillna("not_in_source_modality")
    joined["has_destination_row"] = joined.pop("_merge").eq("both") & joined.destination_status.ne("not_in_source_modality")
    joined["evaluated"] = joined.destination_count.notna()
    joined["zero"] = joined.destination_count.eq(0).astype("boolean").mask(~joined.evaluated)
    return joined


def bound_difference(weights, comparison, outcome):
    """Sharp paired bounds for shared missing binary outcomes and normalized weights."""
    coefficient = np.asarray(weights) - np.asarray(comparison)
    observed = np.isfinite(outcome)
    known = np.dot(coefficient[observed], outcome[observed])
    unknown = coefficient[~observed]
    return known + np.minimum(unknown, 0).sum(), known + np.maximum(unknown, 0).sum()


def bootstrap_rates(design, draws, seed):
    """Return a rate per cell and rule with one multiplicity per target across the design."""
    ntarget, ncell, nrule, _ = design.shape
    if ntarget == 0:
        return np.full((draws, ncell, nrule), np.nan)
    flat = np.ascontiguousarray(design.reshape(ntarget, -1))
    rng = np.random.Generator(np.random.PCG64(seed))
    rates = np.full((draws, ncell, nrule), np.nan)
    for first in range(0, draws, 64):
        size = min(64, draws - first)
        sampled = rng.integers(ntarget, size=(size, ntarget))
        sampled += ntarget * np.arange(size)[:, None]
        multiplicity = np.bincount(sampled.ravel(), minlength=size * ntarget).reshape(size, ntarget)
        sums = (multiplicity.astype(float) @ flat).reshape(size, ncell, nrule, 2)
        num, den = sums[..., 0], sums[..., 1]
        np.divide(100 * num, den, out=rates[first:first + size], where=den > 0)
    return rates


def interval(draws, minimum):
    finite = draws[np.isfinite(draws)]
    if len(finite) < minimum or not len(finite):
        return np.nan, np.nan, len(finite)
    lo, hi = np.percentile(finite, [2.5, 97.5])
    return float(lo), float(hi), len(finite)


def complete_mean(values):
    return float(np.mean(values)) if np.isfinite(values).all() else np.nan


def cell_statistics(group, targets, design):
    n, k = len(group), (len(group) + 9) // 10
    measured = group.evaluated.to_numpy(dtype=bool)
    hit = group.zero.to_numpy(dtype=float, na_value=0.)
    count = group.prior_zeros.to_numpy()
    if not np.isin(count, (0, 1, 2)).all():
        raise ValueError("Invalid source zero history")
    idx = targets.get_indexer(group.target)
    if (idx < 0).any() or len(set(idx)) != len(idx):
        raise ValueError("Target key differs across the target bootstrap and locked list")
    observed_outcome = np.where(measured, hit, np.nan)
    evaluated = int(measured.sum())
    events = int(hit.sum())
    base = dict(candidates=n, budget=k, evaluated=evaluated, evaluated_zero=events,
                evaluated_nonzero=evaluated-events)
    gate = evaluated >= 100 and min(events, evaluated-events) >= 20
    rule_rows, weights = {}, {}
    for m, name in enumerate(ALL_RULES):
        if name in RULES:
            sel = group["weight_" + name].to_numpy(float)
            capacity = k
        else:
            sel = (count == EXPOSURES.index(name)).astype(float)
            capacity = int(sel.sum())
        available = bool(capacity and np.isfinite(sel).all())
        if available:
            if not np.isclose(sel.sum(), capacity, rtol=0, atol=1e-9):
                raise ValueError("Selection weights differ from locked budget")
            weights[name] = sel / capacity
            positive = float(np.dot(sel, hit))
            assessed = float(np.dot(sel, measured))
            missing = float(np.dot(sel, ~measured))
            design[idx, m, 0] = sel * hit
            design[idx, m, 1] = sel * measured
            coverage = 100 * assessed / capacity
            yield_pct = 100 * positive / assessed if assessed > 0 else np.nan
            lo, hi = 100 * positive / capacity, 100 * (positive + missing) / capacity
        else:
            positive = assessed = missing = coverage = yield_pct = lo = hi = np.nan
            if capacity == 0 and name in EXPOSURES:
                positive = assessed = missing = 0.
        rule_rows[name] = dict(**base, rule=name, capacity=capacity,
                               selected_observed=assessed, selected_missing=missing,
                               selected_zeros=positive, coverage_pct=coverage, yield_pct=yield_pct,
                               full_low_pct=lo, full_high_pct=hi,
                               available=available)
    primary_gate = bool(gate and all(rule_rows[name]["selected_observed"] >= 20 - 1e-9
                                    for name in ("zero_history", "uniform")))
    for record in rule_rows.values():
        record["primary_cell_gate"] = primary_gate
        record["gated"] = primary_gate and record["available"]
    comparison_rows = {}
    for a, b in CONTRASTS:
        left, right = rule_rows[a], rule_rows[b]
        difference = left["yield_pct"] - right["yield_pct"]
        available = a in weights and b in weights
        lo, hi = (np.array(bound_difference(weights[a], weights[b], observed_outcome)) * 100
                  if available else (np.nan, np.nan))
        name = a + "_minus_" + b
        comparison_rows[name] = dict(**base, contrast=name, difference_pp=difference, full_low_pp=lo,
                                     full_high_pp=hi, primary_cell_gate=primary_gate, gated=left["gated"] and right["gated"],
                                     available=available)
    return rule_rows, comparison_rows


def annotate_estimate(row, draws, metric, minimum):
    comparison = metric == "difference_pp"
    suffix = "pp" if comparison else "pct"
    lo, hi, valid = interval(draws, minimum)
    row.update({f"ci_low_{suffix}": lo, f"ci_high_{suffix}": hi, "valid_draws": valid})
    if not row["available"]:
        status = "unavailable"
    elif not np.isfinite(row[metric]):
        status = "unevaluable"
    elif not row["gated"]:
        status = "underpowered"
    elif not np.isfinite(lo):
        status = "insufficient_bootstrap_draws"
    else:
        status = "descriptive"
    row["status"] = status
    row["cells_estimated"] = int(np.isfinite(row[metric]))
    row["cells_passing"] = int(row["gated"])
    row["cells_planned"] = 1


def aggregate(rows, name, bootstrap, minimum):
    comparison = "contrast" in rows[0]
    metric = "difference_pp" if comparison else "yield_pct"
    suffix = "pp" if comparison else "pct"
    key = "contrast" if comparison else "rule"
    row = dict(scope="all", source_pair="all", destination_pair="all", held_state="all")
    row[key] = name
    # Counts in this row are target appearances or selection equivalents across the 18 cells.
    for column in ("candidates", "budget", "evaluated", "evaluated_zero", "evaluated_nonzero"):
        row[column] = sum(r[column] for r in rows)
    if not comparison:
        for column in ("capacity", "selected_observed", "selected_missing", "selected_zeros"):
            row[column] = sum(r[column] for r in rows)
        row["coverage_pct"] = 100 * row["selected_observed"] / row["capacity"] if row["capacity"] else np.nan
    for column in (metric, f"full_low_{suffix}", f"full_high_{suffix}"):
        row[column] = complete_mean([r[column] for r in rows])
    row["available"] = all(r["available"] for r in rows)
    row["gated"] = all(r["gated"] for r in rows)
    row["primary_cell_gate"] = all(r["primary_cell_gate"] for r in rows)
    annotate_estimate(row, bootstrap.mean(axis=1), metric, minimum)
    row.update(cells_planned=len(rows), cells_estimated=sum(r["cells_estimated"] for r in rows),
               cells_passing=sum(r["cells_passing"] for r in rows))
    if comparison and name == "zero_history_minus_uniform" and row["status"] == "descriptive":
        if row["ci_low_pp"] > 0:
            row["status"] = "supported_full_budget" if row["full_low_pp"] > 0 else "supported_conditional_only"
        elif row[metric] < 0:
            row["status"] = "contrary_estimate"
        else:
            row["status"] = "inconclusive"
    return row


def evaluate(joined, draws=DRAWS, minimum=MIN_DRAWS, seed=SEED):
    if not 1 <= minimum <= draws:
        raise ValueError("Invalid bootstrap settings")
    targets = pd.Index(sorted(joined.target.unique()))
    design = np.zeros((len(targets), len(CELLS), len(ALL_RULES), 2))
    data = {name: [] for name in ALL_RULES}
    differences = {a + "_minus_" + b: [] for a, b in CONTRASTS}
    for c, (pair, state) in enumerate(CELLS):
        group = joined[(joined.source_pair == pair) & (joined.held_state == state)]
        meta = dict(scope="cell", source_pair=pair, destination_pair=PAIRS[pair], held_state=state)
        cell, contrasts = cell_statistics(group, targets, design[:, c])
        for name, record in cell.items():
            data[name].append({**meta, **record})
        for name, record in contrasts.items():
            differences[name].append({**meta, **record})
    rates = bootstrap_rates(design, draws, seed)
    for m, name in enumerate(ALL_RULES):
        local = rates[:, :, m]
        for c, row in enumerate(data[name]):
            annotate_estimate(row, local[:, c], "yield_pct", minimum)
        data[name].append(aggregate(data[name], name, local, minimum))
    for a, b in CONTRASTS:
        name = a + "_minus_" + b
        local = rates[:, :, ALL_RULES.index(a)] - rates[:, :, ALL_RULES.index(b)]
        for c, row in enumerate(differences[name]):
            annotate_estimate(row, local[:, c], "difference_pp", minimum)
        differences[name].append(aggregate(differences[name], name, local, minimum))
    yields = pd.DataFrame(r for name in RULES for r in data[name])
    exposure = pd.DataFrame(r for name in EXPOSURES for r in data[name])
    exposure["prior_zeros"] = exposure.rule.map({name: k for k, name in enumerate(EXPOSURES)})
    exposure = exposure.rename(columns={"capacity": "exposure_candidates", "selected_observed": "exposure_evaluated",
                                        "selected_missing": "exposure_missing", "selected_zeros": "exposure_zero"})
    contrasts = pd.DataFrame(r for group in differences.values() for r in group)
    return yields, contrasts, exposure.drop(columns="rule")


def run(list_dir, rows, out):
    lists = pd.read_parquet(list_dir / "lists.parquet")
    audit = pd.read_csv(list_dir / "source_list_audit.csv")
    verify_locks(lists, audit)
    joined = join_outcomes(lists, pd.read_parquet(rows, columns=["pair", "target", "state", "count", "status"]))
    joined = joined.merge(audit[KEY + ["list_sha256"]], on=KEY, how="left", validate="many_to_one")
    yields, contrasts, exposures = evaluate(joined)
    out.mkdir(parents=True, exist_ok=True)
    joined.to_parquet(out / "donor_evaluated.parquet", index=False)
    for name, table in (("donor_yields", yields), ("donor_contrasts", contrasts), ("donor_exposures", exposures)):
        table.to_csv(out / (name + ".csv"), index=False)


if __name__ == "__main__":
    result_dir = Path(__file__).resolve().parent / "results"
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--lists", type=Path, default=result_dir / "source_lock")
    cli.add_argument("--rows", type=Path, default=result_dir / "donor_rows.parquet")
    cli.add_argument("--out", type=Path, default=result_dir)
    args = cli.parse_args()
    run(args.lists, args.rows, args.out)
