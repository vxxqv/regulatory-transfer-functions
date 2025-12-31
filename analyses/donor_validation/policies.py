"""Freeze source-pair shortlists before joining donor-held-out endpoints."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from analyses.direct_decision.run import fractional_selection
from analyses.score_benchmark.run_analysis import doubled_midranks


PAIRS = ("AB", "AC", "AD", "BC", "BD", "CD")
STATES = ("Rest", "Stim8hr", "Stim48hr")
SOURCE_COLUMNS = [
    "source_pair", "held_state", "target", "source_state_1", "source_state_2",
    "count_1", "count_2", "cis_1", "cis_2", "expr_1", "expr_2", "prior_zeros",
    "raw_midpercentile", "direct_probability", "fold", "budget",
    "weight_zero_history", "weight_raw", "weight_uniform", "weight_direct",
]


def target_fold(target):
    return int.from_bytes(hashlib.sha256(target.encode("utf-8")).digest(), "big") % 10


def source_list_digest(cell, source_pair=None, held_state=None):
    """Hash source-only records in canonical target order, including empty cells."""
    if len(cell):
        identities = cell[["source_pair", "held_state"]].drop_duplicates()
        if len(identities) != 1 or cell.target.duplicated().any():
            raise ValueError("List digest requires one cell and distinct targets")
        pair, state = identities.iloc[0]
        if source_pair not in (None, pair) or held_state not in (None, state):
            raise ValueError("Source list identity mismatch")
        source_pair, held_state = pair, state
    if source_pair not in PAIRS or held_state not in STATES:
        raise ValueError("Missing or invalid source list identity")
    body = cell.sort_values("target").to_csv(
        columns=SOURCE_COLUMNS, index=False, float_format="%.17g", na_rep="NA", lineterminator="\n"
    )
    return hashlib.sha256(f"donor-list-v1\n{source_pair}\n{held_state}\n{body}".encode("utf-8")).hexdigest()


def _numeric(rows, field):
    if field not in rows:
        return np.full(len(rows), np.nan)
    values = pd.to_numeric(rows[field], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    valid = np.isfinite(values)
    if field in ("count", "expr"):
        valid &= values >= 0
    if field == "count":
        valid &= values == np.floor(values)
    return np.where(valid, values, np.nan)


def _source_array(subset, field, targets):
    wide = subset.pivot(index="target", columns="state", values=field)
    return wide.reindex(index=targets, columns=STATES).to_numpy(dtype=float)


def _decisions(count, cis, expr, folds, candidates):
    n = len(count)
    features = np.full((n, 3, 5), np.nan)
    for h in range(3):
        a, b = [s for s in range(3) if s != h]
        logged = np.log1p(count[:, [a, b]])
        features[:, h] = np.column_stack([
            logged.mean(axis=1), np.abs(logged[:, 0] - logged[:, 1]),
            (count[:, [a, b]] == 0).mean(axis=1), np.abs(cis[:, [a, b]]).mean(axis=1),
            np.log1p(expr[:, [a, b]]).mean(axis=1),
        ])

    probabilities = np.full((n, 3), np.nan)
    reasons = [set() for _ in STATES]
    fold_audits = [{} for _ in STATES]
    finite_features = np.isfinite(features).all(axis=2)
    complete = np.isfinite(count).all(axis=1) & finite_features.all(axis=1)
    for h in range(3):
        if not candidates[:, h].any():
            reasons[h].add("empty_source_cohort")
            continue
        a, b = [s for s in range(3) if s != h]
        included = candidates[:, h]
        if not np.isfinite(cis[included][:, [a, b]]).all():
            reasons[h].add("missing_source_cis")
        if not np.isfinite(expr[included][:, [a, b]]).all():
            reasons[h].add("missing_source_control_expression")

    can_fit = np.array([not why for why in reasons])
    if not can_fit.any():
        return probabilities, reasons, fold_audits

    indicators = np.eye(3)
    for fold in range(10):
        test = (folds == fold)[:, None] & candidates
        active = can_fit & test.any(axis=0)
        if not active.any():
            continue
        train = complete & (folds != fold)
        events = (count[train] == 0).ravel()
        ntrain, hits = int(train.sum()), int(events.sum())
        misses = len(events) - hits
        reason = ""
        if ntrain < 20 or min(hits, misses) < 20:
            reason = "insufficient_source_training"
        else:
            training_values = features[train].reshape(-1, 5)
            scaler = StandardScaler().fit(training_values)
            training_x = np.column_stack([scaler.transform(training_values), np.tile(indicators, (ntrain, 1))])
            estimator = LogisticRegression(C=1., solver="lbfgs", max_iter=1000, tol=1e-8)
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("error", ConvergenceWarning)
                    estimator.fit(training_x, events)
                for h in np.flatnonzero(active):
                    held = test[:, h]
                    design = np.column_stack([
                        scaler.transform(features[held, h]), np.tile(indicators[h], (int(held.sum()), 1))
                    ])
                    probabilities[held, h] = estimator.predict_proba(design)[:, 1]
            except (ConvergenceWarning, ValueError, FloatingPointError):
                reason = "source_logistic_fit_failed"
        for h in np.flatnonzero(active):
            if reason:
                reasons[h].add(reason)
            fold_audits[h][str(fold)] = {
                "candidates": int(test[:, h].sum()), "training_targets": ntrain,
                "training_events": hits, "training_nonevents": misses, "status": reason or "fit",
            }

    for h in range(3):
        if not reasons[h] and not np.isfinite(probabilities[candidates[:, h], h]).all():
            reasons[h].add("missing_source_probability")
        if reasons[h]:
            probabilities[:, h] = np.nan
    return probabilities, reasons, fold_audits


def _allocate_descending(values, capacity):
    levels = np.unique(-values, return_inverse=True)[1]
    return fractional_selection(levels, np.ones(len(values), dtype=int), capacity)


def _source_cell(pair, h, ids, count, cis, expr, folds, probabilities, reasons, fold_audit):
    n = len(ids)
    a, b = [s for s in range(3) if s != h]
    budget = (n + 9) // 10
    ca, cb = count[:, a].astype(int), count[:, b].astype(int)
    zeros = (ca == 0).astype(int) + (cb == 0)
    raw_scores = np.empty(0)
    raw_weights = np.zeros(n, dtype=int)
    zero_weights = np.zeros(n)
    direct_weights = np.full(n, np.nan)
    zero_cut = raw_cut = np.nan
    zero_ties = raw_ties = 0
    if n:
        units = np.ones(n, dtype=int)
        rank_sum = doubled_midranks(ca, units) + doubled_midranks(cb, units)
        raw_scores = rank_sum / (4 * n)
        order = np.argsort(rank_sum, kind="stable")
        raw_weights[order[:budget]] = 1
        raw_cut = raw_scores[order[budget - 1]]
        raw_ties = int((raw_scores == raw_cut).sum())
        zero_weights = _allocate_descending(zeros, budget)
        zero_cut = int(zeros[zero_weights > 0].min())
        zero_ties = int((zeros == zero_cut).sum())
        if not reasons:
            for fold in np.unique(folds):
                subset = folds == fold
                capacity = budget * int(subset.sum()) / n
                direct_weights[subset] = _allocate_descending(probabilities[subset], capacity)

    result = pd.DataFrame({
        "source_pair": pair, "held_state": STATES[h], "target": ids, "source_state_1": STATES[a],
        "source_state_2": STATES[b], "count_1": ca, "count_2": cb,
        "cis_1": cis[:, a], "cis_2": cis[:, b], "expr_1": expr[:, a], "expr_2": expr[:, b],
        "prior_zeros": zeros, "raw_midpercentile": raw_scores, "direct_probability": probabilities,
        "fold": folds, "budget": budget, "weight_zero_history": zero_weights, "weight_raw": raw_weights,
        "weight_uniform": budget / n if n else np.nan, "weight_direct": direct_weights,
    }, columns=SOURCE_COLUMNS)
    for field in ("weight_zero_history", "weight_raw", "weight_uniform", "weight_direct"):
        if field == "weight_direct" and reasons:
            continue
        allocation = result[field].to_numpy(dtype=float)
        if not (np.isfinite(allocation).all() and ((allocation >= 0) & (allocation <= 1)).all()
                and np.isclose(allocation.sum(), budget, atol=1e-9, rtol=0.)):
            raise ValueError(f"Invalid {field} allocation in {pair} {STATES[h]}")
    digest = source_list_digest(result, pair, STATES[h])
    audit = {
        "source_pair": pair, "held_state": STATES[h], "candidates": n, "budget": budget,
        "zero_history_cutoff": zero_cut, "zero_history_ties": zero_ties, "raw_cutoff": raw_cut,
        "raw_ties": raw_ties, "direct_status": "unavailable" if reasons else "available",
        "direct_reason": "|".join(sorted(reasons)), "direct_folds": json.dumps(fold_audit, sort_keys=True),
        "list_sha256": digest,
    }
    return result, audit


def build_lists(rows):
    """Accept pair-specific, canonical source rows; unverified cis or expression must be absent."""
    required = {"pair", "target", "state", "count"}
    if missing := required.difference(rows.columns):
        raise ValueError(f"Missing source columns: {sorted(missing)}")
    frame = rows[["pair", "target", "state"]].copy()
    if not frame.pair.isin(PAIRS).all() or not frame.state.isin(STATES).all():
        raise ValueError("Unknown source pair or state")
    if not all(isinstance(v, str) and v.strip() == v and len(v) for v in frame.target):
        raise ValueError("Target identifiers must be canonical nonempty strings")
    if frame.duplicated().any():
        raise ValueError("Input contains duplicate pair, target and state rows")
    for field in ("count", "cis", "expr"):
        frame[field] = _numeric(rows, field)
    cells, audits = [], []
    for pair in PAIRS:
        subset = frame.loc[frame.pair.eq(pair)]
        ids = np.asarray(sorted(subset.target.unique()), dtype=str)
        folds = np.asarray([target_fold(target) for target in ids], dtype=int)
        count, cis, expr = [_source_array(subset, field, ids) for field in ("count", "cis", "expr")]
        candidates = np.column_stack([
            np.isfinite(count[:, [i for i in range(3) if i != h]]).all(axis=1) for h in range(3)
        ])
        probabilities, reasons, fold_audit = _decisions(count, cis, expr, folds, candidates)
        for h in range(3):
            valid = candidates[:, h]
            cell, audit = _source_cell(pair, h, ids[valid], count[valid], cis[valid], expr[valid], folds[valid],
                                       probabilities[valid, h], reasons[h], fold_audit[h])
            cells.append(cell)
            audits.append(audit)
    populated = [cell for cell in cells if len(cell)]
    lists = pd.concat(populated, ignore_index=True) if populated else cells[0]
    return lists, pd.DataFrame(audits)


def write_locked_lists(rows, directory):
    """Write both source files atomically in a new directory before destination evaluation."""
    directory = Path(directory)
    if directory.exists():
        raise FileExistsError(f"Source lock already exists: {directory}")
    lists, audit = build_lists(rows)
    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory.parent) as temp:
        staged = Path(temp) / "source_lock"
        staged.mkdir()
        lists.to_parquet(staged / "lists.parquet", index=False)
        audit.to_csv(staged / "source_list_audit.csv", index=False, lineterminator="\n")
        staged.rename(directory)
    return lists, audit


if __name__ == "__main__":
    import argparse

    results = Path(__file__).parent / "results"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=Path, default=results / "donor_rows.parquet")
    parser.add_argument("--output", type=Path, default=results / "source_lock")
    args = parser.parse_args()
    inputs = pd.read_parquet(args.rows, columns=["pair", "target", "state", "count", "cis", "expr"])
    write_locked_lists(inputs, args.output)
