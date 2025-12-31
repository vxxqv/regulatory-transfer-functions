"""Compare fixed target shortlists against three burden references and observed low-burden yield."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PROTOCOL = json.loads((HERE / "protocol.json").read_text())
METHODS = PROTOCOL["methods"]
ENDPOINTS = ["raw_log_burden", "ridge_adjusted_sd", "stratified_burden_sd", "bottom_decile_hit_fraction"]
RIDGE = METHODS.index("ridge")
BOOST = METHODS.index("calibrated_hgb")
SIGN = np.array([-1, -1, -1, 1])


def digest(path):
    data = path.read_bytes()
    if path.suffix == ".csv":
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def tertiles(values):
    finite = values[np.isfinite(values)]
    if not len(finite):
        return np.array([])
    return np.unique(np.quantile(finite, [1 / 3, 2 / 3], method="linear"))


def bin_ids(values, boundaries):
    return np.where(np.isfinite(values), np.searchsorted(boundaries, values, side="right"), -1)


def stratified_reference(raw, cis, expr, folds, minimum=10):
    """Predict the held-fold state mean using only targets in other folds."""
    n = len(raw)
    reference = np.full(n, np.nan)
    reference_n = np.zeros(n, dtype=int)
    reference_level = np.full(n, "", dtype=object)
    cell_cis = np.full(n, -1, dtype=int)
    cell_expr = np.full(n, -1, dtype=int)
    cuts = []
    for fold in np.unique(folds):
        train = folds != fold
        test = ~train
        if train.sum() < minimum:
            raise ValueError("Too few targets in training state reference")
        cc, ce = tertiles(cis[train]), tertiles(expr[train])
        cb, eb = bin_ids(cis, cc), bin_ids(expr, ce)
        cell_cis[test], cell_expr[test] = cb[test], eb[test]
        cuts.append({"fold": int(fold), "training_targets": int(train.sum()),
                     "test_targets": int(test.sum()), "cis_cutpoints": ";".join(map(str, cc)),
                     "expression_cutpoints": ";".join(map(str, ce))})
        for c, e in np.unique(np.column_stack([cb[test], eb[test]]), axis=0):
            held = test & (cb == c) & (eb == e)
            candidates = [
                ("joint", train & (cb == c) & (eb == e) & (c >= 0) & (e >= 0)),
                ("cis", train & (cb == c) & (c >= 0)),
                ("expression", train & (eb == e) & (e >= 0)),
                ("state", train),
            ]
            for level, eligible in candidates:
                size = int(eligible.sum())
                if size >= minimum:
                    reference[held] = raw[eligible].mean()
                    reference_n[held] = size
                    reference_level[held] = level
                    break
    unscaled = raw - reference
    sd = np.std(unscaled, ddof=1)
    if not np.isfinite(sd) or sd <= 0:
        raise ValueError("Undefined stratified endpoint scale")
    return pd.DataFrame({"reference_mean": reference, "reference_targets": reference_n,
                         "reference_level": reference_level, "cis_bin": cell_cis,
                         "expression_bin": cell_expr, "stratified_burden_sd": unscaled / sd,
                         "stratified_scale": sd}), cuts


def low_membership(inverse, weights, budget):
    """Equal credit for targets tied at the observed held-condition boundary."""
    mass = np.bincount(inverse, weights=weights, minlength=int(inverse.max()) + 1).astype(int)
    cumulative = np.cumsum(mass)
    boundary = int(np.searchsorted(cumulative, budget))
    below = int(cumulative[boundary] - mass[boundary])
    tied = int(mass[boundary])
    fraction = (budget - below) / tied
    credit = np.where(inverse < boundary, 1., np.where(inverse == boundary, fraction, 0.))
    return credit, boundary, below, tied, fraction


def integer_selection(score_groups, weights, budget):
    """Apply the archived two-state rank rule to a target-cluster resample."""
    n = len(weights)
    midranks = np.empty((n, 3), dtype=np.int64)
    selected = np.zeros((n, 3), dtype=np.int64)
    for j, inv in enumerate(score_groups):
        mass = np.bincount(inv, weights=weights, minlength=int(inv.max()) + 1).astype(np.int64)
        midranks[:, j] = (2 * np.cumsum(mass) - mass)[inv]
    total_ranks = midranks.sum(axis=1)
    for j in range(3):
        order = np.argsort(total_ranks - midranks[:, j], kind="stable")
        ordered = weights[order]
        cumulative = np.cumsum(ordered)
        stop = int(np.searchsorted(cumulative, budget))
        selected[order[:stop], j] = ordered[:stop]
        selected[order[stop], j] = budget - (int(cumulative[stop - 1]) if stop else 0)
    return selected


def require_unique(frame, col, keys):
    if frame.duplicated(keys).any():
        raise ValueError(f"Duplicate key in {col}: {keys}")


def load_inputs(cohort):
    spec = PROTOCOL["cohorts"][cohort]
    if cohort == "CD4":
        base = ROOT / "analyses/response_calibration/results"
        scores = pd.read_parquet(base / "all_method_scores.parquet")
        folds = pd.read_parquet(base / "fold_manifest.parquet")
        archive_dir = ROOT / "analyses/score_benchmark/results"
        selection = pd.read_parquet(archive_dir / "all_target_selections.parquet").rename(columns={"held_state": "state"})
        columns = {"target_contrast": "target", "culture_condition": "state",
                   "ontarget_effect_size": "cis_effect", "target_baseMean": "expression",
                   "n_downstream": "distal_count"}
        cov = pd.read_parquet(ROOT / "analyses/primary/results/transfer_phenotypes.parquet",
                              columns=list(columns)).rename(columns=columns)
    else:
        archive_dir = ROOT / "analyses/independent_prioritisation/results"
        panel = spec["panel"]
        scores = pd.read_parquet(archive_dir / "all_scores.parquet", filters=[("panel", "=", panel)])
        selection = pd.read_parquet(archive_dir / "all_selections.parquet",
                                    filters=[("panel", "=", panel)]).rename(columns={"condition": "state"})
        folds = pd.read_csv(archive_dir / "folds.csv").query("panel == @panel")
        cov = pd.read_csv(archive_dir / "target_condition_response.csv")
    states = spec["states"]
    complete = scores.loc[scores.method.eq("raw")].groupby("target").state.nunique()
    targets = np.array(sorted(complete.index[complete.eq(len(states))]))
    if len(targets) != spec["targets"] or set(targets) != set(selection.target):
        raise ValueError(f"Different complete target population in {cohort}")
    scores = scores.loc[scores.target.isin(targets)]
    cov = cov.loc[cov.target.isin(targets)]
    if set(scores.method) != set(METHODS) or set(scores.state) != set(states):
        raise ValueError("Score inventory changed")
    if len(scores) != len(targets) * len(states) * len(METHODS) or len(selection) != len(scores):
        raise ValueError("Incomplete method-state table")
    require_unique(scores, "scores", ["method", "target", "state"])
    require_unique(cov, "source covariates", ["target", "state"])
    require_unique(selection, "selection", ["method", "target", "state"])
    def rect(frame, col):
        return frame.pivot(index="target", columns="state", values=col).loc[targets, states].to_numpy()
    tracker = scores[["target", "fold"]].drop_duplicates()
    require_unique(tracker, "cohort folds", ["target"])
    fids = tracker.set_index("target").loc[targets, "fold"].to_numpy(dtype=int)
    for f in folds.itertuples():
        test_ids, train_ids = set(f.test_target_ids.split(";")), set(f.training_target_ids.split(";"))
        if test_ids.intersection(train_ids) or test_ids.intersection(targets) != set(targets[fids == f.fold]):
            raise ValueError("Target-fold leakage or fold identity mismatch")
    if set(folds.fold) != set(fids):
        raise ValueError("Unexpected outer folds")
    cube = np.stack([rect(scores.loc[scores.method.eq(m)], "score") for m in METHODS])
    observed_lists = np.stack([rect(selection.loc[selection.method.eq(m)], "selected") for m in METHODS])
    raw = rect(scores.loc[scores.method.eq("raw")], "observed_log_burden")
    np.testing.assert_allclose(raw, np.log1p(rect(cov, "distal_count")), rtol=0, atol=1e-13)
    residual = rect(scores.loc[scores.method.eq("ridge")], "residual")
    ridge = residual / residual.std(axis=0, ddof=1)
    if not all(np.isfinite(a).all() for a in [cube, raw, ridge]):
        raise ValueError("Nonfinite scores or primary outcomes")
    if cohort == "CD4":
        original = selection.loc[selection.method.eq("ridge")]
        np.testing.assert_allclose(raw, rect(original, "held_log_burden"), rtol=0, atol=1e-13)
        np.testing.assert_allclose(ridge, rect(original, "held_adjusted_burden"), rtol=0, atol=1e-13)
    return (targets, fids, cube, observed_lists, raw, ridge, np.abs(rect(cov, "cis_effect")),
            rect(cov, "expression"), archive_dir)


def analyse(cohort):
    targets, folds, cube, archived_lists, raw, ridge, cis, expr, archive = load_inputs(cohort)
    states = PROTOCOL["cohorts"][cohort]["states"]
    n = len(targets)
    k = (n + 9) // 10
    b = PROTOCOL["bootstrap"]["replicates"]
    score_groups = [[np.unique(scores[:, h], return_inverse=True)[1] for h in range(3)] for scores in cube]
    counts = np.ones(n, dtype=int)
    raw_groups = [np.unique(raw[:, h], return_inverse=True) for h in range(3)]
    endpoints = np.empty((n, 3, 4))
    endpoints[:, :, 0] = raw
    endpoints[:, :, 1] = ridge
    rows, cuts, yield_rows, contrasts = [], [], [], []
    summaries = []
    for h, state in enumerate(states):
        reference, boundaries = stratified_reference(raw[:, h], cis[:, h], expr[:, h], folds)
        endpoints[:, h, 2] = reference.stratified_burden_sd
        cut_values, group = raw_groups[h]
        membership, boundary, below, tied, fraction = low_membership(group, counts, k)
        np.testing.assert_allclose(membership.sum(), k, rtol=0, atol=1e-10)
        endpoints[:, h, 3] = membership
        threshold = int(round(np.expm1(cut_values[boundary])))
        summaries.append({"boundary_distal_count": threshold, "below_boundary": below,
                          "tied_at_boundary": tied, "boundary_fraction": fraction})
        cuts.extend({"cohort": cohort, "held_state": state, **x} for x in boundaries)
        rows.append(reference.assign(cohort=cohort, held_state=state, target=targets, fold=folds,
                    abs_cis=cis[:, h], expression=expr[:, h], raw_log_burden=raw[:, h],
                    ridge_adjusted_sd=ridge[:, h], bottom_decile_membership=membership))
    def means(selection):
        return np.einsum("mth,the->mhe", selection, endpoints, optimize=False) / k
    initial = np.stack([integer_selection(group, counts, k) for group in score_groups])
    np.testing.assert_array_equal(initial, archived_lists)
    observed = means(initial)
    for mi, method in enumerate(METHODS):
        for h, state in enumerate(states):
            shared = int((initial[RIDGE, :, h] & initial[mi, :, h]).sum())
            yield_rows.append({"cohort": cohort, "held_state": state, "method": method, "targets": n,
                "selected": k, "shared_with_ridge": shared, "replaced": k - shared,
                "credited_hits": observed[mi, h, 3] * k, "hit_fraction": observed[mi, h, 3],
                "random_hit_fraction": k / n, "random_credited_hits": k * k / n, **summaries[h]})
    rng = np.random.default_rng(PROTOCOL["bootstrap"]["seed"])
    draws = np.empty((b, len(METHODS), 3, len(ENDPOINTS)))
    for j in range(b):
        weights = np.bincount(rng.integers(n, size=n), minlength=n)
        for h, (_, group) in enumerate(raw_groups):
            endpoints[:, h, 3] = low_membership(group, weights, k)[0]
        chosen = np.stack([integer_selection(gr, weights, k) for gr in score_groups])
        draws[j] = means(chosen)
    if not np.isfinite(draws).all():
        raise ValueError("Undefined bootstrap draws")
    max_diff = archive_check(cohort, archive, draws)
    def add(label, method, level, bs, ref, ref_bs):
        benefits = (level - ref) * SIGN
        differences = (bs - ref_bs) * SIGN
        bounds = np.quantile(differences, [.025, .975], axis=0)
        level_bounds = np.quantile(bs, [.025, .975], axis=0)
        for e, name in enumerate(ENDPOINTS):
            contrasts.append({"cohort": cohort, "held_state": label, "method": method,
                "comparator": "ridge", "endpoint": name, "benefit": benefits[e], "ci_low": bounds[0, e],
                "ci_high": bounds[1, e], "targets": n, "selected_per_state": k,
                "mean_selected": level[e], "mean_ci_low": level_bounds[0, e],
                "mean_ci_high": level_bounds[1, e], "bootstrap_n": b})
    for m, method in enumerate(METHODS):
        for h, state in enumerate(states):
            add(state, method, observed[m, h], draws[:, m, h], observed[RIDGE, h], draws[:, RIDGE, h])
        add("All", method, observed[m].mean(0), draws[:, m].mean(1),
            observed[RIDGE].mean(0), draws[:, RIDGE].mean(1))
    contrast_table = pd.DataFrame(contrasts)
    point_diff = archived_points(cohort, archive, contrast_table)
    receipt = {"targets": n, "target_state_rows": n * 3, "states": 3, "methods": len(METHODS),
               "selected_per_state": k, "archived_selection_flags_checked": int(initial.size),
               "outer_folds": int(np.unique(folds).size), "missing_cis": int((~np.isfinite(cis)).sum()),
               "missing_expression": int((~np.isfinite(expr)).sum()), "missing_outcome": 0,
               "archived_bootstrap_max_abs_error": max_diff, "archived_summary_max_abs_error": point_diff}
    return ({"target_endpoints.parquet": pd.concat(rows, ignore_index=True),
             "fold_cutpoints.csv": pd.DataFrame(cuts), "decision_yields.csv": pd.DataFrame(yield_rows),
             "contrasts.csv": contrast_table}, receipt)


def archive_check(cohort, archive, draws):
    if cohort == "CD4":
        with np.load(archive / "paired_bootstrap.npz") as arr:
            deviations = [np.max(np.abs(draws[:, :, :, :2] - arr["estimates"]))]
    else:
        with np.load(archive / "paired_draws.npz") as arr:
            deviations = [np.max(np.abs(draws[:, RIDGE, :, e] - draws[:, BOOST, :, e] - arr[key]))
                          for e, key in enumerate(["native_raw_selection_gain", "native_adjusted_selection_gain"])]
    maximum = float(max(deviations))
    if maximum > 1e-11:
        raise ValueError(f"Bootstrap draws differ from {cohort} archive by {maximum}")
    return maximum


def archived_points(cohort, archive, result):
    take = result.loc[
        result.held_state.eq("All") & result.endpoint.isin(ENDPOINTS[:2])]
    if cohort == "CD4":
        old = pd.read_csv(archive / "paired_method_differences.csv").rename(columns={"improvement": "benefit"})
        old["endpoint"] = old.metric.map({"log_burden": ENDPOINTS[0], "ridge_adjusted_burden": ENDPOINTS[1]})
    else:
        old = pd.read_csv(archive / "paired_contrasts.csv")
        old = old.loc[old.condition.eq("All") & old.comparison.isin(["raw_selection_gain", "adjusted_selection_gain"])].copy()
        old["method"] = "calibrated_hgb"
        old["endpoint"] = old.comparison.map({"raw_selection_gain": ENDPOINTS[0], "adjusted_selection_gain": ENDPOINTS[1]})
        old = old.rename(columns={"estimate": "benefit"})
    joined = old.merge(take, on=["method", "endpoint"], suffixes=("_old", "_new"), validate="one_to_one")
    if len(joined) != len(old):
        raise ValueError("Missing archived contrast")
    difference = max(float(np.max(np.abs(joined[f"{c}_old"] - joined[f"{c}_new"]))) for c in ["benefit", "ci_low", "ci_high"])
    if difference > 1e-11:
        raise ValueError(f"Published contrast not reproduced: {cohort}")
    return difference


def reference_coverage(targets):
    rows = []
    for (cohort, state), state_targets in targets.groupby(["cohort", "held_state"], sort=False):
        levels = state_targets.reference_level.value_counts()
        rows.append({"cohort": cohort, "held_state": state, "targets": len(state_targets),
                     "joint": int(levels.get("joint", 0)), "cis_fallback": int(levels.get("cis", 0)),
                     "expression_fallback": int(levels.get("expression", 0)),
                     "state_fallback": int(levels.get("state", 0)), "joint_fraction": levels.get("joint", 0) / len(state_targets),
                     "smallest_reference_n": int(state_targets.reference_targets.min()),
                     "largest_reference_n": int(state_targets.reference_targets.max()),
                     "missing_cis": int((~np.isfinite(state_targets.abs_cis)).sum()),
                     "missing_expression": int((~np.isfinite(state_targets.expression)).sum())})
    return pd.DataFrame(rows)


def main(output):
    for path, expected in PROTOCOL["source_sha256"].items():
        if digest(ROOT / path) != expected:
            raise ValueError(f"Frozen source changed: {path}")
    receipt = output / "verification.json"
    if receipt.exists():
        previous = json.loads(receipt.read_text())
        if previous["protocol_sha256"] != digest(HERE / "protocol.json"):
            raise ValueError("Protocol differs from the completed analysis")
        for path, expected in previous["output_sha256"].items():
            if digest(output / path) != expected:
                raise ValueError(f"Result differs: {path}")
        print("Verified existing endpoint results.")
        return
    results, checks = {}, {}
    for cohort in PROTOCOL["cohorts"]:
        tables, checks[cohort] = analyse(cohort)
        for name, table in tables.items():
            results.setdefault(name, []).append(table)
    results["reference_coverage.csv"] = [reference_coverage(pd.concat(results["target_endpoints.parquet"]))]
    output.mkdir(parents=True, exist_ok=True)
    for name, parts in results.items():
        table = pd.concat(parts, ignore_index=True)
        if name.endswith(".parquet"):
            table.to_parquet(output / name, index=False)
        else:
            table.to_csv(output / name, index=False, lineterminator="\n")
    receipt.write_text(json.dumps({"cohorts": checks, "protocol_sha256": digest(HERE / "protocol.json"),
        "bootstrap_n": PROTOCOL["bootstrap"]["replicates"], "model_refits": 0,
        "output_sha256": {name: digest(output / name) for name in results}}, indent=2) + "\n",
        encoding="utf8", newline="\n")
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "results")
    main(parser.parse_args().output)
