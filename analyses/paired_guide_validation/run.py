"""Validate persistence across both guide identity and measured condition."""
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "results"
STATES = ["Rest", "Stim8hr", "Stim48hr"]
SOURCES = {
    "analyses/guide_concordance/results/all_target_states.parquet":
        "62c841eedcf58fd3c0924081458ff74ccc6cf3558573524cf7e2e98d348fb6e9",
    "analyses/endpoint_sensitivity/results/target_endpoints.parquet":
        "53b91cfc79661fa54cde79f588944e506f98f11e4795700b636e69864110e9f7",
    "analyses/primary/results/transfer_phenotypes.parquet":
        "4327ea47df56278e92a60c8e4a26c41f5ff2d8f4e4786108e23e8998d0f97b3f",
}


def assemble(pairs, targets):
    wanted = pd.Index(sorted(targets), name="target")
    keys = ["target", "culture_condition"]
    panel = pairs.loc[pairs.target.isin(wanted) & pairs.culture_condition.isin(STATES)].copy()
    if panel.duplicated(keys).any() or wanted.has_duplicates:
        raise ValueError("Target or target-state keys are duplicated")
    panel = panel.set_index(keys).reindex(pd.MultiIndex.from_product([wanted, STATES], names=keys))
    labels = panel[["guide_id_1", "guide_id_2"]]
    valid = labels.notna().all(axis=1) & labels.guide_id_1.ne(labels.guide_id_2)
    flip = labels.guide_id_1.fillna("").gt(labels.guide_id_2.fillna(""))
    ids = np.where(flip, labels.guide_id_2, labels.guide_id_1)
    partner = np.where(flip, labels.guide_id_1, labels.guide_id_2)
    stable = pd.DataFrame({"A": ids, "B": partner}, index=panel.index).groupby(level=0).nunique().eq(1).all(axis=1)
    aligned = {}
    for stem in ["n_signif", "guide_n", "ntc_mean_expr"]:
        a, b = (panel[f"{stem}_{k}"].to_numpy(dtype=float) for k in [1, 2])
        aligned[stem] = np.stack([np.where(flip, b, a), np.where(flip, a, b)], axis=1).reshape(-1, 3, 2)
    counts, cells, control = aligned.values()
    present = panel.eligible_pair.eq(True).to_numpy().reshape(-1, 3).sum(axis=1)
    valid_counts = (np.isfinite(counts) & (counts >= 0) & (counts == np.floor(counts))).all(axis=(1, 2))
    valid_quality = (np.isfinite(cells) & (cells > 0) & np.isfinite(control) & (control >= 0)).all(axis=(1, 2))
    why = np.select([present != 3, ~valid.to_numpy().reshape(-1, 3).all(axis=1) | ~stable.to_numpy(),
                     ~valid_counts, ~valid_quality],
                    ["incomplete eligible pair", "guide identities differ", "invalid count", "missing assay quality"],
                    default="included")
    inventory = pd.DataFrame({"target": wanted, "eligible_states": present, "status": why})
    keep = why == "included"
    quality = pd.DataFrame({"target": wanted[keep], "median_guide_cells": np.median(cells[keep].reshape(keep.sum(), 6), axis=1),
                            "median_control_expression": np.median(control[keep].mean(axis=2), axis=1)})
    for src, label in [("median_guide_cells", "cell_tertile"), ("median_control_expression", "expression_tertile")]:
        cut = np.quantile(quality[src], [1/3, 2/3]) if keep.any() else []
        quality[label] = np.searchsorted(cut, quality[src], side="left") + 1
    quality["stratum"] = 10 * quality.cell_tertile + quality.expression_tertile
    return inventory, quality, counts[keep].astype(int)


def observations(counts):
    # Columns alternate A to B and B to A for each held condition.
    zero = counts == 0
    history = (zero.sum(axis=1, keepdims=True) - zero).reshape(len(zero), 6)
    return history, zero[:, :, ::-1].reshape(len(zero), 6), zero.reshape(len(zero), 6)


def compare(exposure, outcome, weights=None):
    lo, hi = exposure == 0, exposure == 2
    if weights is None:
        weights = np.ones((len(exposure), 1))
    return ((hi * outcome * weights).sum(axis=0) / (hi * weights).sum(axis=0)
            - (lo * outcome * weights).sum(axis=0) / (lo * weights).sum(axis=0))


def analyse(counts, quality, n_boot=2000, n_perm=1999):
    exposure, partner, same = observations(counts)
    gate = []
    groups = []
    for j in range(6):
        state, src = STATES[j//2], "AB"[j % 2]
        n = len(counts)
        low, high = (int((exposure[:, j] == v).sum()) for v in (0, 2))
        events = int(partner[:, j].sum())
        gate.append([state, src, n, low, high, events, n-events, min(low, high, events, n-events) >= 20 and n >= 100])
        for name, outcome in [("partner guide", partner), ("same guide", same)]:
            for k in range(3):
                take = exposure[:, j] == k
                denom = int(take.sum())
                hits = int(outcome[take, j].sum())
                groups.append([state, src, name, k, denom, hits, 100*hits/denom if denom else np.nan])
    gates = pd.DataFrame(gate, columns=["held_state","source_guide","targets","zero_history_0","zero_history_2",
                                         "held_zero","held_nonzero","eligible"])
    rates = pd.DataFrame(groups, columns=["held_state","source_guide","challenge","zero_history","targets","held_zero","rate_pc"])
    fields = ["comparison", "held_state", "source_guide", "difference_pp", "ci_low_pp", "ci_high_pp"]
    null_fields = ["draw", "difference_pp"]
    if not gates.eligible.all():
        return gates, rates, pd.DataFrame(columns=fields), pd.DataFrame(columns=null_fields), pd.DataFrame()
    cross, ref = compare(exposure, partner), compare(exposure, same)
    boot = np.empty((n_boot, 2, 6))
    rng = np.random.default_rng(931204)
    for i in range(n_boot):
        w = np.bincount(rng.integers(len(counts), size=len(counts)), minlength=len(counts))[:, None]
        boot[i] = compare(exposure, partner, w), compare(exposure, same, w)
    results = []
    for name, point, draws in [("partner guide", cross, boot[:, 0]), ("same guide", ref, boot[:, 1]),
                                ("partner minus same", cross-ref, boot[:, 0]-boot[:, 1])]:
        for j in range(7):
            vals = draws[:, j] if j < 6 else draws.mean(axis=1)
            lower, upper = 100*np.quantile(vals, [.025,.975])
            results.append([name, STATES[j//2] if j < 6 else "All", "AB"[j%2] if j < 6 else "Both",
                            100*(point[j] if j < 6 else point.mean()), lower, upper])
    rng = np.random.default_rng(931203)
    strata = list(quality.groupby("stratum", sort=True).indices.values())
    null_values = np.empty(n_perm)
    for i in range(n_perm):
        perm = np.arange(len(counts))
        for block in strata:
            perm[block] = rng.permutation(block)
        null_values[i] = 100 * compare(exposure, partner[perm]).mean()
    obs, mean = 100*cross.mean(), null_values.mean()
    p = (1 + (np.abs(null_values-mean) >= abs(obs-mean)).sum())/(1+n_perm)
    lo, hi = np.quantile(null_values, [.025,.975])
    challenge = pd.DataFrame([dict(targets=len(counts), draws=n_perm, observed_pp=obs, matched_mean_pp=mean,
                                   null_low_pp=lo, null_high_pp=hi, two_sided_p=p)])
    return gates, rates, pd.DataFrame(results, columns=fields), pd.DataFrame(
        {"draw":np.arange(1,n_perm+1), "difference_pp":null_values}), challenge


def main():
    paths = [ROOT / f for f in SOURCES]
    if any(sha256(p.read_bytes()).hexdigest() != h for p, h in zip(paths, SOURCES.values())):
        raise ValueError("Frozen input digest mismatch")
    cols = ["target","culture_condition","eligible_pair"] + [
        f"{v}_{g}" for v in ["guide_id", "n_signif", "guide_n", "ntc_mean_expr"] for g in (1, 2)]
    pairs = pd.read_parquet(paths[0], columns=cols)
    cohort = pd.read_parquet(paths[1], columns=["cohort","target"])
    alias = pd.read_parquet(paths[2], columns=["target_contrast", "target_contrast_gene_name"]).dropna().drop_duplicates()
    alias = alias.loc[~alias.target_contrast.duplicated(False) & ~alias.target_contrast_gene_name.duplicated(False)]
    pairs = pairs.merge(alias, left_on="target", right_on="target_contrast_gene_name", validate="many_to_one")
    pairs["target"] = pairs.target_contrast
    inv, quality, counts = assemble(pairs, cohort.loc[cohort.cohort.eq("CD4"),"target"].unique())
    inv.loc[~inv.target.isin(alias.target_contrast), "status"] = "no unique source identifier"
    gates, rates, comparison, draws, check = analyse(counts, quality)
    OUT.mkdir(exist_ok=True)
    inv.to_csv(OUT/"inventory.csv", index=False)
    raw = quality.copy()
    for s, state in enumerate(STATES):
        for g in range(2):
            raw[f"{state}_{'AB'[g]}"] = counts[:,s,g]
    raw.to_parquet(OUT/"guide_counts.parquet", index=False)
    for frame, name in [(gates,"eligibility"),(rates,"rates"),(comparison,"contrasts"),(draws,"matched_null"),
                        (check,"matched_test")]:
        frame.to_csv(OUT/f"{name}.csv", index=False)
    print(inv.status.value_counts().to_string(), check.to_string(index=False), sep="\n")


if __name__ == "__main__":
    main()
