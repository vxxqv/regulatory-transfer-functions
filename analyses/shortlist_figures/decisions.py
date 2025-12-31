"""Predictive accuracy, decision yield and event support from frozen zero-call predictions."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter

from .common import (DARK_RUST, GREY, GRID, INK, LABEL, MUTED, NAVY, ROOT, SOURCE, STATES, STATE_LABEL,
                     TEAL, forest, glyph, heading, interval, save, set_style)

POLICIES = ["direct_logistic", "zero_history", "prevalence", "raw", "state", "efficacy", "ridge",
            "historical_hgb", "calibrated_hgb"]
CAPTION = (
    "Predicting zero observed distal calls from two other measured conditions. (a) Reduction in Brier loss for "
    "direct logistic prediction relative to a state-specific baseline conditional on zero history. Zero history "
    "counts the two source conditions with no observed distal calls. Each binary outcome was evaluated in one of ten "
    "target-held-out folds. Positive values indicate smaller loss. The all-state estimate gives the three CD4 "
    "conditions equal weight. (b) Proportion of selected CD4 target-condition slots with zero observed distal calls, "
    "for all nine decision policies. Each list receives 440 slots per condition among 4,399 eligible targets. All-state "
    "summaries use 1,320 selected slots and 13,197 measured pairs. The dashed reference is the random expectation of "
    "29.00%. New probabilities are ranked within held-out folds, with proportional quotas and fractional credit for "
    "ties. The six original lists retain their published selection rule. (c) Direct logistic minus zero-history yield "
    "under the primary fold-balanced rule and the prespecified global ranking of cross-fitted probabilities. "
    "Differences are in percentage points. Whiskers in (a to c) show 95% paired target-bootstrap intervals for "
    "contrasts or target-bootstrap intervals for individual policies. Each draw retains all three conditions and "
    "reselects each shortlist with fits held fixed. (d) Cross-fitted logistic calibration slopes. The reference "
    "slope is 1. These are point estimates. (e) Observed zero-call events among 201 targets per melanoma condition. "
    "Each condition required at least 20 events and 20 nonevents before inferential evaluation. The frozen model "
    "was fit within each cohort. The sparse melanoma results remain descriptive."
)


def panel_sources(root):
    base = Path(root) / "analyses/direct_decision/results"
    perf = pd.read_csv(base / "performance.csv")
    pairs = pd.read_csv(base / "contrasts.csv")
    relative = pairs.loc[pairs.cohort.eq("CD4") & pairs.method.eq("direct_logistic") &
                         pairs.comparator.eq("zero_history")].set_index(["metric", "held_state"], verify_integrity=True)
    levels = perf.set_index(["cohort", "method", "held_state"], verify_integrity=True)
    keys = ["cohort", "held_state", "targets", "target_state_rows", "zero_count", "nonzero_count",
            "budget_per_state", "eligible", "method"]
    effect = keys + ["comparator", "metric", "benefit", "ci_low", "ci_high"]
    frames = {}
    frames["A"] = relative.loc[[("brier_gain", s) for s in STATES]].reset_index()[effect]
    frames["B"] = levels.loc[[("CD4", m, "All") for m in POLICIES]].reset_index()[
        keys + ["random_yield", "yield_fraction", "yield_ci_low", "yield_ci_high"]]
    frames["C"] = relative.loc[[(m, s) for m in ["yield_gain", "global_yield_gain"]
                                for s in STATES]].reset_index()[effect]
    for key in ["B", "C"]:
        fields = ["random_yield", "yield_fraction", "yield_ci_low", "yield_ci_high"] if key == "B" else [
            "benefit", "ci_low", "ci_high"]
        frames[key] = frames[key].copy()
        for col in fields:
            frames[key][f"{col}_percent" if key == "B" else f"{col}_pp"] = frames[key][col] * 100.
    frames["D"] = levels.loc[[("CD4", m, s) for m in ["direct_logistic", "zero_history"] for s in STATES]
                              ].reset_index()[keys + ["mean_prediction", "calibration_slope", "calibration_intercept",
                                                      "calibration_offset_intercept", "calibration_status"]]
    frames["E"] = levels.loc[[("melanoma", "direct_logistic", s) for s in ["Control", "IFNg", "Co-culture"]]
                              ].reset_index()[keys]
    frames["E"]["minimum_event_targets"] = 20
    frames["E"]["minimum_nonevent_targets"] = 20
    return frames


def draw(root=ROOT, artwork=None, sources=SOURCE):
    set_style()
    frames = panel_sources(root)
    fig = plt.figure(figsize=(12., 10.55))
    gs = fig.add_gridspec(3, 2, left=.126, right=.972, top=.933, bottom=.126, wspace=.67, hspace=.88)
    a = fig.add_subplot(gs[0, 0])
    b = fig.add_subplot(gs[:2, 1])
    c, d, e = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[2, 0]), fig.add_subplot(gs[2, 1])
    forest(a, STATE_LABEL, (-.0005, .0092), [0., .003, .006, .009], "Reduction in Brier loss")
    a.xaxis.set_major_formatter(FormatStrFormatter("%.3f"))
    for i, row in enumerate(frames["A"].itertuples()):
        interval(a, i, row.benefit, row.ci_low, row.ci_high, marker="D" if i == 3 else "o")
    heading(fig, a, "A", "CD4 probability accuracy")
    rows = frames["B"]
    random = rows.random_yield_percent.iloc[0]
    forest(b, [LABEL[m] for m in POLICIES], (24., 70.), [25, 35, 45, 55, 65], "Selected slots with zero calls (%)",
           reference=None)
    b.axvline(random, color=GREY, ls=(0, (4, 3)), lw=1.1, zorder=1)
    b.axhline(2.55, color=GRID, lw=.9, zorder=1)
    for i, row in enumerate(rows.itertuples()):
        colour = [NAVY, TEAL, MUTED][i] if i < 3 else MUTED
        interval(b, i, row.yield_fraction_percent, row.yield_ci_low_percent, row.yield_ci_high_percent,
                 colour, marker="s" if row.method == "zero_history" else "o",
                 open_marker=row.method == "zero_history" or i > 2, size=6.4)
    heading(fig, b, "B", "CD4 shortlist yield")
    forest(c, STATE_LABEL, (-4.9, 7.8), [-4, -2, 0, 2, 4, 6], "Yield gain (percentage points)")
    for row in frames["C"].itertuples():
        global_ = row.metric == "global_yield_gain"
        y = STATES.index(row.held_state) + (.13 if global_ else -.13)
        interval(c, y, row.benefit_pp, row.ci_low_pp, row.ci_high_pp, DARK_RUST if global_ else NAVY,
                 marker="D" if global_ else "o", open_marker=global_, size=5.6)
    heading(fig, c, "C", "Effect of ranking across folds")
    rows = frames["D"]
    min_slope = min(.90, float(rows.calibration_slope.min()))
    max_slope = max(1.1, float(rows.calibration_slope.max()))
    low = np.floor((min_slope - .015) * 20) / 20
    high = np.ceil((max_slope + .015) * 20) / 20
    ticks = np.arange(np.ceil(low * 10) / 10, high + .001, .10)
    forest(d, STATE_LABEL, (low, high), ticks, "Calibration slope", reference=1.)
    for i, state in enumerate(STATES):
        pair = rows.loc[rows.held_state.eq(state)].set_index("method")
        d.plot([pair.loc["direct_logistic", "calibration_slope"], pair.loc["zero_history", "calibration_slope"]],
               [i - .13, i + .13], color="#AEB9BD", linewidth=1)
        for method, marker, colour in [("zero_history", "s", TEAL), ("direct_logistic", "o", NAVY)]:
            est = pair.loc[method, "calibration_slope"]
            # A slight vertical offset separates nearly coincident estimates in the pooled row.
            y = i + (.13 if method == "zero_history" else -.13)
            d.plot(est, y, marker=marker, ls="", ms=6., mfc="white" if method == "zero_history" else colour,
                   mec=colour, mew=1.45, zorder=4)
    d.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    heading(fig, d, "D", "CD4 calibration")
    events = frames["E"]
    gate = int(events.minimum_event_targets.iloc[0])
    forest(e, ["Control", "IFNγ", "Co-culture"], (-1.5, 23.5), [0, 5, 10, 15, 20],
           "Zero-call targets among 201", reference=None)
    e.axvline(gate, color=DARK_RUST, ls=(0, (4, 3)), lw=1.25, zorder=2)
    for i, row in enumerate(events.itertuples()):
        e.hlines(i, 0, row.zero_count, color=TEAL, linewidth=2, zorder=2)
        e.plot(row.zero_count, i, "o", ms=6.2, mfc=TEAL, mec=TEAL, zorder=3)
        e.annotate(f"{row.zero_count}", (row.zero_count, i), xytext=(8, 0), textcoords="offset points",
                   va="center", ha="left", fontsize=11.9, color=INK)
    heading(fig, e, "E", "Melanoma event counts")
    handles = [glyph("o", NAVY, "Fold-balanced (c) / direct logistic (d)"),
               glyph("D", DARK_RUST, "Global ranking (c)", outline=True),
               glyph("s", TEAL, "Zero history (d)", outline=True),
               Line2D([], [], color=DARK_RUST, lw=1.2, ls=(0, (4,3)), label="Minimum event count (e)")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .012), ncol=2,
               handlelength=1.65, columnspacing=2.1, labelspacing=.45, fontsize=11.0)
    save(fig, 5, frames, CAPTION, artwork or ROOT / "figures/methodology_validation", sources)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-root", type=Path, default=ROOT)
    p.add_argument("--output-root", type=Path, default=ROOT / "figures/methodology_validation")
    p.add_argument("--source-table-dir", type=Path, default=SOURCE)
    args = p.parse_args()
    draw(args.source_root, args.output_root, args.source_table_dir)
