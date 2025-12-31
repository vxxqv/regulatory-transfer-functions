"""Sharp identification bounds and sampling uncertainty for the frozen shortlists."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

from .common import (DARK_RUST, GRID, INK, LABEL, METHODS, MUTED, NAVY, PALE, ROOT, SOURCE, TEAL,
                     forest, glyph, heading, interval, save, set_style)

DISPLAY = ["CD4 zero / cutoff", "Melanoma cutoff", "Melanoma zero"]
CAPTION = (
    "Ties change the interpretation of lowest-decile shortlist recovery. "
    "(a,b) The ends of each bar give the smallest and largest paired change in the proportion of slots recovering "
    "low-count targets, relative to ridge, over admissible allocations of ties at the observed decile cutoff. "
    "The same allocation is used for both methods. Diamonds show the expected change under uniform allocation. "
    "Each condition contributes equally. CD4 shortlists selected 440 of 4,399 targets per condition and the melanoma "
    "shortlists selected 21 of 201. (c,d) Points are the same uniform-allocation estimates. Thin whiskers are 95% "
    "target-bootstrap intervals after reselecting the shortlists with fitted scores fixed. Horizontal axis limits "
    "differ between panels so the narrower sampling intervals remain legible. (e) Counts for two fully observable "
    "endpoints, any zero distal calls and an inclusive count at or below the condition's decile cutoff. Qualifying "
    "gives the number meeting the endpoint among all measured target-condition pairs. Calibrated and ridge give "
    "qualifying selections among all selected slots. CD4 cutoffs were zero in all three conditions, so the endpoints "
    "coincide. Melanoma cutoffs were 5 in control, 4 with IFNγ and 2 in co-culture. (f) Paired change in observed "
    "yield for calibrated boosting relative to ridge, with 95% target-bootstrap intervals. Only four melanoma "
    "target-condition pairs had zero calls. A zero records the source assay's detection outcome."
)


def panel_sources(root):
    base = Path(root) / "analyses/shortlist_identification/results"
    paired = pd.read_csv(base / "paired_bounds.csv")
    observed = pd.read_csv(base / "threshold_recovery.csv")
    frames = {}
    shared = ["cohort", "held_state", "method", "comparator", "targets", "selected_per_state",
              "target_state_slots", "selected_slots"]
    for i, cohort in enumerate(["CD4", "melanoma"]):
        rows = paired.loc[paired.cohort.eq(cohort) & paired.held_state.eq("All") & paired.method.isin(METHODS)]
        rows = rows.set_index("method", verify_integrity=True).loc[METHODS].reset_index()
        frames["AB"[i]] = rows[shared + ["lower_pp", "uniform_pp", "upper_pp", "direction"]]
        frames["CD"[i]] = rows[shared + ["target_ci_low_pp", "uniform_pp", "target_ci_high_pp"]]
    available = observed[observed.held_state.eq("All") & observed.method.eq("calibrated_hgb")]
    available = available.set_index(["cohort", "endpoint"], verify_integrity=True)
    values = ["target_state_slots", "positive_slots", "selected_slots", "selected_positive_slots",
              "ridge_selected_positive_slots", "gain_pp", "target_ci_low_pp", "target_ci_high_pp"]
    pd.testing.assert_series_equal(available.loc[("CD4", "inclusive_cutoff"), values],
                                   available.loc[("CD4", "zero_count"), values], check_names=False)
    rows = available.loc[[("CD4", "zero_count"), ("melanoma", "inclusive_cutoff"),
                          ("melanoma", "zero_count")]].reset_index()
    rows["display"] = DISPLAY
    rows["equivalent_endpoint"] = ["inclusive_cutoff", "", ""]
    frames["E"] = rows[shared + ["display", "endpoint", "equivalent_endpoint"] + values[1:2] + values[3:5]]
    frames["F"] = rows[shared + ["display", "endpoint", "equivalent_endpoint", "positive_slots"] + values[5:]]
    return frames


def observed_table(ax, rows):
    ax.set_axis_off()
    ax.set_xlim(0., 1.)
    ax.set_ylim(0., 1.)
    col = [.002, .588, .814, .997]
    for x, label, align in zip(col, ["Endpoint", "Qualifying", "Calibrated", "Ridge"],
                                ["left", "right", "right", "right"]):
        ax.text(x, .86, label, ha=align, va="center", color=MUTED, fontsize=11.9, fontweight="bold")
    ax.plot([0, 1], [.755, .755], color=MUTED, lw=.8)
    for i, row in enumerate(rows.itertuples()):
        y = .609 - .213 * i
        labels = [row.display, f"{row.positive_slots:,}/{row.target_state_slots:,}",
                  f"{row.selected_positive_slots:,}/{row.selected_slots:,}",
                  f"{row.ridge_selected_positive_slots:,}/{row.selected_slots:,}"]
        for j, (x, text) in enumerate(zip(col, labels)):
            ax.text(x, y, text, ha="left" if j == 0 else "right", va="center",
                    fontsize=11.8, color=INK)
        if i < 2:
            ax.plot([0, 1], [y - .105, y - .105], color=GRID, lw=.65)


def draw(root=ROOT, artwork=None, sources=SOURCE):
    set_style()
    frames = panel_sources(root)
    fig = plt.figure(figsize=(12.0, 10.0))
    gs = fig.add_gridspec(3, 2, left=.135, right=.974, top=.932, bottom=.128,
                          wspace=.64, hspace=.89, height_ratios=[1., 1., .88])
    axes = [fig.add_subplot(gs[i, j]) for i in range(3) for j in range(2)]
    titles = ["CD4 identification bounds", "Melanoma identification bounds", "CD4 sampling intervals",
              "Melanoma sampling intervals", "Observed endpoint counts", "Observed yield difference"]
    limits = [(-33, 35), (-1.2, 16.2), (-2.8, 3.2), (-4.5, 22)]
    ticks = [[-30, -15, 0, 15, 30], [0, 4, 8, 12, 16], [-2, -1, 0, 1, 2, 3], [0, 5, 10, 15, 20]]
    for j, letter in enumerate("ABCD"):
        ax = axes[j]
        forest(ax, [LABEL[m] for m in METHODS], limits[j], ticks[j], "Yield difference (percentage points)")
        for y, row in enumerate(frames[letter].itertuples()):
            if j < 2:
                ax.hlines(y, row.lower_pp, row.upper_pp, color=PALE, lw=7., zorder=2)
                ax.plot([row.lower_pp, row.upper_pp], [y, y], "|", ms=10, mew=1.2, color=TEAL, zorder=3)
                ax.plot(row.uniform_pp, y, "D", color=TEAL, mec="white", mew=.8, ms=6.5, zorder=4)
            else:
                interval(ax, y, row.uniform_pp, row.target_ci_low_pp, row.target_ci_high_pp)
        heading(fig, ax, letter, titles[j])
    ax = axes[4]
    bbox = ax.get_position()
    ax.set_position([.030, bbox.y0, .455, bbox.height])
    observed_table(ax, frames["E"])
    heading(fig, ax, "E", titles[4])
    ax = axes[5]
    forest(ax, DISPLAY, (-7.9, 24.4), [-5, 0, 5, 10, 15, 20], "Yield difference (percentage points)")
    for y, row in enumerate(frames["F"].itertuples()):
        interval(ax, y, row.gain_pp, row.target_ci_low_pp, row.target_ci_high_pp, DARK_RUST)
    heading(fig, ax, "F", titles[5])
    handles = [Line2D([], [], color=PALE, lw=6., marker="D", ms=5.7, mfc=TEAL, mec="white",
                      label="Attainable range and uniform estimate (a,b)"),
               glyph("o", NAVY, "Uniform estimate and 95% sampling interval (c,d)", line=True),
               glyph("o", DARK_RUST, "Observed yield and 95% sampling interval (f)", line=True)]
    fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(.5, .012),
               handlelength=1.8, columnspacing=1.6, labelspacing=.45, fontsize=10.7)
    save(fig, 4, frames, CAPTION, artwork or ROOT / "figures/methodology_validation", sources)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-root", type=Path, default=ROOT)
    p.add_argument("--output-root", type=Path, default=ROOT / "figures/methodology_validation")
    p.add_argument("--source-table-dir", type=Path, default=SOURCE)
    args = p.parse_args()
    draw(args.source_root, args.output_root, args.source_table_dir)
