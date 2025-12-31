"""Donor holdout figure from the locked shortlist evaluation tables."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import colors, rcParams
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parents[2]
STATES = ("Rest", "Stim8hr", "Stim48hr")
PAIRS = ("AB", "CD", "AC", "BD", "AD", "BC")
DEST = dict(zip(PAIRS, ("CD", "AB", "BD", "AC", "BC", "AD")))
TEAL, BLUE, GOLD, INK = "#006962", "#254B66", "#C07A20", "#232E34"


def domain(frame):
    vals = frame[["difference_pp", "ci_low_pp", "ci_high_pp", "full_low_pp", "full_high_pp"]].to_numpy(float)
    finite = vals[np.isfinite(vals)]
    low, high = min(0, finite.min(initial=0)), max(0, finite.max(initial=0))
    pad = max(1, (high - low) * .075)
    return low - pad, high + pad


def points(ax, rows):
    for y, (_, row) in enumerate(rows.iterrows()):
        ax.plot([row.full_low_pp, row.full_high_pp], [y+.11]*2, lw=2, color=GOLD, solid_capstyle="butt")
        ax.plot([row.ci_low_pp, row.ci_high_pp], [y-.05]*2, lw=1.45, color=BLUE)
        ax.plot(row.difference_pp, y-.05, "o", ms=3.6, mec="white", mew=.35, color=BLUE)
    ax.axvline(0, ls=(0,(2,2.5)), color="#777F80", lw=.65, zorder=0)
    ax.set_ylim(len(rows)-.45, -.5)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=4)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4))


def title(ax, letter, name):
    ax.set_title(f"{letter}   {name}", loc="left", pad=9, fontsize=9.3, fontweight="bold", color=INK)


def draw(data_dir, output):
    r = pd.read_csv(data_dir / "donor_contrasts.csv")
    c = r[(r.scope == "cell") & (r.contrast == "zero_history_minus_uniform")]
    y = pd.read_csv(data_dir / "donor_yields.csv")
    coverage = y[(y.scope == "cell") & (y.rule == "zero_history")]
    assert len(c) == len(coverage) == 18
    for table in (c, coverage):
        assert not table.duplicated(["source_pair", "held_state"]).any()
        assert (table.source_pair.map(DEST) == table.destination_pair).all()
    rcParams.update({"font.family":"sans-serif", "font.sans-serif":["Arial","Liberation Sans","DejaVu Sans"], "font.size":8, "axes.labelcolor":INK,
                     "xtick.color":INK, "ytick.color":INK, "axes.linewidth":.65, "svg.fonttype":"none",
                     "pdf.fonttype":42, "svg.hashsalt":"donor-holdout-S40"})
    fig = plt.figure(figsize=(8.1, 5.85), facecolor="white")
    directions = [a + " \u2192 " + DEST[a] for a in PAIRS]
    for i, (state, label) in enumerate(zip(STATES, ["Rest", "8 hours", "48 hours"])):
        ax = fig.add_axes((.131 + i*.295, .589, .249, .295))
        frame = c[c.held_state == state].set_index("source_pair").loc[list(PAIRS)]
        points(ax, frame)
        ax.set_xlim(*domain(c))
        ax.set_yticks(range(6), directions if i==0 else [])
        if i == 0:
            ax.set_ylabel("Source \u2192 test pair")
        title(ax, "abc"[i], label)
        for pos in [1.5,3.5]:
            ax.axhline(pos, lw=.5, color="#DDE2E2", zorder=0)
    fig.text(.528,.517,"Difference in zero-call yield (percentage points)",ha="center",fontsize=8)
    ax = fig.add_axes((.131,.138,.283,.277))
    coverage = coverage.pivot(index="source_pair",columns="held_state",values="coverage_pct").loc[list(PAIRS),list(STATES)]
    ramp = colors.LinearSegmentedColormap.from_list("coverage", ["#F5F6F3","#B9D9D3","#539A95","#075D5C"])
    ax.set(xlim=(-.5, 2.5), ylim=(5.5, -.5))
    for j in range(6):
        for i in range(3):
            val = coverage.iloc[j,i]
            shade = ramp(val / 100) if np.isfinite(val) else "#E8E8E8"
            ax.add_patch(Rectangle((i-.5,j-.5),1,1,facecolor=shade,edgecolor="white",lw=.8))
            ax.text(i,j,format(val,".1f") if np.isfinite(val) else "NA",ha="center",va="center",
                    color="white" if val>68 else INK, fontsize=7.7)
    ax.set_xticks(range(3), ["Rest","8 h","48 h"])
    ax.set_yticks(range(6),directions)
    ax.set_xticks(np.arange(-.5,3,1),minor=True)
    ax.set_yticks(np.arange(-.5,6,1),minor=True)
    ax.grid(which="minor",color="white",lw=1.1)
    ax.tick_params(axis="both",which="both",length=0)
    ax.spines[:].set_visible(False)
    title(ax,"d","Tested shortlist mass (%)")
    ax = fig.add_axes((.645,.161,.325,.254))
    names = ["zero_history_minus_uniform","raw_minus_uniform","zero_history_minus_raw"]
    summary = r[(r.scope=="all") & r.contrast.isin(names)].set_index("contrast").loc[names]
    points(ax, summary)
    ax.set_xlim(*domain(summary))
    ax.set_yticks(range(3), ["History vs random","Count vs random","History vs count"])
    ax.set_xlabel("Difference (percentage points)")
    title(ax,"e","Across all 18 comparisons")
    handles = [Line2D([0],[0], color=BLUE, marker="o", markersize=4, lw=1.5),
               Line2D([0],[0], color=GOLD, lw=2.2)]
    fig.legend(handles,["Measured yield difference and 95% target interval","Full-budget bounds from missing outcomes"],
               loc="lower center", bbox_to_anchor=(.51,.012), ncol=2, frameon=False,
               handlelength=2.0, columnspacing=2, fontsize=7.6)
    output.mkdir(parents=True,exist_ok=True)
    for ext in ("png","pdf","svg"):
        metadata = {"png": {"Author": "Vivaan Patni"}, "pdf": {"Author": "Vivaan Patni", "CreationDate": None},
                    "svg": {"Creator": "Vivaan Patni", "Date": None}}
        fig.savefig(output / ("s40."+ext), dpi=600, facecolor="white", metadata=metadata[ext])
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path(__file__).parent / "results")
    parser.add_argument("--output", type=Path, default=ROOT / "figures/methodology_validation/s40")
    args = parser.parse_args()
    draw(args.results, args.output)
