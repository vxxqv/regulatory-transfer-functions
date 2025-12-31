"""Plot the frozen shortlist comparisons and scenario-weight sensitivity."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

from analyses.validation_figures.style import (
    FAINT, GREY, INK, NAVY, ROOT, RUST, TEAL, marker, save_figure, settings, title,
)

LABELS = {
    "raw": "Raw count", "state": "State only", "efficacy": "Efficacy",
    "historical_hgb": "Boosting", "calibrated_hgb": "Calibrated boosting",
}
ENDPOINTS = ["ridge_adjusted_sd", "stratified_burden_sd"]


def contrast_rows(contrasts, cohort, endpoints, methods):
    take = (
        contrasts.cohort.eq(cohort) & contrasts.held_state.eq("All")
        & contrasts.endpoint.isin(endpoints) & contrasts.method.isin(methods)
    )
    rows = contrasts.loc[take].copy()
    if len(rows) != len(endpoints) * len(methods) or rows.duplicated(["method", "endpoint"]).any():
        raise ValueError(f"Incomplete figure source for {cohort}")
    return rows


def interval(ax, row, y, colour, shape, scale=1):
    ax.hlines(y, row.ci_low * scale, row.ci_high * scale, color=colour, lw=1.6)
    ax.plot(row.benefit * scale, y, marker=shape, ms=6.1, linestyle="none",
            color=colour, markerfacecolor="white" if shape == "s" else colour,
            markeredgewidth=1.4, zorder=3)


def forest_axes(ax, names, xlabel):
    ax.axvline(0, color=GREY, lw=.9, zorder=0)
    for y in np.arange(.5, len(names)-.6):
        ax.axhline(y, color=FAINT, lw=.55, zorder=0)
    ax.set_ylim(len(names)-.45, -.55)
    ax.set_yticks(range(len(names)), names)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=7)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3))
    ax.margins(x=.085)
    ax.set_xlabel(xlabel, labelpad=6)


def main():
    settings()
    contrasts = pd.read_csv(ROOT / "analyses/endpoint_sensitivity/results/contrasts.csv")
    curve = pd.read_csv(ROOT / "analyses/regime_sensitivity/results/weight_curve.csv")
    fig = plt.figure(figsize=(13.0, 9.0))
    gs = fig.add_gridspec(2, 2, left=.157, right=.973, bottom=.162, top=.916,
                          wspace=.60, hspace=.75)
    axes = [fig.add_subplot(gs[i, j]) for i in range(2) for j in range(2)]
    source = {}
    for i, cohort in enumerate(["CD4", "melanoma"]):
        rows = contrast_rows(contrasts, cohort, ENDPOINTS, LABELS)
        for row in rows.itertuples():
            second = row.endpoint == ENDPOINTS[1]
            y = list(LABELS).index(row.method) + (.14 if second else -.14)
            interval(axes[i], row, y, TEAL if second else NAVY, "o" if second else "s")
        forest_axes(axes[i], list(LABELS.values()), "Reduction in adjusted burden (SD)")
        title(fig, axes[i], "AB"[i], ["CD4 shortlist", "Melanoma shortlist"][i])
        source["AB"[i]] = rows

    methods = ["efficacy", "calibrated_hgb"]
    hit_rows = []
    for j, cohort in enumerate(["CD4", "melanoma"]):
        rows = contrast_rows(contrasts, cohort, ["bottom_decile_hit_fraction"], methods)
        for row in rows.itertuples():
            y = methods.index(row.method) + (.13 if j else -.13)
            interval(axes[2], row, y, RUST if j else INK, "^" if j else "o", scale=100)
        hit_rows.append(rows)
    forest_axes(axes[2], [LABELS[m] for m in methods], "Gain in low-count yield (percentage points)")
    title(fig, axes[2], "C", "Yield at a fixed budget")
    source["C"] = pd.concat(hit_rows, ignore_index=True)

    ax = axes[3]
    x = curve.detection_weight.to_numpy() * 100
    ax.fill_between(x, curve.simultaneous_low_pp, curve.simultaneous_high_pp,
                    color=TEAL, alpha=.18, linewidth=0)
    ax.plot(x, curve.estimate_pp, color=TEAL, lw=2.1)
    ax.axhline(0, color=GREY, lw=.9)
    ax.axhline(5, color=GREY, lw=.9, ls="--")
    original = curve.loc[curve.original_mix.eq(True)]
    if len(original) != 1:
        raise ValueError("Expected one original generator mixture")
    ax.plot(100*original.detection_weight, original.estimate_pp, marker="D", color=INK, ms=6)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Weight on gene-detection scenarios (%)", labelpad=6)
    ax.set_ylabel("Selection gain\n(percentage points)")
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    title(fig, ax, "D", "Simulation mixture")
    source["D"] = curve

    fig.legend(handles=[
        marker("Ridge reference", NAVY, "s", filled=False),
        marker("Stratified reference", TEAL, "o"),
        marker("CD4", INK, "o"), marker("Melanoma", RUST, "^"),
    ], loc="lower center", bbox_to_anchor=(.53, .057), ncol=4, columnspacing=1.7)
    fig.legend(handles=[
        Patch(facecolor=TEAL, alpha=.20, edgecolor="none", label="95% simultaneous band"),
        marker("Original mixture", INK, "D"),
        Line2D([], [], color=GREY, ls="--", label="Five-point margin"),
    ], loc="lower center", bbox_to_anchor=(.53, .012), ncol=3, columnspacing=1.7)
    caption = (
        "Endpoint choice and recovery of low-response targets. (a, b) Each score selected 440 of "
        "4,399 complete CD4 targets or 21 of 201 melanoma targets per held condition. Differences "
        "are relative to the ridge shortlist. Positive values indicate lower held-condition burden. "
        "The two outcomes use the held-target ridge residual or the departure from a training-only "
        "mean for targets of comparable cis strength and expression. Horizontal scales differ "
        "between panels. (c) Low-count yield for the simple efficacy adjustment and the designated "
        "boosting candidate, relative to ridge. Yield is the percentage of selected targets in the "
        "lowest observed decile, with fractional credit for ties. Table S38 includes all six scores. "
        "Panels a to c show equally weighted condition averages and paired 95% target-bootstrap "
        "intervals conditional on the fitted scores. (d) Ridge minus boosting selection error "
        "among the 880 simulations with defined truth. The horizontal axis varies the relative "
        "weight of gene-detection scenarios. The diamond marks the original family weighting. "
        "The band covers the full weight curve simultaneously under simulation resampling."
    )
    save_figure(fig, 8, source, caption)


if __name__ == "__main__":
    main()
