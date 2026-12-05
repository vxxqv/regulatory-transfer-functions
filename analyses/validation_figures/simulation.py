"""Compare recovery of low-response targets across fixed simulation scenarios."""

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
import yaml

from analyses.validation_figures.style import (
    FAINT, GREY, INK, METHODS, NAVY, ROOT, RUST, SHORT, TEAL, marker, save_figure, settings, title,
)

FAMILIES = {
    "null_observability": "Constant response",
    "latent_response": "Latent response",
    "signal_confounding": "Confounded signal",
    "nonlinear_nuisance": "Nonlinear nuisance",
    "sparse_heteroscedastic": "Sparse response",
    "state_change": "State change",
    "composition_change": "Composition change",
    "guide_error": "Guide error",
    "missing_universe": "Incomplete coverage",
    "covariate_shift": "Covariate shift",
    "influential_targets": "Influential targets",
    "adverse_detection": "Adverse detection",
}
STYLES = (("baseline", NAVY, "o", -.17), ("stress", RUST, "D", .17))


def main():
    settings()
    folder = ROOT / "analyses/response_simulation/results"
    perf = pd.read_csv(folder / "scenario_performance.csv")
    contrasts = pd.read_csv(folder / "scenario_contrasts.csv")
    cfg = yaml.safe_load((ROOT / "config/response_scoring.yaml").read_text())
    scenarios = cfg["simulation"]["families"]
    assert set(scenarios) == set(FAMILIES)
    levels = {family: i for i, family in enumerate(scenarios)}
    sims = json.loads((ROOT / "analyses/response_simulation/production_extension.json").read_text())
    a = contrasts.loc[contrasts.method.eq("calibrated_hgb") & contrasts.metric.eq("selection_error")].copy()
    b = perf.loc[perf.metric.eq("selection_error")].copy()
    c = perf.loc[perf.family.eq("null_observability") & perf.metric.eq("confounder_rho")].copy()
    subset = perf.loc[perf.method.eq("calibrated_hgb") & perf.metric.isin(["coverage", "interval_width"])]
    d = subset.pivot(index=["family", "severity"], columns="metric", values=["estimate", "ci_low", "ci_high", "n"])
    d.columns = [f"{metric}_{stat}" for stat, metric in d]
    d = d.reset_index()
    fig = plt.figure(figsize=(11.4, 9.6))
    ax = fig.add_axes([.205, .539, .303, .394])
    heat = fig.add_axes([.566, .539, .40, .394])
    null = fig.add_axes([.165, .155, .248, .248])
    coverage = fig.add_axes([.630, .142, .148, .260])
    width = fig.add_axes([.831, .142, .142, .260])
    title(fig, ax, "a", "Selection gain over ridge")
    title(fig, heat, "b", "Error by method")
    title(fig, null, "c", "Cell count under the null")
    title(fig, coverage, "d", "Interval calibration")

    for panel in (ax, heat):
        panel.set_ylim(len(scenarios)-.5, -.5)
    for yi in range(0, len(scenarios), 2):
        ax.axhspan(yi-.5, yi+.5, color="#F2F5F6", lw=0, zorder=0)
    margin = 100*cfg["simulation"]["practical_margin"]
    ax.axvline(0, color=GREY, lw=.85, zorder=1)
    ax.axvline(margin, color=TEAL, lw=1.25, ls=(0, (2, 2)), zorder=1)
    low = min(0., (100*a.ci_low).min())
    high = max(margin, (100*a.ci_high).max())
    pad = max(.8, (high-low)*.10)
    ax.set_xlim(low-pad, high+pad)
    for severity, colour, symbol, offset in STYLES:
        group = a.loc[a.severity.eq(severity)].dropna(subset=["improvement", "ci_low", "ci_high"])
        y = group.family.map(levels).to_numpy() + offset
        ax.hlines(y, 100*group.ci_low, 100*group.ci_high, color=colour, lw=1.4, zorder=3)
        ax.scatter(100*group.improvement, y, c=colour, marker=symbol, s=31,
                   edgecolors="white", linewidths=.5, zorder=4)
    ax.text(.022, levels["null_observability"], "No rank truth", ha="left", va="center",
            transform=ax.get_yaxis_transform(), color=GREY, fontsize=11.5,
            bbox={"facecolor": "#F2F5F6", "edgecolor": "none", "pad": .8})
    ax.set_yticks(list(levels.values()), [FAMILIES[f] for f in scenarios])
    ax.tick_params(axis="y", length=0, pad=7)
    ax.spines["left"].set_visible(False)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.set_xlabel("Reduction in selection error (pp)", labelpad=6)

    cols = pd.MultiIndex.from_product([METHODS, [s[0] for s in STYLES]], names=["method", "severity"])
    values = b.pivot(index="family", columns=["method", "severity"], values="estimate").reindex(index=scenarios, columns=cols)
    cmap = LinearSegmentedColormap.from_list("selection_error", ["#F4F6F4", "#C2DCDC", "#64A3A1", "#285D70", "#162C42"])
    cmap.set_bad("#F6F6F5")
    norm = Normalize(0, 1)
    heat.pcolormesh(np.arange(len(cols)+1)-.5, np.arange(len(scenarios)+1)-.5,
                    np.ma.masked_invalid(values.to_numpy()), cmap=cmap, norm=norm,
                    edgecolors="white", linewidth=.5)
    for y, x in np.argwhere(values.isna().to_numpy()):
        heat.add_patch(Rectangle((x-.5, y-.5), 1, 1, facecolor="none", edgecolor="#B9C0C3",
                                 linewidth=.35, hatch="//"))
    for divider in np.arange(1.5, len(cols)-1, 2):
        heat.axvline(divider, color="white", lw=2)
    heat.set_xlim(-.5, len(cols)-.5)
    heat.set_xticks(np.arange(len(METHODS))*2+.5, SHORT)
    heat.tick_params(axis="x", length=0, pad=5)
    heat.set_yticks([])
    for spine in heat.spines.values(): spine.set_visible(False)
    handle = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    cbax = fig.add_axes([.619, .484, .292, .012])
    scale = fig.colorbar(handle, cax=cbax, orientation="horizontal", ticks=[0, .5, 1])
    scale.solids.set_rasterized(False)
    scale.solids.set_edgecolor("face")
    scale.outline.set_visible(False)
    scale.ax.set_xticklabels(["0% error", "50%", "100%"])
    scale.ax.tick_params(length=2.5, pad=3, labelsize=11.5)

    null.axvline(0, color=GREY, lw=.85)
    for severity, colour, symbol, offset in STYLES:
        group = c.loc[c.severity.eq(severity)].set_index("method").reindex(METHODS)
        y = np.arange(len(METHODS)) + offset
        null.hlines(y, group.ci_low, group.ci_high, lw=1.6, color=colour)
        null.scatter(group.estimate, y, c=colour, marker=symbol, s=32, zorder=3,
                     edgecolors="white", linewidths=.45)
    null.set_yticks(range(len(METHODS)), ["Raw", "State", "Efficacy", "Ridge", "Boosted", "Calibrated"])
    null.set_ylim(len(METHODS)-.45, -.55)
    null.tick_params(axis="y", length=0, pad=7)
    null.spines["left"].set_visible(False)
    null.xaxis.set_major_locator(MaxNLocator(nbins=5))
    null.set_xlabel("Score vs cell count (Spearman ρ)", labelpad=6)

    for panel, metric, factor, xlabel in [(coverage,"coverage",100,"Coverage (%)"),
                                          (width,"interval_width",1,"Width (log burden)")]:
        panel.set_ylim(len(scenarios)-.5,-.5)
        for yi in range(0,len(scenarios),2):
            panel.axhspan(yi-.5,yi+.5,color="#F2F5F6",lw=0,zorder=0)
        for severity, colour, symbol, offset in STYLES:
            group=d.loc[d.severity.eq(severity)]
            y=group.family.map(levels).to_numpy()+offset
            panel.hlines(y,factor*group[metric+"_ci_low"],factor*group[metric+"_ci_high"],
                         color=colour,lw=.9)
            panel.scatter(factor*group[metric+"_estimate"],y,s=15,marker=symbol,
                          edgecolors="white",linewidths=.45,c=colour,zorder=3)
        panel.set_xlabel(xlabel,labelpad=5,fontsize=12.2)
        panel.spines["left"].set_visible(False)
        panel.xaxis.set_major_locator(MaxNLocator(nbins=3))
        panel.tick_params(length=2,labelsize=11.5)
    coverage.set_yticks(list(levels.values()),[FAMILIES[f] for f in scenarios],fontsize=11)
    coverage.tick_params(axis="y",length=0,pad=4)
    coverage.axvline(95,color=GREY,lw=.9,ls=(0,(5,3)),zorder=1)
    width.set_yticks([])
    width.set_xlim(left=0)
    handles = [marker("Baseline", NAVY, "o"), marker("Stress", RUST, "D"),
               Line2D([], [], color=TEAL, lw=1.4, ls=(0, (2, 2)), label="5 pp selection margin"),
               Line2D([], [], color=GREY, lw=1, ls=(0, (5, 3)), label="95% target coverage")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.525, .014), ncol=4,
               handletextpad=.4, columnspacing=1.4)
    n = sims["replicates"]
    caption = (
        f"Recovery of low-response targets across 24 known-truth scenarios. Each scenario has {n} independently "
        "generated datasets. All six scores used the same targets, genes, seeds and held-target folds within a dataset. "
        "(a) Ridge selection error minus calibrated boosting error, in percentage points (pp). Positive values favour "
        "boosting. The dotted line marks one additional correct target per twenty selected. Bars give paired "
        "dataset-bootstrap 95% intervals. (b) The fraction of selected targets outside the true state-specific "
        "bottom decile, with baseline on the left and stress on the right of each method. Boost and Cal. indicate "
        "historical and calibrated boosting. Hatching marks undefined rankings under constant truth. "
        "(c) Dependence of each score on cell count in that constant-response setting. "
        "(d) Simultaneous coverage across the measured states of each target and mean interval width, "
        "one estimate per scenario for calibrated boosting. Bars give marginal dataset-bootstrap 95% "
        "intervals. Prediction intervals concern observed log burden. The state-specific rankings in a "
        "and b are evaluated against generated truth. Supplementary tables give all estimates and Monte Carlo errors."
    )
    save_figure(fig, 6, {"A": a, "B": b, "C": c, "D": d}, caption)


if __name__ == "__main__":
    main()
