"""Plot the paired decisions in the independent screen from stored results."""

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from analyses.validation_figures.style import (
    FAINT, GREY, INK, METHODS, NAVY, ROOT, RUST, TEAL, marker, save_figure, settings, title,
)

NAMES = {"Control": "Control", "IFNg": "IFNγ", "Co-culture": "Co-culture",
         "All": "All three", "CD4": "CD4 source"}
CONDITIONS = list(NAMES)
COLOURS = [(TEAL, "o"), (RUST, "D")]


def reference(metric):
    if metric == "delta_r2":
        pred = pd.read_csv(ROOT / "analyses/response_calibration/results/prediction_metrics.csv").set_index("method")
        return dict(estimate=pred.loc["calibrated_hgb", "r2"] - pred.loc["ridge", "r2"],
                    ci_low=np.nan, ci_high=np.nan, targets=int(pred.loc["ridge", "targets"]),
                    selected_per_condition=np.nan)
    delta = pd.read_csv(ROOT / "analyses/score_benchmark/results/paired_method_differences.csv")
    name = "ridge_adjusted_burden" if metric == "adjusted_selection_gain" else "log_burden"
    row = delta.loc[delta.method.eq("calibrated_hgb") & delta.metric.eq(name)].squeeze()
    return dict(estimate=row.improvement, ci_low=row.ci_low, ci_high=row.ci_high, targets=4399,
                selected_per_condition=440)


def forest(ax, source, name, panels, xlab, margin=None):
    data = source.loc[source.comparison.eq(name)].copy()
    ref = {"panel": "cd4", "condition": "CD4", "comparison": name, **reference(name)}
    data = pd.concat([data, pd.DataFrame([ref])], ignore_index=True)
    ax.axvline(0, color=GREY, lw=.9)
    if margin is not None:
        ax.axvline(margin, color=TEAL, lw=1.1, ls=(0, (2, 2)))
    xpos = np.r_[data.estimate.to_numpy(), data.ci_low.to_numpy(), data.ci_high.to_numpy(), 0,
                 [] if margin is None else [margin]]
    lo, hi = np.nanmin(xpos), np.nanmax(xpos)
    pad = max(.004, (hi-lo)*.075)
    ax.set_xlim(lo-pad, hi+pad)
    ax.axhspan(2.56, 3.5, color="#F0F4F5", lw=0, zorder=0)
    ax.axhline(3.56, lw=.8, color=FAINT)
    for i, panel in enumerate(panels + ["cd4"]):
        colour, shape = (INK, "s") if panel == "cd4" else COLOURS[i]
        offset = (i-.5)*.29 if len(panels) == 2 and panel != "cd4" else 0.
        rows = data.loc[data.panel.eq(panel)]
        y = rows.condition.map({v:i for i,v in enumerate(CONDITIONS)}).to_numpy() + offset
        valid = rows.ci_low.notna() & rows.ci_high.notna()
        ax.hlines(y[valid], rows.loc[valid,"ci_low"], rows.loc[valid,"ci_high"], color=colour, lw=1.6)
        for has_interval in [False, True]:
            take = valid.eq(has_interval)
            ax.scatter(rows.loc[take,"estimate"], y[take], marker=shape, s=48,
                       facecolor=colour if has_interval and panel != "cd4" else "white",
                       edgecolor=colour, linewidth=1.2, zorder=4)
    ax.set_ylim(4.50, -.53)
    ax.set_yticks(range(5), [NAMES[c] for c in CONDITIONS])
    ax.tick_params(axis="y", length=0, pad=7)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel(xlab, labelpad=7)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    return data


def main():
    settings()
    base = ROOT / "analyses/independent_prioritisation/results"
    perf = pd.read_csv(base / "method_performance.csv")
    delta = pd.read_csv(base / "paired_contrasts.csv")
    meta = json.loads((base / "metadata_lock.json").read_text())
    by_condition = perf.loc[perf.condition.ne("All")].pivot(index=["panel","condition"],
                                                            columns="method",values="r2")
    sub_r2 = (by_condition.calibrated_hgb - by_condition.ridge).rename("estimate").reset_index()
    sizes = perf.loc[perf.method.eq("ridge") & perf.condition.ne("All"), ["panel","condition","targets","selected"]]
    sub_r2 = sub_r2.merge(sizes, on=["panel","condition"], validate="one_to_one").rename(
        columns={"selected":"selected_per_condition"}).assign(comparison="delta_r2", ci_low=np.nan, ci_high=np.nan)
    delta = pd.concat([delta, sub_r2], ignore_index=True)
    a = perf.loc[perf.condition.eq("All")].copy()
    panels = sorted(a.panel.unique(), key=lambda x: ("native" in x.lower() or "all" in x.lower(), x))
    if not 1 <= len(panels) <= 2:
        raise ValueError("The independent figure requires an evaluated panel.")
    fig = plt.figure(figsize=(11.4, 8.9))
    ax = fig.add_axes([.178, .600, .292, .294])
    pred = fig.add_axes([.657, .600, .307, .294])
    adj = fig.add_axes([.178, .172, .292, .294])
    raw = fig.add_axes([.657, .172, .307, .294])
    for panel, letter, heading in [(ax, "a", "Prediction by method"), (pred, "b", "Prediction gain"),
                                    (adj, "c", "Adjusted selection gain"), (raw, "d", "Raw selection gain")]:
        title(fig, panel, letter, heading, .025)
    ax.axvline(0, lw=.9, color=GREY)
    for i, panel in enumerate(panels):
        group = a.loc[a.panel.eq(panel)].set_index("method").reindex(METHODS[1:])
        y = np.arange(5)+(i-.5)*.29 if len(panels) == 2 else np.arange(5)
        col, shape = COLOURS[i]
        ax.scatter(group.r2, y, color=col, s=52, marker=shape, edgecolors="white", linewidths=.65, zorder=3)
    ax.set_yticks(range(5), ["State", "Efficacy", "Ridge", "Boosted", "Calibrated"])
    ax.tick_params(axis="y", length=0, pad=7)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(4.45, -.55)
    ax.set_xlabel("Held-target prediction R²", labelpad=7)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    b = forest(pred, delta, "delta_r2", panels, "Change in held-target R²")
    c = forest(adj, delta, "adjusted_selection_gain", panels, "Difference in adjusted burden (SD)", margin=.1)
    d = forest(raw, delta, "raw_selection_gain", panels, "Difference in log burden")
    labels, denominators = [], []
    for i, panel in enumerate(panels):
        strict = "native" not in panel.lower() and "all" not in panel.lower()
        n = int(a.loc[a.panel.eq(panel), "targets"].iloc[0])
        text = "CD4 overlap" if strict else "Native panel"
        labels.append(marker(f"{text} ({n} targets)", *COLOURS[i]))
        denominators.append(f"{text}, {n} targets")
    labels += [marker("CD4 source", INK, "s", False),
               Line2D([], [], color=TEAL, lw=1.2, ls=(0, (2, 2)), label="0.10 SD margin")]
    fig.legend(handles=labels, loc="lower center", bbox_to_anchor=(.53,.025),
               ncol=len(labels), handletextpad=.4, columnspacing=1.3)
    caption = (
        "Independent evaluation across melanoma culture conditions. The screen measured genetic "
        "perturbations in control culture, interferon γ treatment and co-culture. The eligible denominator "
        "is shown for each evaluated panel ("+", ".join(denominators)+"). "
        f"The CD4 overlap contained {meta['complete_mapped_targets']} complete targets from "
        f"{meta['mapped_native_targets']} designed overlaps. The minimum for a separate comparison was 100. "
        "Models were trained within the "
        "independent study, grouping each target across conditions. (a) Prediction of distal burden "
        "on held-out targets. The raw score has no fitted prediction. (b) Calibrated boosting minus ridge "
        "in predictive R². Individual-condition points are descriptive. The pooled external estimate "
        "includes a paired interval. (c, d) Each method selected the lowest "
        "decile from two conditions and was evaluated in the third. The difference is ridge-selected "
        "minus boosting-selected burden in reference-adjusted SDs (c) and log-count units (d). Positive "
        "values favour boosting. The shaded row gives the pooled comparison. Selection gains weight "
        "each held condition equally. Bars are paired target-bootstrap 95% intervals conditional on the fitted "
        "scores. CD4 values are shown for comparison and use that study's own assay and perturbation "
        "criteria. Its predictive R² difference was originally reported as a point estimate."
    )
    save_figure(fig, 7, {"A": a, "B": b, "C": c, "D": d}, caption)


if __name__ == "__main__":
    main()
