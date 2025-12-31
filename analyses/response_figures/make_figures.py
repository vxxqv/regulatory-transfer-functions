"""Render the manuscript figures from their published panel tables."""
from __future__ import annotations

import argparse

import numpy as np
from matplotlib.patches import Patch

if __package__:
    from . import graphics as g
else:
    import graphics as g


def response():
    fig = g.figure(8.25)
    g.heading(fig, "a", "Cis effect and distal response", .028, .956)
    g.heading(fig, "b", "Adjusted response", .607, .956)
    g.heading(fig, "c", "Prediction of burden", .028, .505)
    g.heading(fig, "d", "Stability of the response tails", .562, .505)

    data = g.table("1_A")
    xedges, yedges = np.linspace(0, 60, 25), np.linspace(0, 9, 28)
    for j, (state, name, color) in enumerate(zip(g.STATES, g.STATE_NAMES, g.STATE_COLORS)):
        frame = data.loc[data.culture_condition.eq(state)]
        left = .080 + j * .165
        ax = g.axes(fig, left, .602, left + .15, .862)
        g.tiles(ax, g.tile_counts(frame.cis_magnitude, frame.log1p_n_downstream, xedges, yedges))
        ax.set(xlim=(0, 60), ylim=(0, 9), xticks=[0, 30, 60], yticks=[0, 3, 6, 9])
        ax.get_xticklabels()[0].set_ha("left")
        ax.get_xticklabels()[-1].set_ha("right")
        ax.set_title(f"{name}  ·  {len(frame):,}", fontsize=12.6, color=color, pad=5)
        if j == 0:
            ax.set_ylabel("Log distal burden")
        else:
            ax.tick_params(labelleft=False, left=False)
            ax.spines["left"].set_visible(False)
        if j == 1:
            ax.set_xlabel("Absolute reported cis effect")

    ax = g.axes(fig, .677, .602, .971, .883, grid="y")
    residuals = g.table("1_B")
    for state, color, line in zip(g.STATES, g.STATE_COLORS, g.STATE_LINES):
        values = np.sort(residuals.loc[residuals.culture_condition.eq(state), "transfer_residual"])
        ax.step(values, np.arange(1, len(values) + 1) / len(values), where="post",
                color=color, ls=line, lw=1.8)
    g.zero(ax)
    ax.set(xlim=(-4, 8), ylim=(0, 1.025), xticks=[-4, 0, 4, 8], yticks=[0, .25, .5, .75, 1],
           xlabel="Cross-fitted residual", ylabel="Cumulative observations")
    ax.yaxis.set_major_formatter(g.PERCENT)
    ax.tick_params(axis="x", pad=5.5)

    ax = g.axes(fig, .189, .169, .494, .435, grid="x")
    performance = g.ranked(g.table("1_C"), order=g.METHODS[1:])
    ys = np.arange(len(performance))
    for y, value, color, symbol in zip(ys, performance.r2, g.METHOD_COLORS[1:], g.METHOD_MARKERS[1:]):
        ax.hlines(y, 0, value, color=color, lw=2)
        ax.scatter(value, y, s=39, marker=symbol, facecolor=color, edgecolor="white", lw=.55, zorder=3)
    g.zero(ax, zorder=1)
    g.rows(ax, ys, g.NAMES[1:])
    ax.set(xlim=(-.005, .10), xticks=[0, .025, .05, .075, .10], xlabel="Target-held-out prediction R²")

    ax = g.axes(fig, .727, .169, .968, .435, grid="x")
    stability = g.table("1_D").set_index("metric")
    ordered = ["buffered_rank_retention", "amplified_rank_retention",
               "buffered_fixed_retention", "amplified_fixed_retention"]
    for j, metric in enumerate(ordered):
        row = stability.loc[metric]
        y = [0, 1, 2.6, 3.6][j]
        g.intervals(ax, [row.estimate], [row.ci_low], [row.ci_high], y,
                    color=g.NAVY, symbol="o" if j % 2 == 0 else "s", open_symbol=j >= 2)
    g.rows(ax, [0, 1, 2.6, 3.6], ["Buffered rank", "Amplified rank", "Buffered cutoff", "Amplified cutoff"])
    ax.axhline(1.8, color=g.GUIDE, lw=.7, zorder=0)
    ax.set(xlim=(0, 1), xticks=[0, .25, .5, .75, 1], xlabel="Targets retained")
    ax.xaxis.set_major_formatter(g.PERCENT)
    g.tile_key(fig, .281, .047, "Target-state observations per tile (a)")
    g.key(fig, [g.line_key(c, s, l) for c, s, l in zip(g.STATE_COLORS, g.STATE_LINES, g.STATE_NAMES)],
          "Measured state (b)", x=.773, y=.047)
    g.save(fig, 1, "Figure 1. Distal response magnitude and score stability. "
           "(a) All 15,807 observations for 6,105 perturbed genes in primary human CD4 T cells. Each state uses "
           "the same axes, 2.5-unit cis bins, one-third-unit log-burden bins and count scale. Strip labels give "
           "the number of target-state observations. Log burden is ln(1 + number of significant distal genes). "
           "(b) Empirical distributions of observed minus predicted log burden from historical boosting. "
           "(c) All five adjusted predictors use the same ten target folds. Raw burden has no fitted prediction. "
           "(d) The separate degree-adjusted sensitivity starts with 611 targets in each unshrunken tail. "
           "Filled symbols apply a newly ranked decile after shrinkage. Open symbols retain the original cutoff. "
           "Under fixed cutoffs, 187 buffered and 202 amplified targets remain in their original tail. "
           "Intervals are 95% target-bootstrap intervals conditional on the frozen scores.")


def calibration():
    fig = g.figure(8.4)
    for s in [("a", "Prediction calibration", .030, .955), ("b", "Prediction interval width", .557, .955),
              ("c", "Simultaneous target coverage", .030, .505), ("d", "Observations outside support", .557, .505)]:
        g.heading(fig, *s)

    ax = g.axes(fig, .105, .602, .474, .893, grid="both")
    binned = g.table("2_A")
    selected = [3, 4, 5]
    for j in selected:
        frame = binned.loc[binned.method.eq(g.METHODS[j])].sort_values("predicted_mean")
        ax.plot(frame.predicted_mean, frame.observed_mean, marker=g.METHOD_MARKERS[j],
                color=g.METHOD_COLORS[j], lw=1.45, ms=5.2, mfc="white", mew=1.15,
                ls=["-", "--", "-."][j - 3])
    ax.plot([.85, 2.82], [.85, 2.82], color=g.ZERO, lw=1.0, ls=":", zorder=1)
    ax.set(xlim=(.85, 2.82), ylim=(.85, 2.82), xticks=[1, 1.5, 2, 2.5],
           yticks=[1, 1.5, 2, 2.5], xlabel="Mean predicted log burden", ylabel="Mean observed log burden")

    ax = g.axes(fig, .628, .602, .967, .893, grid="y")
    intervals = g.table("2_B")
    widths = intervals.upper_log_burden - intervals.lower_log_burden
    limits = np.linspace(5.25, 9.5, 35)
    if not widths.between(limits.min(), limits.max()).all():
        raise ValueError("Width histogram excludes observations")
    ax.hist(widths, bins=limits, color="#7DAAB1", edgecolor="white", lw=.46)
    g.zero(ax, widths.mean(), color=g.NAVY, ls="--", lw=1.6, zorder=3)
    ax.set(xlim=(5.25, 9.55), xticks=[5.5, 6.5, 7.5, 8.5, 9.5], xlabel="95% interval width (log burden)",
           ylabel="Target-state observations")
    ax.yaxis.set_major_formatter(g.COUNT)

    ax = g.axes(fig, .230, .164, .487, .444, grid="x")
    covered = g.table("2_C")
    positions = [0, 1.35, 2.35, 3.35, 4.75, 5.75]
    labels = ["All", "1 measured state", "2 measured states", "3 measured states", "Within support", "Outside support"]
    for (_, row), y in zip(covered.iterrows(), positions):
        g.intervals(ax, [row.coverage], [row.ci_low], [row.ci_high], y, color=g.NAVY,
                    symbol="D" if y == 0 else "o", open_symbol=y == positions[-1])
    for h in [.68, 4.05]:
        ax.axhline(h, color=g.GUIDE, lw=.7, zorder=0)
    g.rows(ax, positions, [f"{s}  ({n:,})" for s, n in zip(labels, covered.targets)])
    g.zero(ax, .95, ls=":", lw=1.5)
    ax.set(xlim=(.905, .993), xticks=[.91, .93, .95, .97, .99], xlabel="Covered targets")
    ax.xaxis.set_major_formatter(g.PERCENT)

    ax = g.axes(fig, .675, .164, .966, .444, grid="x")
    flagged = g.ranked(g.table("2_D"), "state", g.STATES)
    for y, (n, total, color, symbol) in enumerate(zip(flagged["sum"], flagged["size"], g.STATE_COLORS, g.STATE_MARKERS)):
        proportion = n / total
        ax.hlines(y, 0, proportion, color=color, lw=2)
        ax.scatter(proportion, y, marker=symbol, s=45, c=color, edgecolor="white", lw=.6, zorder=3)
    g.rows(ax, range(3), [f"{s}  ({n:,})" for s, n in zip(g.STATE_NAMES, flagged["size"])])
    ax.set(xlim=(0, .065), xticks=[0, .02, .04, .06], xlabel="Outside training support")
    ax.xaxis.set_major_formatter(g.PERCENT)
    g.key(fig, [g.marker(g.METHOD_COLORS[j], g.METHOD_MARKERS[j], ["-", "--", "-."][j - 3],
                         g.NAMES[j], open_symbol=True) for j in selected],
          "Prediction deciles (a)", x=.275, y=.045, spacing=.8)
    g.key(fig, [g.line_key(g.NAVY, "--", "Mean width"), g.line_key(g.ZERO, ":", "95% coverage")],
          "References (b, c)", x=.774, y=.045)
    g.save(fig, 2, "Figure 2. Calibration and support for the burden predictions. "
           "(a) Each point is a within-method decile of predicted burden across 15,807 observations. "
           "The dotted diagonal indicates equality. (b) Widths of target-calibrated 95% prediction intervals "
           "for log significant-gene burden. The mean width is 6.12. (c) Coverage requires every available state "
           "for a target to fall in its interval. The six groups show the full target population, strata defined "
           "by state count, and strata defined by whether at least one observation falls outside training support. "
           "Parentheses give target denominators. Bars show descriptive 95% Wilson intervals. Coverage was "
           "5,809/6,105 overall and 560/600 for targets outside support. The dotted line marks the nominal 95%. "
           "(d) State denominators count target-state observations. The frozen 1st and 99th percentiles flagged "
           "247/5,092, 277/5,291 and 311/5,424 observations, respectively. All flagged observations are included.")


def prioritisation():
    fig = g.figure(8.85)
    for s in [("a", "Held-state burden", .027, .958), ("b", "Held-state adjusted burden", .552, .958),
              ("c", "Paired difference from ridge", .027, .495), ("d", "Agreement with ridge selection", .552, .495)]:
        g.heading(fig, *s)
    xlimits = [(.30, .775), (-.795, -.525)]
    xs = [[.3, .4, .5, .6, .7], [-.75, -.70, -.65, -.60, -.55]]
    for j, letter in enumerate(("A", "B")):
        left, right = (.191, .506) if j == 0 else (.584, .970)
        ax = g.axes(fig, left, .590, right, .90, grid="x")
        comparisons = g.table("3_" + letter)
        for y in range(0, 6, 2):
            ax.axhspan(y - .455, y + .455, color="#F0F4F5", zorder=0, lw=0)
        for k, state in enumerate(g.STATES):
            frame = g.ranked(comparisons.loc[comparisons.held_state.eq(state)])
            y = np.arange(6) + (k - 1) * .26
            g.intervals(ax, frame.estimate, frame.ci_low, frame.ci_high, y,
                        g.STATE_COLORS[k], g.STATE_MARKERS[k], ms=4.5)
        g.rows(ax, range(6), g.NAMES if j == 0 else None)
        ax.set(xlim=xlimits[j], xticks=xs[j], xlabel=("Log distal burden", "Ridge-adjusted burden (SD)")[j])

    ax = g.axes(fig, .191, .160, .506, .445, grid="x")
    differences = g.ranked(g.table("3_C"))
    ax.axvspan(.1, .123, color="#DCECE8", zorder=0, lw=0)
    g.zero(ax)
    g.zero(ax, .1, color=g.TEAL, ls=":", lw=1.5)
    for j, row in differences.iterrows():
        g.intervals(ax, [row.improvement], [row.ci_low], [row.ci_high], j,
                    g.METHOD_COLORS[j], g.METHOD_MARKERS[j], open_symbol=j == 3)
    g.rows(ax, range(6), g.NAMES)
    ax.set(xlim=(-.122, .123), xticks=[-.1, -.05, 0, .05, .1],
           xlabel="Ridge minus method (SD)")

    ax = g.axes(fig, .584, .160, .970, .445, grid="x")
    agreements = g.ranked(g.table("3_D"))
    for j, row in agreements.iterrows():
        overlap = 1 - row.fraction_selected_different_from_ridge
        ax.hlines(j, 0, overlap, color=g.METHOD_COLORS[j], lw=1.9)
        ax.plot(overlap, j, marker=g.METHOD_MARKERS[j], color=g.METHOD_COLORS[j],
                mfc="white" if j == 3 else g.METHOD_COLORS[j], ms=6, lw=0, zorder=3)
    g.rows(ax, range(6))
    ax.set(xlim=(0, 1.035), xticks=[0, .25, .50, .75, 1], xlabel="Selected targets also chosen by ridge")
    ax.xaxis.set_major_formatter(g.PERCENT)
    g.state_key(fig, x=.257, y=.047)
    g.key(fig, [g.line_key(g.ZERO, "-", "Equal burden"), g.line_key(g.TEAL, ":", "+0.10 SD margin")],
          "Paired comparison (c)", x=.744, y=.047)
    tests = g.ranked(g.table("3_permutations"), "held_state", g.STATES)
    q = tests.q_bh_three_state_tests.to_numpy()
    g.save(fig, 3, "Figure 3. Selecting low-response targets across the three measured CD4 states. "
           "Each comparison ranks the same 4,399 complete-state targets using their mean score percentile "
           "in two states and evaluates the selected 440 in the third. Tied ranks are ordered by target identifier. "
           "Other targets in that state can enter "
           "nuisance-model training. Rows have the same order in all four panels. (a) Raw log burden and "
           "(b) the cross-fitted ridge residual divided by its held-state standard deviation. Lower values "
           "meet the stated selection objective. (c) Ridge-selected minus method-selected adjusted "
           "burden averaged over held states. Positive differences favour the named method. The shaded area "
           "begins at the prespecified practical margin of +0.10 SD. The ridge comparison is identically zero. "
           "(d) Fraction of targets shared with ridge, averaged across held states. Intervals in a-c use "
           "2,000 paired target bootstraps with reranking and reselection, conditional on frozen scores. "
           f"Corrected P values from the matched-covariate permutations were {q[0]:.4f}, {q[1]:.4f} and {q[2]:.4f} "
           "in state order. The CD4 comparison was examined before the extended simulation benchmark.")


def negative_transfer():
    fig = g.figure(8.25)
    for s in [("a", "Observed and predicted burden", .03, .956), ("b", "Paired target errors", .556, .956),
              ("c", "Error by cis strength", .03, .506), ("d", "Influence of each target", .556, .506)]:
        g.heading(fig, *s)
    predictions = g.table("4_A")
    y = predictions.log1p_differentially_expressed_genes
    for j, (name, label, color, marker) in enumerate((("frozen_cd4_transfer", "Full", g.NAVY, "o"),
                                                      ("without_vector", "Without vectors", g.RED, "^"))):
        left = .092 + .205 * j
        ax = g.axes(fig, left, .605, left + .187, .868)
        ax.scatter(y, predictions[name], marker=marker, s=11, color=color, alpha=.48, linewidths=0)
        ax.plot([-.15, 8.4], [-.15, 8.4], color=g.ZERO, lw=1, ls=":", zorder=0)
        ax.set(xlim=(-.4, 8.55), ylim=(-1.15, 20.25), xticks=[0, 4, 8], yticks=[0, 5, 10, 15, 20])
        ax.set_title(label, fontsize=12.7, color=color, pad=5)
        if j == 0:
            ax.set_ylabel("Predicted log burden")
        else:
            ax.tick_params(labelleft=False, left=False)
            ax.spines["left"].set_visible(False)
    fig.text(.290, .546, "Observed RPE1 log burden", ha="center", va="center", fontsize=13)

    ax = g.axes(fig, .640, .605, .968, .89, grid="y")
    paired = g.table("4_B").sort_values(["squared_error_improvement", "target_gene"])
    rank = np.arange(1, len(paired) + 1)
    differences = paired.squared_error_improvement.to_numpy()
    for positive, color, symbol in ((False, g.RED, "v"), (True, g.TEAL, "^")):
        mask = differences > 0 if positive else differences < 0
        ax.scatter(rank[mask], differences[mask], s=14, marker=symbol, color=color, linewidths=0, zorder=3)
    tied = differences == 0
    if tied.any():
        ax.scatter(rank[tied], differences[tied], s=14, marker="o", color=g.INK, linewidths=0)
    ax.set_yscale("symlog", linthresh=.2)
    ax.set(xlim=(-8, 500), ylim=(-18, 180), xticks=[1, 125, 250, 375, 490],
           yticks=[-10, -1, 0, 1, 10, 100], xlabel="Targets ordered by error difference",
           ylabel="Full minus reduced squared error")
    ax.set_yticklabels(["−10", "−1", "0", "1", "10", "100"])
    ax.minorticks_off()
    g.zero(ax, orientation="y")

    ax = g.axes(fig, .194, .160, .484, .441, grid="x")
    strata = g.table("4_C").sort_values("quartile")
    for j, row in strata.iterrows():
        g.intervals(ax, [row.mse_improvement], [row.ci_low], [row.ci_high], j, color=g.NAVY,
                    symbol="D" if row.quartile == 0 else "o", open_symbol=row.quartile == 0)
    strata_labels = ["Missing" if value == 0 else f"Quartile {int(value)}" for value in strata.quartile]
    g.rows(ax, range(5), [f"{name}  ({n:,})" for name, n in zip(strata_labels, strata.targets)])
    g.zero(ax)
    ax.set(xlim=(-1.08, 4.45), xticks=[-1, 0, 1, 2, 3, 4], xlabel="Mean paired error difference")

    ax = g.axes(fig, .644, .160, .969, .441, grid="y")
    influence = g.table("4_D").sort_values(["leave_one_target_r2_improvement", "target_gene"])
    reference = g.table("4_D_reference").iloc[0].r2_improvement
    change = influence.leave_one_target_r2_improvement.to_numpy() - reference
    ax.scatter(rank, change, c=g.NAVY, s=12, linewidths=0, zorder=2)
    ax.set_yscale("symlog", linthresh=.0005)
    ax.set(xlim=(-8, 500), ylim=(-.09, .011), xticks=[1, 125, 250, 375, 490],
           yticks=[-.05, -.005, -.0005, 0, .0005, .005],
           xlabel="Omissions ordered by influence", ylabel="Change in R² improvement")
    ax.set_yticklabels(["−.05", "−.005", "−.0005", "0", ".0005", ".005"])
    ax.minorticks_off()
    g.zero(ax, orientation="y", color=g.ZERO, ls=":")
    g.key(fig, [g.marker(g.RED, "v", label=f"Worsened  ({(differences < 0).sum():,})"),
                g.marker(g.TEAL, "^", label=f"Improved  ({(differences > 0).sum():,})")],
          "Effect of removing vectors (b)", x=.270, y=.045)
    g.key(fig, [g.line_key(g.ZERO, ":", f"All 490 targets  (ΔR² = {reference:.3f})")],
          "Influence reference (d)", x=.766, y=.045)
    g.save(fig, 4, "Figure 4. Removing the CD4 vector features from the previously inspected RPE1 "
           "prediction benchmark. All 490 targets contribute frozen predictions. (a) Each point is a target. "
           "Full and reduced models use identical axes. The dotted line indicates equality. (b) Paired squared "
           "errors from full minus reduced predictions, ordered by difference. Removing vectors increased error "
           "for 238 targets and decreased it for 252. The vertical scale is linear within ±0.2 and logarithmic "
           "beyond that interval. (c) Mean paired differences with 95% target-bootstrap intervals by cis-strength "
           "quartile. Parentheses give denominators. The open diamond retains 42 targets with missing cis strength. "
           "(d) The change in the full-sample R² improvement when each target is omitted. The vertical scale is "
           "linear within ±0.0005 and logarithmic beyond it. R² increased from 0.0714 to 0.1909 in the full "
           "sample, a difference of 0.1196 (95% target-bootstrap interval 0.0150 to 0.2936). Leave-one-target "
           "improvements ranged from 0.0462 to 0.1267. The RPE1 readout was fitted in target-held-out folds "
           "and the CD4 feature representation used the full source atlas. This comparison provides development evidence.")


def signed_bins(values):
    values = np.asarray(values)
    if not np.isfinite(values).all() or (np.abs(values) > 1 + 1e-12).any():
        raise ValueError("Invalid response cosine")
    negative_edges = np.linspace(-1, 0, 21)
    positive_edges = np.linspace(0, 1, 21)
    values = np.clip(values, -1, 1)
    negative = np.histogram(values[values < 0], bins=negative_edges)[0]
    positive = np.histogram(values[values > 0], bins=positive_edges)[0]
    exact_zero = np.count_nonzero(values == 0)
    return negative_edges, negative, positive_edges, positive, exact_zero


def composition():
    fig = g.figure(8.6)
    for s in [("a", "Response magnitude and composition", .026, .958), ("b", "Evaluable state pairs", .566, .958),
              ("c", "Matched programme distances", .026, .508), ("d", "Signed response similarity", .554, .508)]:
        g.heading(fig, *s)
    ax = g.axes(fig, .098, .609, .485, .893, grid=None)
    pairs = g.table("5_A")
    xedges, yedges = np.linspace(0, 8., 33), np.linspace(0, 1., 41)
    cells = g.tile_counts(pairs.absolute_log2_gain_ratio, pairs.module_js_divergence, xedges, yedges)
    g.tiles(ax, cells)
    ax.set(xlim=(0, 8), ylim=(0, 1), xticks=[0, 2, 4, 6, 8], yticks=[0, .25, .5, .75, 1],
           xlabel=r"Absolute $\log_{2}$ gain ratio", ylabel="Module Jensen-Shannon divergence")

    ax = g.axes(fig, .690, .609, .962, .893, grid="x")
    counts = g.table("5_B")
    state_pairs = ("Rest to 8 h", "Rest to 48 h", "8 h to 48 h")
    pos = np.arange(3)
    ax.barh(pos, counts["sum"], height=.50, color=g.NAVY, zorder=2)
    ax.barh(pos, counts["size"] - counts["sum"], left=counts["sum"], height=.50,
            color="#F2F4F4", edgecolor="#89999E", linewidth=.65, hatch="///", zorder=2)
    g.rows(ax, pos, state_pairs)
    ax.set(xlim=(0, 5000), xticks=[0, 2000, 4000], xlabel="Matched target-state pairs")
    ax.xaxis.set_major_formatter(g.COUNT)

    ax = g.axes(fig, .180, .175, .485, .445, grid="x")
    distances = g.table("5_C")
    for j, row in distances.iterrows():
        g.intervals(ax, [row.observed_minus_null_median], [row.cluster_bootstrap_ci_low],
                    [row.cluster_bootstrap_ci_high], [0, 1.45, 2.45, 3.45][j],
                    color=g.NAVY, symbol="D" if j == 0 else "o")
    g.rows(ax, [0, 1.45, 2.45, 3.45], ["All state pairs", *state_pairs])
    ax.axhline(.75, color=g.GUIDE, lw=.7, zorder=0)
    g.zero(ax)
    ax.set(xlim=(-.4275, .025), xticks=[-.4, -.3, -.2, -.1, 0], xlabel="Aitchison distance minus matched null")

    ax = g.axes(fig, .645, .175, .965, .445, grid="y")
    cosines = g.table("5_D").response_cosine.dropna()
    ne, neg, pe, pos, exact_zero = signed_bins(cosines)
    for edges, n, color in ((ne, neg, g.RED), (pe, pos, g.TEAL)):
        present = n > 0
        ax.bar(edges[:-1][present] + np.diff(edges)[present] / 2, n[present] - .78,
               bottom=.78, width=.044, color=color, edgecolor="none", zorder=2)
    if exact_zero:
        ax.vlines(0, .78, exact_zero, color=g.NAVY, lw=1.6)
        ax.plot(0, exact_zero, marker="D", color=g.NAVY, ms=5.1)
    ax.set_yscale("log")
    ax.set(xlim=(-1.015, 1.025), ylim=(.78, 4200), xticks=[-1, -.5, 0, .5, 1],
           yticks=[1, 10, 100, 1000], xlabel="Signed response-vector cosine", ylabel="Matched pairs (log scale)")
    ax.yaxis.set_major_formatter(g.COUNT)
    ax.minorticks_off()
    g.tile_key(fig, x=.26, y=.068, title="Evaluable pairs per tile (a)")
    g.key(fig, [Patch(facecolor=g.NAVY, label="Evaluable"), Patch(facecolor="#F2F4F4",
          edgecolor="#89999E", hatch="///", label="Unavailable")], "Pair status (b)", x=.755, y=.068)
    g.key(fig, [Patch(facecolor=g.RED, label=f"Negative  ({neg.sum():,})"),
                g.marker(g.NAVY, "D", label=f"Exactly zero  ({exact_zero:,})"),
                Patch(facecolor=g.TEAL, label=f"Positive  ({pos.sum():,})")],
          "", x=.5, y=.019, spacing=1.8)
    g.save(fig, 5, "Figure 5. Programme composition across matched CD4 perturbations. "
           "(a) All 8,168 evaluable pairs. Tiles count observations in bins of 0.25 on the absolute log₂ gain "
           "axis and 0.025 on the module Jensen-Shannon divergence axis. (b) Evaluable pairs numbered "
           "2,671/4,635, 2,647/4,633 and 2,850/4,833 in the displayed state-pair order. Hatched segments "
           "retain the other 5,933 eligible comparisons. (c) Mean normalised Aitchison distance for each "
           "matched pair set minus the median permuted mean distance among magnitude-matched targets. "
           "Negative values indicate greater compositional similarity within perturbations. Bars show 95% "
           "target-cluster bootstrap intervals. All upper-tail tests have corrected P = 1. "
           "(d) The signed cosine distribution separates 26 negative, 2,388 exactly zero and 5,754 positive "
           "values. Bars use 0.05-wide bins and the diamond shows the exact-zero mass. Counts are logarithmic "
           "and the full theoretical cosine range is displayed. Response vectors contain significance-filtered "
           "distal coefficients scaled by cis magnitude. Squared module energy discards sign. The cross-target "
           "null assesses target identity. Replicate-level noise in state differences remains unresolved.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("figures", nargs="*", type=int, metavar="N", help="Figure numbers 1-5")
    args = parser.parse_args()
    plots = {1: response, 2: calibration, 3: prioritisation, 4: negative_transfer, 5: composition}
    selected = args.figures or sorted(plots)
    if not set(selected) <= set(plots):
        parser.error("Select figures 1-5")
    g.style()
    for n in dict.fromkeys(selected):
        plots[n]()
        print(f"Exported Figure {n}.", flush=True)


if __name__ == "__main__":
    main()
