"""Drawing conventions for the response figures."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "analyses/response_figures/results"
DEST = ROOT / "figures/methodology"
INK, MUTED, GUIDE, ZERO = "#263747", "#546471", "#E1E6E8", "#6F7E86"
NAVY, TEAL, RED = "#235671", "#167E82", "#B95132"
STATES = ("Rest", "Stim8hr", "Stim48hr")
STATE_NAMES = ("Rest", "8 h", "48 h")
STATE_COLORS = ("#236C91", "#B35A2C", "#177C70")
STATE_MARKERS = ("o", "s", "^")
STATE_LINES = ("-", "--", "-.")
METHODS = ("raw", "state", "efficacy", "ridge", "historical_hgb", "calibrated_hgb")
NAMES = ("Raw burden", "State only", "Efficacy", "Ridge", "Historical boosting", "Calibrated boosting")
METHOD_COLORS = ("#77828A", "#77828A", "#77828A", NAVY, TEAL, RED)
METHOD_MARKERS = ("o", "o", "o", "o", "s", "^")
TILE_BREAKS = (1, 2, 5, 10, 25, 100)
TILE_LABELS = ("1", "2-4", "5-9", "10-24", "25-99", "≥100")
TILE_PALETTE = ("#CFDFE2", "#A4C4CC", "#77A8B2", "#498893", "#246579", "#183D59")
PERCENT = FuncFormatter(lambda value, _: f"{value:.0%}")
COUNT = FuncFormatter(lambda value, _: f"{value:,.0f}")


def style():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "font.size": 13, "axes.labelsize": 13, "xtick.labelsize": 12.5, "ytick.labelsize": 12.5,
        "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
        "axes.edgecolor": "#869198", "axes.linewidth": .65,
        "axes.spines.right": False, "axes.spines.top": False, "axes.axisbelow": True,
        "axes.labelpad": 5, "xtick.major.size": 3.1, "ytick.major.size": 3.1,
        "xtick.major.width": .6, "ytick.major.width": .6, "figure.facecolor": "white",
        "legend.frameon": False, "legend.fontsize": 12, "legend.title_fontsize": 12,
        "pdf.fonttype": 42, "svg.fonttype": "none", "svg.hashsalt": "response-scores",
    })


def table(panel):
    return pd.read_csv(SOURCE / f"figure{panel}.csv")


def ranked(frame, column="method", order=METHODS):
    return frame.set_index(column).loc[list(order)].reset_index()


def figure(height=8.15):
    return plt.figure(figsize=(11.4, height))


def heading(fig, letter, label, x, y):
    fig.text(x, y, letter, va="baseline", ha="left", size=17, weight="bold")
    fig.text(x + .032, y, label, va="baseline", ha="left", size=16, weight="bold")


def axes(fig, left, bottom, right, top, grid=None):
    ax = fig.add_axes((left, bottom, right - left, top - bottom))
    if grid:
        ax.grid(axis=grid, color=GUIDE, lw=.6)
    return ax


def zero(ax, value=0, orientation="x", **kwargs):
    draw = ax.axvline if orientation == "x" else ax.axhline
    draw(value, **({"color": ZERO, "lw": 1, "zorder": 1} | kwargs))


def marker(color, symbol="o", line="None", label=None, open_symbol=False):
    return Line2D([], [], color=color, linestyle=line, marker=symbol, markersize=5.2,
                  lw=1.6, markerfacecolor="white" if open_symbol else color, label=label)


def line_key(color=ZERO, style="--", label=None):
    return Line2D([], [], color=color, lw=1.2, ls=style, label=label)


def key(fig, handles, title, x=.5, y=.055, ncol=None, spacing=1.1):
    legend = fig.legend(handles=handles, title=title, loc="center", bbox_to_anchor=(x, y),
                        bbox_transform=fig.transFigure, ncol=ncol or len(handles),
                        handlelength=1.35, handletextpad=.4, columnspacing=spacing,
                        labelspacing=.35, borderpad=0)
    legend.get_title().set(color=MUTED, size=11.8)
    return legend


def state_key(fig, x=.5, y=.055, lines=False):
    return key(fig, [marker(c, m, l if lines else "None", n)
                     for c, m, l, n in zip(STATE_COLORS, STATE_MARKERS, STATE_LINES, STATE_NAMES)],
               "Experimental state", x=x, y=y, spacing=1.1)


def intervals(ax, centre, lower, upper, positions, color=INK, symbol="o", ms=5.2, open_symbol=False):
    centre, lower, upper = map(np.asarray, (centre, lower, upper))
    if not (np.isfinite([centre, lower, upper]).all() and
            (lower <= centre + 1e-12).all() and (centre <= upper + 1e-12).all()):
        raise ValueError("Invalid interval endpoints")
    ax.errorbar(centre, positions, xerr=(np.maximum(centre - lower, 0),
                                         np.maximum(upper - centre, 0)),
                fmt=symbol, color=color, mfc="white" if open_symbol else color,
                mew=.95, ms=ms, lw=1.3, capthick=.85, capsize=2.4, zorder=3)


def rows(ax, positions, labels=None, limits=None):
    ax.set_yticks(positions, labels if labels is not None else [""] * len(positions))
    ax.set_ylim(limits if limits is not None else (max(positions) + .55, min(positions) - .55))
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=6)


def tile_counts(x, y, xedges, yedges):
    x, y = np.asarray(x), np.asarray(y)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Missing density coordinates")
    cells = np.histogram2d(x, y, bins=(xedges, yedges))[0].astype(int)
    if cells.sum() != len(x):
        raise ValueError("Density limits excluded observations")
    i, j = np.nonzero(cells)
    return pd.DataFrame({"x_low": xedges[i], "x_high": xedges[i + 1],
                         "y_low": yedges[j], "y_high": yedges[j + 1], "n": cells[i, j]})


def tiles(ax, data):
    vertices = np.stack([data[["x_low", "y_low"]], data[["x_high", "y_low"]],
                         data[["x_high", "y_high"]], data[["x_low", "y_high"]]], axis=1)
    face = np.array(TILE_PALETTE)[np.searchsorted(TILE_BREAKS, data.n, side="right") - 1]
    ax.add_collection(PolyCollection(vertices, facecolors=face, edgecolors="face",
                                     linewidths=.21, antialiaseds=False))


def tile_key(fig, x, y, title):
    return key(fig, [Patch(facecolor=c, label=l) for c, l in zip(TILE_PALETTE, TILE_LABELS)],
               title, x=x, y=y, spacing=.65)


def check_layout(fig):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    labels = list(fig.texts)
    for ax in fig.axes:
        labels += [ax.title, ax.xaxis.label, ax.yaxis.label]
        xmin, xmax = sorted(ax.get_xlim())
        ymin, ymax = sorted(ax.get_ylim())
        for bars in (c for c in ax.containers if getattr(c, "has_xerr", False)):
            for group in bars.lines[2]:
                segments = np.vstack(group.get_segments())
                if (segments[:, 0].min() < xmin or segments[:, 0].max() > xmax or
                        segments[:, 1].min() < ymin or segments[:, 1].max() > ymax):
                    raise ValueError("Plotted interval exceeds the axis limits")
        for axis in (ax.xaxis, ax.yaxis):
            limits = sorted(axis.get_view_interval())
            labels.extend(tick.label1 for tick in axis.get_major_ticks()
                          if limits[0] <= tick.get_loc() <= limits[1])
    for legend in fig.legends:
        labels.extend([legend.get_title(), *legend.get_texts()])
    visible = [t for t in labels if t.get_visible() and t.get_text().strip()]
    boxes = [(t.get_text(), t.get_window_extent(renderer)) for t in visible]
    for i, (text, a) in enumerate(boxes):
        if not all(fig.bbox.padded(.6).contains(x, y) for x, y in a.get_points()):
            raise ValueError(f"Clipped text: {text}")
        for other, b in boxes[:i]:
            overlap_x = min(a.x1, b.x1) - max(a.x0, b.x0)
            overlap_y = min(a.y1, b.y1) - max(a.y0, b.y0)
            if min(overlap_x, overlap_y) > .8:
                raise ValueError(f"Overlapping text: {text} / {other}")


def save(fig, number, caption):
    folder = DEST / f"fig{number:02d}"
    folder.mkdir(parents=True, exist_ok=True)
    check_layout(fig)
    for suffix in ("png", "pdf", "svg"):
        path = folder / f"fig{number:02d}.{suffix}"
        meta = {"png": {"Author": "Vivaan Patni"},
                "pdf": {"Creator": "Vivaan Patni", "Author": "Vivaan Patni", "CreationDate": None},
                "svg": {"Creator": "Vivaan Patni", "Date": None}}[suffix]
        fig.savefig(path, dpi=600, metadata=meta)
    (folder / "caption.txt").write_text(caption + "\n", encoding="utf-8")
    plt.close(fig)
