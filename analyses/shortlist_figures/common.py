"""Shared vector styling and source-table exports."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from analyses.validation_figures.style import FAINT, GREY, INK, NAVY, RUST, TEAL, settings

ROOT = Path(__file__).resolve().parents[2]
SOURCE = Path(__file__).resolve().parent / "results"
METHODS = ["raw", "state", "efficacy", "historical_hgb", "calibrated_hgb"]
LABEL = {"raw": "Raw count", "state": "State only", "efficacy": "Cis effect", "ridge": "Ridge",
         "historical_hgb": "Boosting", "calibrated_hgb": "Cal. boosting", "prevalence": "Prevalence",
         "zero_history": "Zero history", "direct_logistic": "Direct logistic"}
STATES = ["Rest", "Stim8hr", "Stim48hr", "All"]
STATE_LABEL = ["Rest", "8 hours", "48 hours", "All states"]
PALE = "#D3E4E6"
GRID = "#E4E8E9"
MUTED = "#667780"
DARK_RUST = "#AD4C2B"


def set_style():
    settings()
    plt.rcParams.update({"font.size": 12.4, "axes.labelsize": 12.3, "xtick.labelsize": 11.5,
                         "ytick.labelsize": 12.1, "legend.fontsize": 11.4, "axes.labelpad": 6,
                         "axes.linewidth": .8, "svg.fonttype": "none", "pdf.fonttype": 42})


def heading(fig, ax, letter, label, *, x=None):
    box = ax.get_position()
    x = box.x0 if x is None else x
    y = box.y1 + .018
    for key, pos, size, text in ((letter, x, 15.8, letter.lower()), ("title", x + .030, 14.0, label)):
        artist = fig.text(pos, y, text, va="baseline", ha="left", fontsize=size, fontweight="bold")
        artist.set_gid(f"panel-{letter.lower()}-{key.lower()}")


def forest(ax, labels, limits, ticks, xlabel, reference=0, *, pad=8):
    y = np.arange(len(labels))
    ax.set_xlim(*limits)
    ax.set_ylim(len(labels) - .45, -.55)
    ax.set_yticks(y, labels)
    ax.set_xticks(ticks)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=pad)
    ax.tick_params(axis="x", length=3.5, pad=3)
    ax.set_xlabel(xlabel)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, linewidth=.65)
    if reference is not None:
        ax.axvline(reference, color=GREY, linewidth=.9, zorder=1)
    return y


def interval(ax, y, x, lo, hi, colour=NAVY, *, marker="o", open_marker=False, width=1.55, size=5.8):
    ax.hlines(y, lo, hi, color=colour, linewidth=width, zorder=3)
    ax.plot([lo, hi], [y, y], ls="", marker="|", color=colour, ms=5.4, mew=1.0, zorder=3)
    ax.plot(x, y, marker=marker, ms=size, ls="", color=colour, mfc="white" if open_marker else colour,
            mec=colour, mew=1.25, zorder=4)


def glyph(shape, colour, label, *, outline=False, line=False):
    return Line2D([], [], ls="-" if line else "", color=colour, lw=1.4, marker=shape, ms=6.3,
                  mfc="white" if outline else colour, mec=colour, label=label)


def save(fig, number, panels, caption, artwork, sources=SOURCE):
    if sorted(panels) != list("ABCDEF"[:len(panels)]):
        raise ValueError("Nonconsecutive panel labels")
    folder = Path(artwork) / f"fig{number:02d}"
    folder.mkdir(parents=True, exist_ok=True)
    sources = Path(sources)
    sources.mkdir(parents=True, exist_ok=True)
    for letter, frame in panels.items():
        if frame.empty:
            raise ValueError(f"Empty source for panel {letter}")
        frame.to_csv(sources / f"figure{number}_{letter}.csv", index=False, lineterminator="\n")
    stem = folder / f"fig{number:02d}"
    fig.savefig(stem.with_suffix(".png"), dpi=600, metadata={"Author": "Vivaan Patni"})
    fig.savefig(stem.with_suffix(".pdf"), metadata={"Author": "Vivaan Patni", "CreationDate": None})
    fig.savefig(stem.with_suffix(".svg"), metadata={"Creator": "Vivaan Patni", "Date": None})
    (folder / "caption.txt").write_text(f"Figure {number}. {caption.strip()}\n", encoding="utf-8")
    plt.close(fig)
