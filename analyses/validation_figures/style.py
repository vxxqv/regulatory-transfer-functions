"""Common artwork settings for the validation figures."""

from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "analyses/validation_figures/results"
INK = "#263747"
NAVY = "#235671"
TEAL = "#167E82"
RUST = "#B95132"
GREY = "#79848D"
FAINT = "#E2E8EB"
METHODS = ["raw", "state", "efficacy", "ridge", "historical_hgb", "calibrated_hgb"]
SHORT = ["Raw", "State", "Cis", "Ridge", "Boost", "Cal."]


def settings():
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "font.size": 13, "axes.labelsize": 14, "xtick.labelsize": 12.5, "ytick.labelsize": 12.5,
        "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK, "ytick.color": INK,
        "axes.edgecolor": GREY, "axes.linewidth": .7, "axes.spines.top": False,
        "axes.spines.right": False, "xtick.major.size": 3, "ytick.major.size": 3,
        "axes.unicode_minus": True, "figure.facecolor": "white", "savefig.facecolor": "white",
        "pdf.fonttype": 42, "svg.fonttype": "none", "svg.hashsalt": "regulatory-response-validation",
        "legend.frameon": False, "legend.fontsize": 12, "lines.solid_capstyle": "round",
    })


def title(fig, ax, letter, words, top=.018):
    pos = ax.get_position()
    fig.text(pos.x0, pos.y1 + top, letter.lower(), ha="left", va="bottom",
             fontsize=17, fontweight="bold", color=INK)
    fig.text(pos.x0 + .027, pos.y1 + top, words, ha="left", va="bottom",
             fontsize=15.5, fontweight="bold", color=INK)


def marker(label, colour, symbol, filled=True):
    return Line2D([], [], ls="", marker=symbol, color=colour, markeredgewidth=1.3,
                  markerfacecolor=colour if filled else "white", markersize=7, label=label)


def save_figure(fig, number, frames, caption, *, root=ROOT):
    folder = root / f"figures/methodology/fig{number:02d}"
    source = root / "analyses/validation_figures/results"
    folder.mkdir(parents=True, exist_ok=True)
    source.mkdir(parents=True, exist_ok=True)
    for letter, frame in frames.items():
        frame.to_csv(source / f"figure{number}_{letter}.csv", index=False, lineterminator="\n")
    stem = folder / f"fig{number:02d}"
    fig.savefig(stem.with_suffix(".png"), dpi=600, metadata={"Author": "Vivaan Patni"})
    fig.savefig(stem.with_suffix(".pdf"), metadata={"Author": "Vivaan Patni", "CreationDate": None})
    fig.savefig(stem.with_suffix(".svg"), metadata={"Creator": "Vivaan Patni", "Date": None})
    (folder / "caption.txt").write_text(f"Figure {number}. {caption.strip()}\n", encoding="utf8")
    plt.close(fig)
