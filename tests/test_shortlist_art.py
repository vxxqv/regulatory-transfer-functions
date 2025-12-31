import os
from pathlib import Path
import xml.etree.ElementTree as ET

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from PIL import Image
from pypdf import PdfReader

from analyses.shortlist_figures import decisions, ties
from analyses.shortlist_figures.common import ROOT

INPUT = Path(os.environ.get("RTF_SHORTLIST_SOURCE_ROOT", ROOT))
SOURCE = ROOT / "analyses/shortlist_figures/results"


def panel(n, letter):
    return pd.read_csv(SOURCE / f"figure{n}_{letter}.csv")


def match(source, authority, keys, columns):
    lookup = authority.set_index(keys, verify_integrity=True)
    indexed = source.set_index(keys, verify_integrity=True)
    pd.testing.assert_frame_equal(indexed[columns], lookup.loc[indexed.index, columns], check_dtype=False,
                                  rtol=1e-12, atol=1e-12)


def test_bounds_and_intervals_use_the_frozen_paired_results():
    data = pd.read_csv(INPUT / "analyses/shortlist_identification/results/paired_bounds.csv")
    keys = ["cohort", "held_state", "method", "comparator"]
    for letter in "ABCD":
        rows = panel(4, letter)
        assert len(rows) == 5 and rows.method.nunique() == 5
        assert set(rows.comparator) == {"ridge"} and "ridge" not in set(rows.method)
        assert set(rows.held_state) == {"All"}
        columns = [c for c in rows.columns if c not in keys]
        match(rows, data, keys, columns)
    counts = pd.read_csv(INPUT / "analyses/shortlist_identification/results/threshold_recovery.csv")
    keys += ["endpoint"]
    for letter in "EF":
        rows = panel(4, letter)
        assert len(rows) == 3
        columns = [c for c in rows.columns if c not in keys + ["display", "equivalent_endpoint"]]
        match(rows, counts, keys, columns)
    e, f = panel(4, "E"), panel(4, "F")
    np.testing.assert_allclose(100 * (e.selected_positive_slots - e.ridge_selected_positive_slots) /
                               e.selected_slots, f.gain_pp)


def test_decision_figures_preserve_units_gates_and_policies():
    base = INPUT / "analyses/direct_decision/results"
    pairs = pd.read_csv(base / "contrasts.csv")
    perf = pd.read_csv(base / "performance.csv")
    keys = ["cohort", "held_state", "method"]
    for letter in "AC":
        rows = panel(5, letter)
        pkeys = keys + ["comparator", "metric"]
        match(rows, pairs, pkeys, [c for c in rows.columns if c in pairs and c not in pkeys])
        if letter == "C":
            for col in ["benefit", "ci_low", "ci_high"]:
                np.testing.assert_allclose(rows[col + "_pp"], 100 * rows[col])
            assert set(rows.metric) == {"yield_gain", "global_yield_gain"}
    for letter in "BDE":
        rows = panel(5, letter)
        match(rows, perf, keys, [c for c in rows.columns if c in perf and c not in keys])
    b = panel(5, "B")
    assert len(b) == 9 and b.method.nunique() == 9
    for col in ["random_yield", "yield_fraction", "yield_ci_low", "yield_ci_high"]:
        np.testing.assert_allclose(b[col + "_percent"], 100 * b[col])
    e = panel(5, "E")
    assert not e.eligible.any() and e.zero_count.sum() == 4 and (e.target_state_rows == 201).all()
    assert (e.minimum_event_targets == 20).all() and (e.minimum_nonevent_targets == 20).all()


@pytest.mark.parametrize("module,number,count", [(ties, 4, 6), (decisions, 5, 5)])
def test_text_bounds_panels_and_plotted_intervals(module, number, count, monkeypatch):
    def inspect(fig, n, frames, *args):
        try:
            assert n == number and len(fig.axes) == count
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
            text = list(fig.texts) + [t for legend in fig.legends for t in legend.get_texts()]
            for ax in fig.axes:
                text.extend(ax.texts)
                if ax.axison:
                    text.extend(ax.get_xticklabels() + ax.get_yticklabels() + [ax.xaxis.label, ax.yaxis.label])
                    low, high = ax.get_xlim()
                    for collection in ax.collections:
                        for segment in collection.get_segments():
                            assert len(segment) == 2 and (segment[:, 0] >= low).all() and (segment[:, 0] <= high).all()
            boxes = [(t.get_text(), t.get_window_extent(renderer)) for t in text
                     if t.get_visible() and t.get_text().strip()]
            w, h = fig.canvas.get_width_height()
            for i, (label, box) in enumerate(boxes):
                assert box.x0 >= 0 and box.y0 >= 0 and box.x1 <= w and box.y1 <= h, label
                for other, other_box in boxes[:i]:
                    assert not box.padded(-.8).overlaps(other_box.padded(-.8)), (label, other)
            titles = [t for t in fig.texts if t.get_gid() and t.get_gid().endswith("title")]
            letters = [t for t in fig.texts if t not in titles]
            assert len(titles) == len(letters) == count
            for label, name in zip(letters, titles):
                assert label.get_position()[1] == name.get_position()[1]
        finally:
            plt.close(fig)
    monkeypatch.setattr(module, "save", inspect)
    module.draw(INPUT)


@pytest.mark.parametrize("module,number,size,count", [(ties, 4, (7200, 6000), 6), (decisions, 5, (7200, 6330), 5)])
def test_private_exports_are_editable_vectors(module, number, size, count, tmp_path):
    relative = Path(f"fig{number:02d}") / f"fig{number:02d}"
    stem = ROOT / "figures/methodology_validation" / relative
    if not all(stem.with_suffix(s).is_file() for s in [".png", ".svg", ".pdf"]):
        module.draw(INPUT, tmp_path, tmp_path / "sources")
        stem = tmp_path / relative
    with Image.open(stem.with_suffix(".png")) as png:
        assert png.size == size and abs(png.info["dpi"][0] - 600) < .1
        png.verify()
    root = ET.parse(stem.with_suffix(".svg")).getroot()
    ns = {"s": "http://www.w3.org/2000/svg"}
    assert not root.findall(".//s:image", ns)
    assert len(root.findall(".//s:text", ns)) >= 35
    assert sum(e.get("id", "").startswith("panel-") for e in root.iter()) == 2 * count
    pdf = PdfReader(stem.with_suffix(".pdf"))
    assert len(pdf.pages) == 1 and not list(pdf.pages[0].images)
    assert len(pdf.pages[0].extract_text()) > 400
    np.testing.assert_allclose([float(pdf.pages[0].mediabox.width), float(pdf.pages[0].mediabox.height)],
                               np.array(size) * 72 / 600, atol=.01)
    caption = (stem.parent / "caption.txt").read_text(encoding="utf-8")
    assert caption.startswith(f"Figure {number}.") and "95%" in caption
