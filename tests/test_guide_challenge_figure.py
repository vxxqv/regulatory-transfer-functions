from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def test_panels_recover_observed_comparisons_and_permutation_counts():
    src = ROOT/"analyses/paired_guide_validation/results"
    panels = ROOT/"analyses/guide_figure/results"
    read = lambda name: pd.read_csv(panels/f"figure9_{name}.csv")
    pd.testing.assert_frame_equal(read("A"),pd.read_csv(src/"rates.csv"))
    comp = pd.read_csv(src/"contrasts.csv")
    space = comp[comp.held_state.ne("All") & comp.comparison.eq("partner guide")]
    pd.testing.assert_frame_equal(read("B"), space.reset_index(drop=True))
    by = ["comparison","held_state","source_guide"]
    pd.testing.assert_frame_equal(read("C").set_index(by).sort_index(), comp[comp.held_state.eq("All")].set_index(by).sort_index())
    hist = read("D")
    schemes = [("Outcome block", "matched_null"), ("Guide pair", "reciprocal_null")]
    raw = [pd.read_csv(src/f"{name}.csv").difference_pp for _, name in schemes]
    edges = np.histogram_bin_edges(np.concatenate(raw), bins=28)
    assert hist.scheme.unique().tolist() == [scheme for scheme, _ in schemes]
    for (scheme, _), draws in zip(schemes, raw, strict=True):
        part = hist[hist.scheme.eq(scheme)]
        np.testing.assert_allclose(part.bin_left_pp, edges[:-1])
        np.testing.assert_allclose(part.bin_right_pp, edges[1:])
        np.testing.assert_array_equal(part.permutations, np.histogram(draws, bins=edges)[0])
        assert part.permutations.sum() == 1999
    pd.testing.assert_frame_equal(read("D_references"), pd.read_csv(src/"permutation_comparison.csv"))
