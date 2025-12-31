from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.shortlist_report import report


ROOT = Path(__file__).resolve().parents[1]


def test_report_recovers_external_shortlists_and_yields():
    base = ROOT / "analyses/independent_prioritisation/results"
    scores = pd.read_parquet(base / "all_scores.parquet")
    states = ["Control", "IFNg", "Co-culture"]
    inventory, decisions, summary = report(scores, states)
    assert len(inventory) == 201 and inventory.eligible.all()
    keys = ["target", "held_state", "method"]
    saved = pd.read_parquet(base / "all_selections.parquet").rename(columns={"condition": "held_state"})
    pd.testing.assert_series_equal(decisions.set_index(keys).selected.sort_index(),
                                   saved.set_index(keys).selected.sort_index())
    archived = pd.read_csv(ROOT / "analyses/endpoint_sensitivity/results/decision_yields.csv")
    archived = archived.loc[archived.cohort.eq("melanoma")].set_index(keys[1:]).sort_index()
    actual = summary.set_index(keys[1:]).sort_index()
    np.testing.assert_allclose(actual.hit_fraction, archived.hit_fraction, atol=1e-12)
    assert (actual.selected == 21).all()


def test_ties_incomplete_targets_and_fold_identity():
    targets = [f"T{i:02d}" for i in range(12)]
    states = ["a", "b", "c"]
    frame = pd.DataFrame([(t, s, "ridge", i % 2, 0., 0.) for i, t in enumerate(targets)
                          for s in states if i < 11 or s != "b"],
                         columns=["target", "state", "method", "fold", "score", "observed_log_burden"])
    inv, choices, summary = report(frame.sample(frac=1, random_state=4), states)
    assert inv.loc[~inv.eligible, "target"].tolist() == ["T11"]
    assert set(choices.loc[choices.selected, "target"]) == {"T00", "T01"}
    np.testing.assert_allclose(summary.hit_fraction, 2/11)
    np.testing.assert_allclose(summary.random_hit_fraction, 2/11)
    corrupted = frame.copy()
    corrupted.loc[0, "fold"] = 99
    with pytest.raises(ValueError, match="multiple folds"):
        report(corrupted, states)
    with pytest.raises(ValueError, match="Duplicate"):
        report(pd.concat([frame, frame.iloc[:1]]), states)
