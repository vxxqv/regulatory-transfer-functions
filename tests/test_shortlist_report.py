from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.shortlist_report import main, paired_report, report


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


def test_reader_exports_attainable_paired_range(tmp_path, monkeypatch):
    states = ["a","b","c"]
    rows = [(f"T{i}", s, m, str(i % 2), i if m == "ridge" else -i,
             0.0 if i in [0, 1, 9] else np.log(2.0)) for i in range(10) for s in states
            for m in ["ridge","alternative"]]
    data = pd.DataFrame(rows, columns=["target","state","method","fold","score","observed_log_burden"])
    src, out = tmp_path/"scores.csv", tmp_path/"shortlists"
    data.to_csv(src,index=False)
    monkeypatch.setattr("sys.argv", ["shortlist","--scores",str(src),"--states",*states,"--output",str(out)])
    main()
    result = pd.read_csv(out/"paired_bounds.csv")
    contrast = result[result.method.eq("alternative")]
    assert len(contrast)==3 and contrast.reference.eq("ridge").all()
    assert contrast.lower_pp.eq(-100).all() and contrast.upper_pp.eq(100).all()
    assert contrast.uniform_pp.eq(0).all() and contrast.zero_difference_pp.eq(0).all()
    with pytest.raises(ValueError,match="absent"):
        paired_report(report(data,states)[1],"absent")
