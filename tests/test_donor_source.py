import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from analyses.donor_validation.extract import (
    ETAG, PAIRS, SIZE, STATES, audit_sample, distal_counts, map_columns,
)


RESULTS = Path(__file__).resolve().parents[1] / "analyses/donor_validation/results"


def test_direct_exclusion_and_unmeasured_rows():
    p = [[0, .1, .01, np.nan], [np.nan, np.nan, .05, np.nan],
         [np.nan, np.nan, np.nan, np.nan], [np.nan, .1, np.nan, np.nan]]
    counts, tested, distal, cis_p = distal_counts(p, [0, 2, -1, -1])
    np.testing.assert_equal(counts, [1, np.nan, np.nan, 0])
    np.testing.assert_equal(tested, [3, 1, 0, 1])
    np.testing.assert_equal(distal, [2, 0, 0, 1])
    np.testing.assert_equal(cis_p, [0, .05, np.nan, np.nan])


@pytest.mark.parametrize("p,col", [([[1.01]], [0]), ([[-.1]], [0]), ([[np.inf]], [0]),
                                    ([[0]], [1]), ([[0]], [-2])])
def test_corrupt_probabilities_or_mappings_fail(p, col):
    with pytest.raises(ValueError):
        distal_counts(p, col)


def test_gene_axis_excludes_symbol_collisions():
    obs = pd.DataFrame({"target": ["ENSG1", "ENSG3"], "symbol": ["A", "C"]})
    np.testing.assert_equal(map_columns(obs, ["ENSG1", "ENSG2"], ["A", "B"]), [0, -1])
    np.testing.assert_equal(map_columns(obs, ["ENSG1", "ENSG2"], ["A_old", "B"]), [0, -1])
    with pytest.raises(ValueError):
        map_columns(obs, ["ENSG1", "ENSG2"], ["A", "C"])
    with pytest.raises(ValueError):
        map_columns(obs, ["ENSG1", "ENSG2"], ["A", "A"])


def test_published_pair_inventory():
    raw = (RESULTS / "donor_rows.parquet").read_bytes()
    src = json.loads((RESULTS / "source.json").read_text())
    rows = pd.read_parquet(RESULTS / "donor_rows.parquet")
    assert hashlib.sha256(raw).hexdigest() == src["parquet_sha256"]
    assert (src["etag"], src["source_bytes"]) == (ETAG, SIZE)
    assert set(rows.pair) == set(PAIRS) and set(rows.state) == set(STATES)
    assert src["upstream_checked_target_states"] == 4880 and src["upstream_rule_exceptions"] == 0
    assert rows.groupby("target").size().eq(18).all()
    assert not rows.duplicated(["pair", "target", "state"]).any()
    assert src["invariant_obs_across_pairs"] == dict.fromkeys(
        ["n_downstream", "ontarget_effect_size", "target_baseMean", "n_cells_target"], True)
    assert rows.cis.isna().all() and rows.expr.isna().all()
    measured = rows["status"].eq("measured")
    np.testing.assert_array_equal(rows["count"].notna(), measured)
    assert (rows.loc[measured, "n_finite_distal"] > 0).all()
    assert (rows.loc[measured, "count"] >= 0).all()
    assert (rows.loc[measured, "count"] <= rows.loc[measured, "n_finite_distal"]).all()
    assert rows.loc[~rows.source_row.notna(), "n_finite_distal"].isna().all()
    finite_cis = rows.cis_padj.notna().astype("Int64")
    actual = rows.source_row.notna()
    np.testing.assert_array_equal(rows.loc[actual, "n_finite"] - finite_cis[actual],
                                  rows.loc[actual, "n_finite_distal"])


def test_independently_checked_source_rows():
    src = json.loads((RESULTS / "source.json").read_text())
    audit = pd.DataFrame(src["checked_rows"])
    all_rows = pd.read_parquet(RESULTS / "donor_rows.parquet")
    rows = all_rows.loc[all_rows.source_row.notna()]
    for pair in PAIRS:
        obs = rows.loc[rows.pair == pair].reset_index(drop=True)
        expect = obs.loc[audit_sample(obs, pair)]
        got = audit[audit.pair == pair]
        assert len(got) == len(expect) == 36
        assert set(zip(expect.state, expect.target)) == set(zip(got.state, got.target))
    merged = audit.merge(rows, on=["pair", "state", "target", "source_row"],
                         suffixes=("_direct", ""), validate="one_to_one")
    np.testing.assert_array_equal(merged.tested_distal, merged.n_finite_distal)
    np.testing.assert_allclose(merged.distal_count, merged["count"].astype(float), equal_nan=True)
    np.testing.assert_allclose(merged.cis_padj_direct, merged.cis_padj, equal_nan=True)
    assert (merged["distal_count"] != merged["obs_n_downstream"]).any()


def test_inherited_annotations_against_pooled_archive():
    fields = ["n_downstream", "n_total_de_genes", "ontarget_effect_size", "target_baseMean", "n_cells_target"]
    main = RESULTS.parents[1] / "primary/results/transfer_phenotypes.parquet"
    pooled = pd.read_parquet(main, columns=["target_contrast", "culture_condition", *fields])
    rows = pd.read_parquet(RESULTS / "donor_rows.parquet")
    part = rows[rows.pair.eq("AB") & rows.source_row.notna()]
    matched = part.merge(pooled, left_on=["target", "state"], right_on=["target_contrast", "culture_condition"],
                         validate="one_to_one")
    assert len(matched) == 2300
    for field in fields:
        np.testing.assert_allclose(matched["published_" + field], matched[field], rtol=1e-12,
                                   atol=1e-12, equal_nan=True)
