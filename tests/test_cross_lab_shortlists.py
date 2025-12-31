from io import BytesIO
from zipfile import ZipFile

import pandas as pd
import pyarrow.parquet as pq
import pytest

from analyses.cross_lab_shortlists import audit


def test_frozen_overlap_and_unavailable_counts():
    flags, symbols = audit.source_lists()
    result = pd.read_csv(audit.HERE / "results/shortlist_coverage.tsv", sep="\t").set_index("method")
    assert flags.index.is_unique and symbols.notna().all() and symbols.is_unique
    assert result.index.tolist() == audit.METHODS
    assert (result.source_targets == 4399).all()
    assert (result.source_selected == 440).all()
    assert result[["external_eligible", "selected_eligible", "selected_missing", "mean_log1p_distal_genes"]].isna().all().all()

    selected = {method: set() for method in audit.METHODS}
    for row in pq.read_table(audit.SELECTIONS, columns=["target", "held_state", "method", "selected"]).to_pylist():
        if row["held_state"] == "Stim48hr" and row["selected"]:
            selected[row["method"]].add(row["target"])
    overlap = pd.read_csv(audit.HERE / "results/shortlist_overlap.tsv", sep="\t", index_col=0)
    for left in selected:
        for right in selected:
            assert overlap.loc[left, right] == len(selected[left] & selected[right])
    assert overlap.loc["ridge", "calibrated_hgb"] == 321


def test_missing_hit_table_is_distinct_from_eQTL_subset():
    inventory = pd.read_csv(audit.HERE / "results/supplement_inventory.tsv", sep="\t")
    assert set(inventory.table.dropna()) == {f"S{i}" for i in range(1, 17)} - {"S9", "S13"}
    assert inventory.set_index("file").loc["media-13.xlsx", "table"] == "S14"
    study = pd.read_csv(audit.HERE / "results/external_inventory.tsv", sep="\t").set_index("measure").value
    assert (study.qc_passing_tested_perturbations, study.s14_selected_pairs, study.s14_distinct_perturbations) == (7300, 51, 20)
    assert pd.isna(study.verified_common_targets)


def test_reject_changed_archive():
    stream = BytesIO()
    with ZipFile(stream, "w") as archive:
        archive.writestr("media-13.xlsx", b"unknown workbook")
    with pytest.raises(ValueError, match="archive has changed"):
        audit.verify_archive(stream)
