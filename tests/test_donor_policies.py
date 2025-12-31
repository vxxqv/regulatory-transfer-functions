import json

import numpy as np
import pandas as pd
import pytest

from analyses.donor_validation import policies


def source_rows(counts, pair="AB", covariates=False):
    records = []
    for target, by_state in counts.items():
        for state, value in zip(policies.STATES, by_state):
            row = dict(pair=pair, target=target, state=state, count=value)
            if covariates:
                row.update(cis=-0.7, expr=2.)
            records.append(row)
    return pd.DataFrame(records)


def by_cell(lists, held="Stim48hr", pair="AB"):
    return lists.loc[(lists.source_pair == pair) & (lists.held_state == held)].set_index("target")


def test_source_only_budget_ties_and_missing_values(tmp_path):
    counts = {f"T{i:02}": [0, 0, 4] if i < 3 else [i, i + 2, 1] for i in range(11)}
    counts["T02"][2] = np.nan
    counts["partial"] = [0, np.nan, 0]
    counts["fractional"] = [0.5, 0, 0]
    counts["untested"] = [-1, 0, 0]
    rows = source_rows(counts)
    directory = tmp_path / "frozen"
    lists, audit = policies.write_locked_lists(rows, directory)
    cell = by_cell(lists)
    assert len(cell) == 11
    assert cell.budget.eq(2).all()
    assert cell.prior_zeros.loc["T02"] == 2
    np.testing.assert_allclose(cell.weight_zero_history, [2 / 3] * 3 + [0] * 8)
    assert list(cell.index[cell.weight_raw.eq(1)]) == ["T00", "T01"]
    assert cell.weight_uniform.eq(2 / 11).all()
    np.testing.assert_allclose(cell.raw_midpercentile.iloc[:3], 3 / 22)
    assert cell.direct_probability.isna().all() and cell.weight_direct.isna().all()
    record = by_cell_audit(audit)
    assert record.zero_history_cutoff == 2
    assert record.zero_history_ties == record.raw_ties == 3
    assert record.direct_status == "unavailable"
    assert "missing_source_control_expression" in record.direct_reason
    assert len(audit) == 18

    saved = pd.read_parquet(directory / "lists.parquet")
    csv_audit = pd.read_csv(directory / "source_list_audit.csv")
    for row in csv_audit.itertuples():
        group = saved[(saved.source_pair == row.source_pair) & (saved.held_state == row.held_state)]
        assert policies.source_list_digest(group, row.source_pair, row.held_state) == row.list_sha256
    with pytest.raises(FileExistsError):
        policies.write_locked_lists(rows, directory)


def by_cell_audit(audit, held="Stim48hr", pair="AB"):
    return audit.loc[(audit.source_pair == pair) & (audit.held_state == held)].iloc[0]


def test_exact_rank_ties_and_destination_invariance():
    counts = {"B": [1, 0, 77], "A": [0, 1, 91], **{str(i): [5, 5, 5] for i in range(8)}}
    rows = source_rows(counts)
    lists, records = policies.build_lists(rows)
    cell = by_cell(lists)
    assert cell.raw_midpercentile["A"] == cell.raw_midpercentile["B"]
    assert cell.weight_raw["A"] == 1 and cell.weight_raw["B"] == 0
    assert cell.weight_zero_history["A"] == cell.weight_zero_history["B"] == 0.5
    changed = rows.sample(frac=1, random_state=12).copy()
    changed.loc[changed.state.eq("Stim48hr"), "count"] = np.nan
    other_pair = source_rows({"A": [0, 0, 0], "B": [99, 1, 2], "external": [0, 0, 0]}, "CD")
    changed = pd.concat([changed, other_pair])
    latter_lists, latter_records = policies.build_lists(changed)
    pd.testing.assert_frame_equal(cell, by_cell(latter_lists))
    assert by_cell_audit(records).list_sha256 == by_cell_audit(latter_records).list_sha256


def test_direct_folds_holdout_and_fractional_capacity():
    rng = np.random.default_rng(922)
    counts = {f"gene{i:03}": rng.integers(0, 4, 3) for i in range(120)}
    counts["gene099"] = [0, 1, np.nan]
    rows = source_rows(counts, covariates=True)
    rows["cis"] = rng.normal(-0.8, 0.2, len(rows))
    rows["expr"] = rng.uniform(0., 10., len(rows))
    lists, audit = policies.build_lists(rows)
    cell = by_cell(lists)
    record = by_cell_audit(audit)
    assert record.direct_status == "available"
    assert cell.direct_probability.between(0, 1, inclusive="neither").all()
    fold_audit = json.loads(record.direct_folds)
    for fold, group in cell.groupby("fold"):
        expected_credit = 12 * len(group) / len(cell)
        np.testing.assert_allclose(group.weight_direct.sum(), expected_credit)
        training_ids = set(cell.index) - set(group.index) - {"gene099"}
        fit = fold_audit[str(fold)]
        assert fit["training_targets"] == len(training_ids)
        assert fit["training_events"] == int(rows.loc[rows.target.isin(training_ids), "count"].eq(0).sum())
    focal = "gene105"
    same_fold = cell.fold.eq(cell.fold[focal])
    changed = rows.copy()
    is_held = changed.target.eq(focal) & changed.state.eq("Stim48hr")
    changed.loc[is_held, ["count", "cis", "expr"]] = [200, 75, 999]
    changed_out, _ = policies.build_lists(changed.sample(frac=1, random_state=213))
    changed_cell = by_cell(changed_out)
    np.testing.assert_allclose(cell.loc[same_fold, ["direct_probability", "weight_direct"]],
                               changed_cell.loc[same_fold, ["direct_probability", "weight_direct"]], rtol=0, atol=0)


def test_logistic_minimum_training_and_cell_covariate_gates():
    rows = source_rows({str(i): [0, 2, 3] for i in range(18)}, covariates=True)
    lists, audit = policies.build_lists(rows)
    assert by_cell_audit(audit).direct_reason == "insufficient_source_training"
    assert by_cell(lists).weight_direct.isna().all()
    adequate = source_rows({str(i): [0, 2, 3] for i in range(90)}, covariates=True)
    incomplete = adequate.target.eq("0") & adequate.state.eq("Rest")
    adequate.loc[incomplete, "expr"] = np.nan
    lists, audit = policies.build_lists(adequate)
    assert by_cell_audit(audit, "Rest").direct_status == "available"
    assert by_cell_audit(audit).direct_reason == "missing_source_control_expression"
    assert by_cell(lists).weight_direct.isna().all()
    assert len(by_cell(lists)) == 90


def test_invalid_identifiers_and_duplicate_rows():
    rows = source_rows({"T": [0, 1, 2]})
    with pytest.raises(ValueError, match="duplicate"):
        policies.build_lists(pd.concat([rows, rows.iloc[[0]]]))
    with pytest.raises(ValueError, match="canonical"):
        policies.build_lists(rows.assign(target=" "))
