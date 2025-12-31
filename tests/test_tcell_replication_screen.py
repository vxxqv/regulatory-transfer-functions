import csv
import re
from collections import Counter
from pathlib import Path


HERE = Path(__file__).resolve().parents[1] / "analyses" / "tcell_replication_screen"


def table(name):
    with (HERE / name).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def test_query_denominators_and_complete_triage():
    queries = table("queries.tsv")
    hits = table("discovery.tsv")
    triage = table("triage.tsv")
    assert {row["provider"] for row in queries} == {"gds", "pubmed", "epmc"}
    assert len(queries) == 4
    for query in queries:
        ranks = [int(r["rank"]) for r in hits if r["query"] == query["query"]]
        assert len(ranks) == min(10, int(query["total_hits"])) == int(query["retrieved"])
        assert ranks == list(range(1, len(ranks) + 1))
    assert (len(hits), len(triage)) == (37, 35)
    assert len({r["record"] for r in triage}) == len(triage)
    assert {r["record"] for r in hits} == {r["record"] for r in triage}
    assert len({r["study"] for r in triage}) == 24


def test_design_decisions_and_aliases():
    triage = table("triage.tsv")
    details = table("study_designs.tsv")
    studies = {row["study"] for row in details}
    assert len(studies) == len(details) == 8
    assert studies == {r["study"] for r in triage if r["disposition"] == "detailed"}
    assert all(r["first_decisive_failure"] for r in details)
    assert all(r["complete_matched_targets_enumerated"] == "unknown" for r in details)
    assert all(re.fullmatch(r"10\.\d+/.+", r["doi"]) for r in details)
    assert all(r["primary_source"].startswith("https://") and r["supporting_source"].startswith("https://") for r in details)
    key = {r["record"]: (r["study"], r["disposition"]) for r in triage}
    assert key["MED:39416200"] == key["GSE296620"] == key["MED:40968290"]
    assert key["MED:42664972"] == key["GSE314342"] == ("Zhu", "source")
    assert key["MED:42779863"] == ("Han", "source_reuse")
    assert Counter(r["disposition"] for r in triage)["detailed"] == 16


def test_nearest_designs_keep_separate_denominators():
    details = {row["study"]: row for row in table("study_designs.tsv")}
    for study, design in {
        "Moonen": (7664, 3, 1),
        "Gate": (140, 9, 1),
        "CAR time course": (1, 3, 5),
    }.items():
        row = details[study]
        values = [row["designed_gene_targets_in_rna_arm"], row["independent_donors_in_rna_arm"], row["rna_sampling_conditions"]]
        assert tuple(map(int, values)) == design
    assert details["CAR time course"]["data_accession"] == "GSE266618"
    assert details["Gate"]["data_accession"] == "not_verified"
