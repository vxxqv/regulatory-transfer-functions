"""Retrieve the first ten study metadata records for each archived query."""

import argparse
import csv
import json
import time
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

NCBI = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
EUROPE_PMC = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
QUERIES = [
    ("Q1", "pubmed", '(CD4[tiab] OR "CD4-Positive T-Lymphocytes"[mh]) AND (Perturb-seq[tiab] OR "single-cell CRISPR"[tiab] OR CROP-seq[tiab] OR "single-cell perturbation"[tiab] OR "perturbation atlas"[tiab]) AND (human[tiab] OR Humans[mh])'),
    ("Q2", "epmc", '(TITLE_ABS:"primary T cells" OR TITLE_ABS:"primary human T cells" OR TITLE_ABS:"human T cells" OR TITLE_ABS:"primary CD4") AND (TITLE_ABS:"Perturb-seq" OR TITLE_ABS:"CROP-seq" OR TITLE_ABS:"single-cell CRISPR" OR TITLE_ABS:"single-cell perturbation") AND (TITLE_ABS:activation OR TITLE_ABS:stimulation OR TITLE_ABS:"time course" OR TITLE_ABS:differentiation)'),
    ("Q3", "gds", '("Homo sapiens"[Organism] AND (CD4 OR "primary T cells") AND ("Perturb-seq" OR "CROP-seq" OR (CRISPR AND "single-cell"))) AND gse[Entry Type]'),
    ("Q4", "epmc", '(TITLE_ABS:"CD4 T cells" OR TITLE_ABS:"CD4+ T cells" OR TITLE_ABS:"primary human T cells") AND (TITLE_ABS:"CRISPR screen" OR TITLE_ABS:"CRISPR screens" OR TITLE_ABS:"pooled CRISPR") AND (TITLE_ABS:"RNA sequencing" OR TITLE_ABS:transcriptomics OR TITLE_ABS:"single-cell" OR TITLE_ABS:"single cell")'),
]


def fetch(base, params):
    url = base + "?" + urlencode(params)
    request = Request(url, headers={"User-Agent": "RTF-methodology-study/1.0"})
    for attempt in range(3):
        try:
            with urlopen(request, timeout=30) as response:
                return json.load(response)
        except OSError:
            if attempt == 2:
                raise
            time.sleep(1 + 2 * attempt)


def query(provider, term):
    if provider == "epmc":
        result = fetch(EUROPE_PMC, {"query": term, "format": "json", "pageSize": 10, "resultType": "lite"})
        entries = result["resultList"].get("result", [])
        return result["hitCount"], [
            (item["source"] + ":" + item["id"], item.get("doi", ""), item["title"], "https://europepmc.org/article/" + item["source"] + "/" + item["id"])
            for item in entries
        ]

    search = fetch(NCBI + "/esearch.fcgi", {"db": provider, "term": term, "retmode": "json", "retmax": 10, "sort": "relevance"})["esearchresult"]
    ids = search["idlist"]
    if not ids:
        return int(search["count"]), []
    time.sleep(0.5)
    summaries = fetch(NCBI + "/esummary.fcgi", {"db": provider, "id": ",".join(ids), "retmode": "json"})["result"]
    rows = []
    for uid in ids:
        item = summaries[uid]
        if provider == "pubmed":
            doi = next((entry["value"] for entry in item.get("articleids", []) if entry["idtype"] == "doi"), "")
            rows.append(("MED:" + uid, doi, item["title"], "https://pubmed.ncbi.nlm.nih.gov/" + uid + "/"))
        else:
            accession = item["accession"]
            rows.append((accession, "", item["title"], "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=" + accession))
    return int(search["count"]), rows


def save(directory, name, fields, rows):
    with (directory / name).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(fields)
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    output_dir = parser.parse_args().output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    queries = []
    hits = []
    for qid, provider, term in QUERIES:
        count, rows = query(provider, term)
        queries.append((qid, provider, term, count, len(rows)))
        for rank, (record, doi, title, url) in enumerate(rows, 1):
            display_title = title.replace("\u2013", "-").replace("\u2014", "-")
            hits.append((qid, rank, record, doi, display_title, url))
        time.sleep(0.5)
    save(output_dir, "queries.tsv", ("query", "provider", "search", "total_hits", "retrieved"), queries)
    save(output_dir, "discovery.tsv", ("query", "rank", "record", "doi", "title", "url"), hits)


if __name__ == "__main__":
    main()
