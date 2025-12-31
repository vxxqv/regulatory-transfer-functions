"""Recover distal detection counts from the six published donor-pair fits."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from itertools import combinations, product
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
URL = "https://genome-scale-tcell-perturb-seq.s3.amazonaws.com/marson2025_data/GWCD4i.DE_stats.by_donors.h5mu"
ETAG = "1f405d8c2d202c6e845c1d11e59f2e47-2011"
SIZE = 16_866_278_447
IDS = dict(zip("ABCD", ["CE0006864", "CE0008162", "CE0008678", "CE0010866"]))
PAIRS = {"".join(pair): "_".join(IDS[k] for k in pair) for pair in combinations(IDS, 2)}
STATES = ["Rest", "Stim8hr", "Stim48hr"]
UPSTREAM = "https://github.com/emdann/GWT_perturbseq_analysis_2025/blob/aa5c84a973c0e1a090b0072dc5b080bf7fbbed38/"
OBS = ["target_contrast", "target_contrast_gene_name", "culture_condition", "target_condition",
       "n_downstream", "n_total_de_genes", "ontarget_significant", "ontarget_effect_size",
       "target_baseMean", "n_cells_target", "n_guides", "low_target_gex", "neighboring_gene_KD",
       "distal_offtarget_flag", "single_guide_estimate"]
CUTOFF = 0.10
SAMPLE_PER_STATE = 12
CHUNK_ROWS = 96
THREADS = 8
THREAD_LOCAL = threading.local()


def digest(value):
    return hashlib.sha256(value).hexdigest()


def session():
    if not hasattr(THREAD_LOCAL, "http"):
        client = requests.Session()
        retry = Retry(total=3, backoff_factor=.35, status_forcelist=[429, 500, 502, 503, 504])
        client.mount("https://", HTTPAdapter(max_retries=retry))
        THREAD_LOCAL.http = client
    return THREAD_LOCAL.http


def read_range(begin, end):
    if not 0 <= begin < end <= SIZE:
        raise ValueError("Invalid range")
    with session().get(URL, headers={"If-Match": '"' + ETAG + '"', "Range": f"bytes={begin}-{end-1}"},
                       stream=True, timeout=(12, 75)) as response:
        if (response.status_code != 206 or response.headers.get("ETag", "").strip('"') != ETAG
                or response.headers.get("Content-Range") != f"bytes {begin}-{end-1}/{SIZE}"):
            raise OSError(f"Source changed or byte range refused (HTTP {response.status_code})")
        data = response.content
    if len(data) != end - begin:
        raise OSError("Incomplete range")
    return data


class RemoteHDF(io.RawIOBase):
    """Bounded file interface for structural reads and independent row checks."""

    def __init__(self):
        self.position = 0
        self.bytes_read = 0
        self.block_size = 131072

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = (0, self.position, SIZE)[whence] + offset
        return self.position

    def fetch(self, start, stop):
        if self.bytes_read + stop - start > 180 * 1024**2:
            raise ValueError("Metadata and verification budget exceeded")
        data = read_range(start, stop)
        self.bytes_read += len(data)
        return data

    @lru_cache(maxsize=480)
    def block(self, number):
        start = number * self.block_size
        return self.fetch(start, min(start + self.block_size, SIZE))

    def readinto(self, buffer):
        n = min(len(buffer), SIZE - self.position)
        begin = self.position
        if n >= 65536:
            buffer[:n] = self.fetch(begin, begin+n)
            self.position += n
            return n
        while self.position < begin + n:
            number, offset = divmod(self.position, self.block_size)
            data = self.block(number)
            width = min(begin + n - self.position, len(data) - offset)
            buffer[self.position-begin:self.position-begin+width] = data[offset:offset+width]
            self.position += width
        return n


def column(node):
    if isinstance(node, h5py.Group):
        if node.attrs["encoding-type"] != "categorical":
            raise ValueError(f"Unsupported column {node.name}")
        return pd.Categorical.from_codes(node["codes"][:], column(node["categories"]))
    return node.asstr()[:] if node.dtype.kind in "SO" else node[:]


def cached_chunk(cache, key, span):
    """Cache only adjusted-P slices from the pinned object; verify bytes on reuse."""
    path = cache / (key + ".bin")
    check = path.with_suffix(".sha256")
    n = span[1] - span[0]
    if path.is_file() and check.is_file() and path.stat().st_size == n:
        data = path.read_bytes()
        if digest(data) == check.read_text(encoding="ascii").strip():
            return data
    data = read_range(*span)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.part")
    temp.write_bytes(data)
    temp.replace(path)
    check.write_text(digest(data), encoding="ascii")
    return data


def map_columns(obs, ids, symbols):
    if pd.Index(ids).has_duplicates or pd.Index(symbols).has_duplicates:
        raise ValueError("Ambiguous measured gene IDs or symbols")
    if not pd.Index(ids).astype(str).str.fullmatch(r"ENSG[0-9]+").all():
        raise ValueError("Unrecognised or transcript-level assay identifiers")
    by_id = pd.Index(ids).get_indexer(obs["target"])
    by_name = pd.Index(symbols).get_indexer(obs["symbol"])
    if np.any((by_name >= 0) & (by_name != by_id)):
        raise ValueError("Conflicting target ID and gene symbol")
    return by_id


def distal_counts(padj, columns):
    p = np.asarray(padj, dtype=float)
    columns = np.asarray(columns, dtype=int)
    if (p.ndim != 2 or p.shape[0] != len(columns) or np.any(columns < -1)
            or np.any(columns >= p.shape[1])):
        raise ValueError("Invalid matrix or target columns")
    finite = np.isfinite(p)
    if np.isinf(p).any() or np.any(finite & ((p < 0) | (p > 1))):
        raise ValueError("Invalid adjusted probability")
    hit = p < CUTOFF
    row = np.flatnonzero(columns >= 0)
    cis_p = np.full(len(p), np.nan)
    cis_p[row] = p[row, columns[row]]
    tested = finite.sum(axis=1)
    n_distal = tested - np.isfinite(cis_p)
    count = (hit.sum(axis=1) - (cis_p < CUTOFF)).astype(float)
    count[n_distal == 0] = np.nan
    return count, tested, n_distal, cis_p


def audit_sample(rows, pair):
    sample = []
    for state in STATES:
        possible = rows.index[rows["state"] == state]
        ordered = sorted(possible, key=lambda i: digest(f"{pair}|{rows.at[i,'target']}|{state}".encode()))
        sample.extend(ordered[:SAMPLE_PER_STATE])
    return sample


def audit_endpoint(dset, rows, ids, sample):
    checked = []
    for index in sample:
        r = rows.loc[index]
        # An independent HDF5 slice and explicit ID exclusion, without integer-axis subtraction.
        vector = dset[int(r.source_row), :]
        distal = np.isfinite(vector) & (ids != r.target)
        n = int(distal.sum())
        count = int(np.sum(vector[distal] < CUTOFF)) if n else None
        derived = None if pd.isna(r["count"]) else int(r["count"])
        cis = vector[ids == r.target]
        cis_p = float(cis[0]) if len(cis) and np.isfinite(cis[0]) else None
        stored_p = None if pd.isna(r.cis_padj) else float(r.cis_padj)
        if count != derived or n != r.n_finite_distal or cis_p != stored_p:
            raise ValueError("Independent source row check failed")
        checked.append({"pair": r.pair, "state": r.state, "target": r.target,
                        "source_row": int(r.source_row), "tested_distal": n, "cis_padj": cis_p,
                        "distal_count": count, "obs_n_downstream": int(r.published_n_downstream)})
    return checked


def extract_pair(group, pair, cache, executor):
    obs = group["obs"]
    original = pd.DataFrame({name: column(obs[name]) for name in OBS})
    keys = {"target_contrast": "target", "target_contrast_gene_name": "symbol",
            "culture_condition": "state", "target_condition": "source_key"}
    rows = original.rename(columns={c: keys.get(c, "published_" + c) for c in original})
    for col in keys.values():
        rows[col] = rows[col].astype("string")
    # Stop on a schema change instead of treating a control or ambiguous ID as a gene target.
    if not rows.target.str.fullmatch(r"ENSG[0-9]+").fillna(False).all():
        raise ValueError("A target ID needs control or ambiguity review")
    if rows.duplicated(["target", "state"]).any() or not rows.state.isin(STATES).all():
        raise ValueError("Duplicate target/condition or unknown condition")
    if not np.array_equal(rows.source_key, rows.target + "_" + rows.state):
        raise ValueError("Observation identifier mismatch")
    rows["source_row"] = np.arange(len(rows))
    rows["modality"] = group.name.split("/")[-1]
    rows["pair"] = pair
    genes = np.asarray(column(group["var"]["gene_ids"]))
    gene_symbols = np.asarray(column(group["var"]["gene_name"]))
    columns = map_columns(rows, genes, gene_symbols)
    matrix = group["layers"]["adj_p_value"]
    if (matrix.shape != (len(rows), len(genes)) or matrix.dtype.str != "<f8"
            or matrix.chunks is not None or matrix.compression is not None):
        raise ValueError("Expected contiguous little-endian float64 adjusted P values")
    offset = matrix.id.get_offset()
    row_bytes = len(genes) * matrix.dtype.itemsize
    blocks = [(i, min(i+CHUNK_ROWS, len(rows))) for i in range(0, len(rows), CHUNK_ROWS)]

    def count_block(span):
        start, end = span
        key = f"{pair}_{start:05d}_{end:05d}"
        data = cached_chunk(cache, key, (offset + start*row_bytes, offset + end*row_bytes))
        slab = np.frombuffer(data, dtype=matrix_type).reshape(end - start, len(genes))
        return distal_counts(slab, columns[start:end])

    matrix_type = matrix.dtype
    pieces = list(executor.map(count_block, blocks))
    counts, tested, distal, cis_p = [np.concatenate(part) for part in zip(*pieces)]
    rows["count"] = pd.array(counts, dtype="Int64")
    rows["n_finite"] = tested
    rows["n_finite_distal"] = distal
    rows["cis_on_axis"] = columns >= 0
    rows["cis_axis_symbol"] = pd.Series(pd.NA, index=rows.index, dtype="string")
    on_axis = columns >= 0
    rows.loc[on_axis, "cis_axis_symbol"] = gene_symbols[columns[on_axis]]
    rows["cis_padj"] = cis_p
    rows["cis"] = np.nan
    rows["expr"] = np.nan
    rows["status"] = np.where(distal > 0, "measured", "no_finite_distal_test")
    audit = audit_endpoint(matrix, rows, genes, audit_sample(rows, pair))
    return rows, audit


def run(cache, output):
    cache = Path(cache) / ETAG
    output = Path(output)
    with session().head(URL, timeout=20) as head:
        head.raise_for_status()
        if int(head.headers["Content-Length"]) != SIZE or head.headers["ETag"].strip('"') != ETAG:
            raise ValueError("Source identity changed")
    frames, checks = [], []
    with RemoteHDF() as stream, h5py.File(stream, "r") as source, ThreadPoolExecutor(THREADS) as workers:
        if set(source["mod"]) != set(PAIRS.values()):
            raise ValueError("Unexpected modalities")
        for pair, modality in PAIRS.items():
            table, audit = extract_pair(source["mod"][modality], pair, cache, workers)
            frames.append(table)
            checks.extend(audit)
        audit_bytes = stream.bytes_read

    observed = pd.concat(frames, ignore_index=True)
    names = observed[["target", "symbol"]].drop_duplicates()
    if names.target.duplicated().any() or names.symbol.duplicated().any():
        raise ValueError("Ambiguous target ID or symbol across modalities")
    names = names.sort_values("target")
    keys = pd.DataFrame(product(PAIRS, names.target, STATES), columns=["pair", "target", "state"])
    table = keys.merge(observed, on=["pair", "target", "state"], how="left", validate="one_to_one")
    table["symbol"] = table["target"].map(names.set_index("target").symbol)
    table["modality"] = table["pair"].map(PAIRS)
    table["status"] = table["status"].fillna("not_in_source_modality")
    table["source_row"] = table["source_row"].astype("Int64")
    table["n_finite"] = table["n_finite"].astype("Int64")
    table["n_finite_distal"] = table["n_finite_distal"].astype("Int64")
    table["cis_on_axis"] = table["cis_on_axis"].astype("boolean")
    for c in ["published_ontarget_significant", "published_low_target_gex",
              "published_neighboring_gene_KD", "published_distal_offtarget_flag",
              "published_single_guide_estimate"]:
        table[c] = table[c].astype("boolean")
    fields = ["n_downstream", "ontarget_effect_size", "target_baseMean", "n_cells_target"]
    invariant = {}
    for field in fields:
        groups = observed.groupby(["target", "state"])["published_" + field]
        invariant[field] = bool((groups.nunique(dropna=False) == 1).all())
    released = observed.drop_duplicates(["target", "state"])
    eligible = released.published_n_total_de_genes.gt(30) & released.published_n_cells_target.gt(50)
    aliases = released[released.cis_axis_symbol.notna() & (released.cis_axis_symbol != released.symbol)]
    aliases = aliases[["target", "symbol", "cis_axis_symbol"]].drop_duplicates().sort_values("target")
    details = []
    for (pair, state), g in table.groupby(["pair", "state"], sort=True):
        measured = g["count"].notna()
        seen = g.source_row.notna()
        mismatch = measured & (g["count"] != g.published_n_downstream)
        details.append({"pair": pair, "state": state, "source_rows": int(seen.sum()),
                        "not_in_modality": int((~seen).sum()),
                        "no_finite_distal": int((seen & ~measured).sum()),
                        "cis_absent_from_assayed_genes": int((seen & ~g.cis_on_axis).sum()),
                        "pair_matrix_count_differs_from_obs": int(mismatch.sum())})
    receipt = {
        "protocol_commit": "90cfb614a0223183545aa205318881c01a51956f",
        "url": URL, "source_bytes": SIZE, "etag": ETAG,
        "source_documentation": "https://virtualcellmodels.cziscience.com/dataset/genome-scale-tcell-perturb-seq",
        "upstream_selection_code": UPSTREAM + "src/3_DE_analysis/donor_robustness/get_donor_robustness_expanded_set.ipynb",
        "upstream_donor_model": UPSTREAM + "src/3_DE_analysis/donor_robustness/get_donor_robustness.py",
        "upstream_ascertainment": "Expanded source panel selected using pooled total DE genes >30 and targeted cells >50.",
        "upstream_checked_target_states": len(released),
        "upstream_rule_exceptions": int((~eligible).sum()),
        "upstream_state_counts": {state: int((released.state == state).sum()) for state in STATES},
        "source_selection_scope": "Targets and states represented in the published donor object, within one study.",
        "threshold": "finite stored adjusted P <0.10; exclude exact target Ensembl ID",
        "target_ids": "All released targets and assay features are unique Ensembl genes within the appropriate axes. Unique symbols were cross-checked, including absent cis features.",
        "different_symbols_for_same_stable_id": aliases.to_dict(orient="records"),
        "pairs": PAIRS, "assayed_genes_per_modality": 10273,
        "selected_adjusted_p_layer_bytes": sum(len(f) * 10273 * 8 for f in frames),
        "metadata_and_independent_check_bytes": audit_bytes,
        "rows": len(table), "observed_rows": len(observed), "targets": len(names),
        "controls_or_ambiguous_rows": 0, "conflicting_duplicates": 0,
        "invariant_obs_across_pairs": invariant,
        "published_columns": "Source obs values for audit only. Inherited fields are excluded from scoring and eligibility.",
        "cis": "Pair-specific log FC was not extracted because the secondary logistic rule already lacked control-only expression. cis_on_axis and cis_padj distinguish measured, untested and absent cis features.",
        "expr": "No pair-specific control-only baseline was available. obs/target_baseMean was inherited. The layer baseMean is a model-wide normalized mean across samples.",
        "missing": "A missing donor row or row without any finite non-cis test has a missing count. Zero requires at least one finite non-cis adjusted P.",
        "independent_check": "First 12 rows per pair/state in SHA-256 order of pair|target|state, compared with direct HDF5 per-gene masking and the reported obs count.",
        "per_pair_state": details, "checked_rows": checks,
    }
    output.mkdir(parents=True, exist_ok=True)
    pq = output / "donor_rows.parquet"
    temp = pq.with_suffix(".tmp")
    table.to_parquet(temp, index=False, compression="zstd")
    receipt["parquet_sha256"] = digest(temp.read_bytes())
    temp.replace(pq)
    pj = output / "source.json"
    temp = pj.with_suffix(".tmp")
    temp.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(pj)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / "work/donor_source")
    parser.add_argument("--output", type=Path, default=HERE / "results")
    args = parser.parse_args()
    run(args.cache, args.output)
