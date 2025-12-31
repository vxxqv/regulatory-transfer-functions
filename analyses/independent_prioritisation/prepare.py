"""Lock study metadata before reconstructing external assay responses."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "results"
PROTOCOL = HERE / "protocol.json"
GUIDES = HERE / "guide_design.tsv"
FOLDS = ROOT / "analyses/external_benchmark/target_folds.tsv"
CONDITIONS = ("Control", "IFNg", "Co-culture")
NT = "(non-targeting)"


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def record(path, contents):
    data = (json.dumps(contents, indent=2, allow_nan=False) + "\n").encode()
    if path.exists() and path.read_bytes() != data:
        raise RuntimeError(f"Existing lock differs: {path}")
    path.write_bytes(data)


def file_identity(path):
    md5, sha = hashlib.md5(), hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(8 * 1024**2):
            md5.update(block)
            sha.update(block)
    cfg = json.loads(PROTOCOL.read_text())
    if (md5.hexdigest(), path.stat().st_size) != (cfg["provider_md5"], cfg["size_bytes"]):
        raise ValueError("H5AD differs from provider manifest")
    return {"md5": md5.hexdigest(), "sha256": sha.hexdigest(), "bytes": path.stat().st_size}


def strings(group, key):
    item = group[key]
    if isinstance(item, h5py.Group):
        categories = item["categories"].asstr()[:]
        codes = item["codes"][:]
        return np.where(codes >= 0, categories[np.maximum(0, codes)], "")
    cat = group.get("__categories")
    if cat is not None and key in cat:
        categories = cat[key].asstr()[:]
        codes = item[:]
        return np.where(codes >= 0, categories[np.maximum(0, codes)], "")
    return item.asstr()[:]


def assignments(h, design):
    obs = h["obs"]
    guide_key = next((k for k in ("guide_id", "sgRNAs") if k in obs), None)
    if guide_key is None:
        raise ValueError("Observed guide assignments missing")
    guides = strings(obs, guide_key)
    original_states = strings(obs, "perturbation_2")
    norm = {"control": "Control", "ifng": "IFNg", "ifnγ": "IFNg",
            "ifn-γ": "IFNg", "co-culture": "Co-culture", "coculture": "Co-culture"}
    states = pd.Series(original_states).str.strip().str.lower().map(norm)
    if set(states.dropna().unique()) != set(CONDITIONS) or states.isna().any():
        raise ValueError(f"Unrecognised study conditions {set(original_states)}")
    labels = pd.Series(guides, dtype="string").fillna("").str.strip()
    types = labels.map(design["category"])
    types = types.fillna(pd.Series(np.where(
        labels.str.contains("[;,|]"), "multiple_guides",
        np.where(labels.str.lower().isin(["", "nan", "na", "unassigned", "none"]), "unassigned", "unrecognised")
    )))
    target = labels.map(design["target"]).fillna("")
    return pd.DataFrame({"state": states, "guide": labels, "assignment": types, "target": target})


def genes_in(h):
    var = h["var"]
    index = var.attrs.get("_index", "_index")
    if isinstance(index, bytes):
        index = index.decode()
    return strings(var, index)


def metadata(path):
    OUT.mkdir(exist_ok=True)
    identity = file_identity(path)
    design = pd.read_csv(GUIDES, sep="\t", keep_default_na=False).set_index("guide", verify_integrity=True)
    with h5py.File(path, "r") as h:
        cells = assignments(h, design)
        genes = genes_in(h)
        shape = h["X"].attrs.get("shape", h["X"].attrs.get("h5sparse_shape"))
        kind = h["X"].attrs.get("encoding-type", h["X"].attrs.get("h5sparse_format"))
        if isinstance(kind, bytes):
            kind = kind.decode()
        if shape is None:
            raise ValueError("Shape metadata is unavailable")
        if tuple(shape) != (len(cells), len(genes)) or kind not in {"csr_matrix", "csc_matrix","csr","csc"}:
            raise ValueError(f"Incompatible H5AD sparse schema {shape} {kind}")
    listed = sorted(set(design.loc[design.category.eq("target"), "target"]))
    folds = pd.read_csv(FOLDS, sep="\t").set_index("target_gene", verify_integrity=True)
    cfg = json.loads(PROTOCOL.read_text())["design"]
    ctrl = cells.loc[cells.assignment.eq("non_targeting")].groupby("state").size()
    sizes = cells.loc[cells.assignment.eq("target")].groupby(["target", "state"]).guide.agg(
        cell_count="size", guide_count="nunique")
    frame = sizes.reindex(pd.MultiIndex.from_product([listed, CONDITIONS], names=["target", "state"]), fill_value=0)
    frame = frame.reset_index()
    counts = pd.Series(genes).value_counts()
    frame["gene_entries"] = frame.target.map(counts).fillna(0).astype(int)
    frame["cd4_mapped"] = frame.target.isin(folds.index)
    frame["control_cells"] = frame.state.map(ctrl).fillna(0).astype(int)
    frame["eligible_row"] = ((frame.cell_count >= cfg["min_cells_per_target_condition"])
                             & frame.gene_entries.eq(1) & frame.control_cells.ge(cfg["min_control_cells_per_condition"]))
    frame["eligible_native"] = frame.groupby("target").eligible_row.transform("all")
    frame["eligible_mapped"] = frame.eligible_native & frame.cd4_mapped
    frame["reason"] = np.select([frame.gene_entries.ne(1), frame.control_cells.lt(cfg["min_control_cells_per_condition"]),
                                 frame.cell_count.lt(cfg["min_cells_per_target_condition"]), ~frame.eligible_native],
                                ["missing_or_ambiguous_cis_gene", "insufficient_non_targeting_controls",
                                 "fewer_than_50_cells", "incomplete_target"], default="eligible_native")
    cells.groupby(["state","assignment"]).size().rename("cells").reset_index().to_csv(
        OUT/"cell_assignments.csv",index=False,lineterminator="\n")
    frame.to_csv(OUT/"target_condition_inventory.tsv", index=False, sep="\t", lineterminator="\n")
    native = sorted(frame.loc[frame.eligible_native, "target"].unique())
    mapped = sorted(frame.loc[frame.eligible_mapped, "target"].unique())
    ok = len(counts) >= cfg["min_unique_measured_genes"] and cells.assignment.eq("unrecognised").sum() == 0
    lock = {**identity, "protocol_sha256": digest(PROTOCOL), "design_sha256": digest(GUIDES),
            "cd4_inventory_sha256": digest(FOLDS), "mapping_sha256": digest(OUT/"target_condition_inventory.tsv"),
            "study": "SCP1064", "matrix_shape": [int(x) for x in shape], "matrix_format": kind,
            "control_cells": {str(k): int(v) for k, v in ctrl.items()}, "designed_targets": len(listed),
            "mapped_native_targets": int(frame.loc[frame.cd4_mapped,"target"].nunique()),
            "complete_native_targets": len(native), "complete_mapped_targets": len(mapped),
            "native_gate": bool(ok and len(native) >= 100), "mapped_gate": bool(ok and len(mapped) >= 100),
            "expression_accessed": False}
    record(OUT/"metadata_lock.json", lock)
    print(json.dumps(lock))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("h5ad", type=Path)
    metadata(p.parse_args().h5ad)
