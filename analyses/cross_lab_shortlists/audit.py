"""Verify the source shortlists and the Moonen preprint supplement inventory."""

import argparse
import hashlib
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SELECTIONS = ROOT / "analyses/score_benchmark/results/all_target_selections.parquet"
MAPPING = ROOT / "analyses/primary/results/transfer_phenotypes.parquet"
METHODS = ["raw", "state", "efficacy", "ridge", "historical_hgb", "calibrated_hgb"]
SELECTION_HASH = "41b738eac45567eb937baadea00aca4863921d210276dbb1daf64fe5f0b007f2"
MAPPING_HASH = "4327ea47df56278e92a60c8e4a26c41f5ff2d8f4e4786108e23e8998d0f97b3f"
MEMBERSHIP_HASH = "964965eca2e716d795e868e78807c456fd5c83770b8ba0272bd396b07d9555f0"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def source_lists():
    for path, sha in [(SELECTIONS, SELECTION_HASH), (MAPPING, MAPPING_HASH)]:
        if digest(path.read_bytes()) != sha:
            raise ValueError(f"Source hash mismatch: {path.name}")
    columns = ["target", "held_state", "method", "selected"]
    frame = pd.read_parquet(SELECTIONS, columns=columns)
    held = frame.loc[frame.held_state.eq("Stim48hr")].sort_values(["target", "method"])
    if digest(held.to_csv(index=False, lineterminator="\n").encode()) != MEMBERSHIP_HASH:
        raise ValueError("Frozen memberships differ")
    flags = held.pivot(index="target", columns="method", values="selected")[METHODS]
    if flags.shape != (4399, 6) or flags.isna().any().any() or not flags.sum().eq(440).all():
        raise ValueError("Incomplete source selections")

    mapping = pd.read_parquet(MAPPING, columns=["target_contrast", "target_contrast_gene_name"])
    mapping = mapping.dropna().drop_duplicates()
    unique = ~mapping.target_contrast.duplicated(False) & ~mapping.target_contrast_gene_name.duplicated(False)
    symbol = mapping.loc[unique].set_index("target_contrast").target_contrast_gene_name.reindex(flags.index)
    return flags, symbol


def coverage(flags, symbol):
    out = pd.DataFrame({"source_targets": len(flags), "source_selected": flags.sum().astype(int),
                        "source_selected_with_unique_symbol": flags.loc[symbol.notna()].sum().astype(int)})
    for label in ("external_eligible", "selected_eligible", "selected_missing", "mean_log1p_distal_genes"):
        out[label] = pd.NA
    out["endpoint_status"] = "untestable_missing_hits_and_tested_target_ids"
    return out.rename_axis("method").reset_index()


def verify_archive(archive):
    import openpyxl

    inventory = pd.read_csv(HERE / "results/supplement_inventory.tsv", sep="\t")
    with ZipFile(archive) as package:
        names = {n for n in package.namelist() if n.lower().endswith((".xlsx", ".pdf"))}
        if names != set(inventory.file):
            raise ValueError("Supplement archive has changed")
        for item in inventory.itertuples(index=False):
            data = package.read(item.file)
            if len(data) != item.bytes or digest(data) != item.sha256:
                raise ValueError(f"Archived file differs: {item.file}")
            if item.file.endswith(".xlsx"):
                book = openpyxl.load_workbook(BytesIO(data), read_only=True)
                try:
                    title = book.worksheets[0]["A1"].value
                    if title != item.title:
                        raise ValueError(f"Worksheet title differs: {item.file}")
                finally:
                    book.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Downloaded Europe PMC supplement ZIP")
    parser.add_argument("--output-dir", type=Path, default=HERE / "results")
    args = parser.parse_args()
    if args.archive:
        verify_archive(args.archive)
    flags, symbols = source_lists()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    coverage(flags, symbols).to_csv(args.output_dir / "shortlist_coverage.tsv", sep="\t", index=False,
                                    na_rep="NA", lineterminator="\n")
    counts = flags.astype(int)
    (counts.T @ counts).to_csv(args.output_dir / "shortlist_overlap.tsv", sep="\t", lineterminator="\n")


if __name__ == "__main__":
    main()
