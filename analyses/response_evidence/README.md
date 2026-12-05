# Evidence and availability

This revision preserves the historical result files and reports changes in data availability separately from scientific outcomes. No new perturbation effects were inspected during the metadata refresh. No historical model was refitted.

## Independent data refresh

The existing screen contains 75 entries and remains unchanged. The update checked six release or context records, not six independent studies: the KOLF full object and a provider chromatin subset, plus the four contexts in the new Arc PIE release. The two Nadig contexts constitute one source study. K562 and RPE1 remain previously inspected. A public file becoming easier to read does not make previously inspected cells independent.

The official PIE release changed availability for HepG2 and Jurkat. Its complete DE objects are small enough for the acquisition budget and have provider SHA256 checksums. The HepG2 object was verified in full before reading only target names, gene identifiers and cell counts. It contains 130 exact CD4-mapped targets meeting 50 cells and 500 genes; 12 have at least 200 cells. These counts establish a metadata denominator, not prediction performance.

The release uses Mann-Whitney testing and CP10k processing. It does not supply the log-expression variances needed to reproduce the frozen Welch-based response definition. Consequently, it cannot supply the original confirmation endpoint. Acquisition stopped when that incompatibility was established. Jurkat remains an incomplete, unverified object and was not opened. No effect, expression mean, P-value or adjusted P-value column was read. A harmonised analysis would require a separate prospective protocol and must not be labelled completion of the original confirmation.

`results/metadata_verification.json` records integrity, projected columns and the exact stop. The original metadata-opening rules remain preserved; the final processing gate takes precedence. `refresh_metadata.py` verifies any already complete cached object and regenerates its metadata projection. It performs no further downloads after the gate failure.

KOLF's full object still exceeds the 5 GiB download ceiling. Its smaller chromatin subset is authentic but does not automatically replace the frozen full-screen selection or establish target-level coverage. It requires a separately locked scope and mapping. Neither cell-line resource replaces primary T-cell state replication or guide-by-donor evidence.

## Retained results

`results/retained_results.tsv` preserves complete rows from the listed scientific summaries, including source status, denominator, uncertainty, correction and reason fields where present. `results/source_index.tsv` gives text hashes with LF newline normalization and row counts, so Windows checkout line endings do not change verification. A blank uncertainty field means that source did not provide one; it is not a zero-width interval. `results/branch_limits.tsv` provides the interpretation boundaries across the biological branches.

`build_retained_register.py` performs an extraction, not a new analysis. It keeps original decision labels and all rows, including unavailable and underpowered outcomes. Corrected natural-genetic results are authoritative; the earlier output remains indexed as superseded. Diagnostic observations under a failed confirmation gate remain diagnostic. Their presence is not a passed confirmatory test.
