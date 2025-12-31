# Zero distal calls across guides and states

The primary CD4 study released counts for each guide after excluding the targeted gene. Of 4,399 targets in the decision cohort, 2,878 had the same pair of eligible guides in all three states. The other 1,521 lacked an eligible pair in at least one state. This validation asks whether zero counts in two conditions for one guide recur in another condition for its partner guide.

The original [guide library](https://github.com/emdann/GWT_perturbseq_analysis_2025/blob/aa5c84a973c0e1a090b0072dc5b080bf7fbbed38/metadata/suppl_tables/sgrna_library_metadata.suppl_table.csv) confirms 5,756 distinct reagents and the designed target identifiers for all 2,878 pairs. Among excluded targets, 731 had zero eligible conditions, 279 had one and 511 had two.

The difference in held-state zero rates between two source zeros and none averaged 7.73 percentage points with the partner guide (target-bootstrap 95% interval 3.66 to 12.29) and 57.83 with the same guide (52.73 to 62.73). Changing guide attenuated the contrast by 50.10 points (43.21 to 56.85). All six partner-guide point estimates were positive. Two direction-specific intervals included zero. Only 97 to 114 targets per direction had two source zeros.

Permuting complete outcome blocks among targets with similar guide cell counts and control expression gave a mean difference of 4.52 points. The observed difference exceeded this mean by 3.21 points (two-sided permutation P = 0.029). Shared donors, assay design and controls limit independence. Differential guide efficacy and unmeasured assay properties can contribute to the observed attenuation. The released counts cannot separate those contributions.

Run `python -m analyses.paired_guide_validation.run` from the repository root. The [protocol](protocol.md) and [identifier mapping](identifiers.md) specify cohort construction. The [inventory](results/inventory.csv), [held-state rates](results/rates.csv), [paired intervals](results/contrasts.csv) and [matched test](results/matched_test.csv) retain all directions and exclusions. The complete two-guide count panel and matching strata are in `results/guide_counts.parquet`.
