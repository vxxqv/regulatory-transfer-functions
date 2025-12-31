# Donor-pair shortlists

Four primary CD4 donors give three disjoint two-versus-two partitions. Each pair supplies the source measurements once in each direction. Rest, 8 hours and 48 hours each serve as the held condition. The [protocol](protocol.md) fixes eligibility, the 10% budget, the four rules and the bootstrap. It was [publicly frozen](https://github.com/vxxqv/regulatory-transfer-functions/commit/90cfb614a0223183545aa205318881c01a51956f) before pair-specific results were read.

The input is the [donor-pair release of Zhu et al.](https://virtualcellmodels.cziscience.com/dataset/genome-scale-tcell-perturb-seq). The original screen retained target-state rows with more than 30 pooled calls and more than 50 targeted cells for the expanded donor analysis. We count finite adjusted P values below 0.10 in each pair after excluding the perturbed Ensembl gene. The stored observation-level counts repeat pooled values across donor pairs. Only the pair-specific layers supply the endpoints. A missing row or a row without a finite distal test has no outcome.

## Reproduce

Run from the repository root. The derived counts are included, so the shortlist comparison does not require the original 16.9 GB object.

```text
python -m analyses.donor_validation.policies --output work/donor-check/source_lock
python -m analyses.donor_validation.evaluate --lists work/donor-check/source_lock --out work/donor-check
python -m analyses.donor_validation.figure --results work/donor-check --output work/donor-check/figure
python -m pytest -q tests/test_donor_source.py tests/test_donor_policies.py tests/test_donor_inference.py tests/test_donor_results.py
```

The selection step writes a new directory and fingerprints each cell before any comparison is made. To reconstruct the source counts, run `python -m analyses.donor_validation.extract --output work/donor-input`. The extractor reads the published adjusted-P matrices in cached byte ranges and checks selected rows by an independent gene mask. It does not fit an expression model. The source receipt records the object ETag, original code, exact ID mapping and data checks.

## Results

The primary difference was 0.38 percentage points (95% target-bootstrap interval -1.47 to 2.69). Among evaluated selections, zero history yielded 5.37% measured zeros and random selection 4.99%. All 18 comparisons passed the minimum counts. The same 828 targets had outcomes in every comparison. Full-budget differences compatible with missing outcomes ranged from -14.74 to 26.16 points. The raw-count rule differed from random by -0.52 points (-2.59 to 2.00). A donor-pair control-only expression measure was unavailable for the direct logistic model. On-target log fold changes were therefore left unextracted.

[Source coverage](results/source_coverage.csv), [source lists](results/source_lock/lists.parquet), [budgets and ties](results/source_lock/source_list_audit.csv), [zero-call yields](results/donor_yields.csv), [paired differences](results/donor_contrasts.csv), [history groups](results/donor_exposures.csv) and [target records](results/donor_evaluated.parquet) cover every eligible comparison. Full-budget bounds allocate each missing binary outcome jointly across the competing rules. Bootstrap intervals resample targets jointly across all directions at the locked allocations. The study used four people and upstream eligibility depended on their pooled results.
