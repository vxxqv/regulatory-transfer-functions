# Response score definitions

The primary phenotype is excess or deficient **observed distal response burden** after adjustment for perturbation strength and measurement covariates. It is not a biochemical transfer coefficient.

## Primary score

The original ten-fold model groups observations by perturbed Ensembl target. It predicts `log1p(n_downstream)` from absolute cis effect, log target expression, log target-cell count, guide count and culture state. Curated network degree is not a primary predictor. The residual is observed minus predicted log burden. Division by the observed within-state residual standard deviation gives the original standardised score. The pooled lower and upper deciles define descriptive buffered and amplified tails.

Predictions exclude the evaluated target from model fitting. Original standardisation and decile cutoffs use the complete atlas. Consequently, the historical tail labels are descriptive rankings rather than externally calibrated significance calls. Ten percent tail membership is not ten percent false-discovery control.

Curated network degree, guide and donor concordance enter the later empirical-Bayes stability sensitivity in `analyses/primary/run_transfer_stability.py`. Results from that sensitivity must not be attributed to the primary model.

## State deletion

The existing buffering extension selects targets using frozen residuals from two states and evaluates their residuals in the third. It holds the evaluation state out of **selection**. The nuisance model that produced these residuals was target-held-out, not refitted with the entire state removed. This test measures persistence across sampled conditions, not zero-shot prediction of an unseen condition.

## Signed programmes

The reference matrix retains distal coefficients with finite adjusted P values at or below 0.10 and divides them by `max(abs(cis_effect), 0.1)`. The cis coefficient is removed. Missing adjusted P values and non-significant coefficients both become zero; the sparse matrix alone cannot distinguish those cases. Non-finite coefficients are also replaced by zero during extraction.

The matrix therefore represents thresholded, cis-scaled responses, not a complete unfiltered expression-effect matrix. Its row norm is a normalised quantity. Separate stored metrics include unnormalised significant-effect norms. Squared module scores describe energy allocation and discard sign; signed module scores preserve direction. Full-atlas reference modules support descriptive summaries. Predictive evaluations require training-derived modules and cannot identify independently fitted components by index alone.

## Uncertainty and interpretation

Target bootstrap intervals on frozen residuals quantify target-sampling variation conditional on fitted scores. They do not include uncertainty from refitting the primary model or reconstruct missing donor-by-guide measurement variation. Rank stability under shrinkage is not independent biological replication.

The observed composition null compares matched within-target state pairs with cross-target pairs. Its negative contrast supports target-constrained redistribution under that comparison. It does not test state changes against within-condition measurement noise. Mechanistic buffering, excess state switching and direct regulation require additional identifying evidence.
