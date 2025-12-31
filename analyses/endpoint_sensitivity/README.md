# Held-state selection endpoints

Each scoring method chooses the lowest-ranked tenth of targets using two measured conditions. The third condition supplies four evaluation endpoints. All six methods use the archived lists and target folds, with 440 selections per condition in primary CD4 cells and 21 in the native melanoma panel.

| Follow-up question | Endpoint | Interpretation |
| --- | --- | --- |
| Which shortlist has fewer detected distal responses? | Mean log1p distal count | Lower counts suit follow-up when the number detected is the outcome of interest. This endpoint also reflects assay sensitivity. |
| Which shortlist has an unusually small response at comparable cis effect and expression? | Stratified residual in state SD units | Each held target is compared with other folds' targets in its state. The training reference uses joint tertiles where at least ten targets are available. |
| How dependent is the result on the archived adjustment? | Cross-fitted ridge residual in state SD units | This endpoint controls the original model's covariates. Its reference comes from one of the compared methods. |
| How many follow-up slots recover observed low-burden targets? | Fractional bottom-decile yield | Each target below the boundary scores one, and targets tied at the boundary share the remaining places. This estimates observed recovery under uniform tie breaking. |

The stratified endpoint and recovery analysis were specified after the earlier model comparisons were known. Intervals are pointwise percentile intervals from 2,000 paired target bootstraps. The selection rule is reapplied in each draw. Intervals condition on the saved model fits and out-of-fold reference means.

In CD4 cells, boosting replaced 121, 118 and 119 of the 440 ridge selections in the resting, 8-hour and 48-hour conditions. The stratified comparison gave a benefit of −0.013 SD (95% interval −0.036 to 0.013), compared with −0.039 SD on the archived ridge endpoint. In all three states, more targets had zero detected distal genes than there were places in the bottom decile. Fractional recovery averaged 18.4% for boosting and 19.6% for ridge. These outcomes describe measured assay responses.

In melanoma, the stratified difference was 0.087 SD (−0.192 to 0.332). The observed low-burden yield difference favoured boosting by 10.6 percentage points (0.1 to 20.3). Each shortlist contained 21 targets per condition, and the intervals and selection direction differed by endpoint. The two cohorts are reported separately.

`results/contrasts.csv` contains condition-specific and equally weighted cross-condition estimates for every method. A positive difference favours that method over ridge. `decision_yields.csv` gives target overlap, observed credits and the random-selection expectation. `target_endpoints.parquet`, `fold_cutpoints.csv` and `reference_coverage.csv` give the target and fold references. The latter includes coverage and all fallbacks. In melanoma, 82 of 603 target-condition observations used the cis-only fallback, compared with 4 of 13,197 in CD4.

Run `python -m analyses.endpoint_sensitivity.run` from the repository root to verify the archived source and result hashes. To reproduce the tables in a new folder use `python -m analyses.endpoint_sensitivity.run --output /path/to/new/folder`. All selections and archived paired bootstrap contrasts are checked when generating the results. Run `python -m pytest tests/test_endpoint_sensitivity.py` to independently check selection, ties, reference construction and observed estimates.
