# Predicting zero observed distal calls

Can two measured conditions identify targets for which a third condition reports no distal gene calls? This analysis evaluates that decision in 4,399 complete CD4 targets and 201 complete melanoma targets. Each cohort supplies three conditions. The prediction is conditional on access to two measured responses per target. The outcome depends on assay sensitivity and the original significance rule.

For each of ten archived target folds, the model learns from the other targets' condition records. For the held target, it receives the name of the condition being predicted and five summaries of its other two conditions. These are the mean and absolute difference of log distal counts, fraction of zeros, mean absolute cis effect and mean expression. Each log count uses log(1 + count). A fixed ridge logistic model estimates the zero-call probability. One baseline uses training prevalence in the held condition. A second conditions that prevalence on how many of the two source conditions had zero calls. The specification, source hashes and contract tests preceded the new fits.

## Results

| Cohort and held condition | Targets with zero calls | Eligible targets | Improvement in Brier loss over zero history (95% CI) |
| --- | ---: | ---: | --- |
| CD4 rest | 1,333 | 4,399 | 0.00662 (0.00510 to 0.00805) |
| CD4 8 hours | 1,286 | 4,399 | 0.00661 (0.00507 to 0.00809) |
| CD4 48 hours | 1,208 | 4,399 | 0.00384 (0.00260 to 0.00514) |
| Melanoma control | 1 | 201 | Descriptive only |
| Melanoma IFNg | 0 | 201 | Constant observed outcome |
| Melanoma co-culture | 3 | 201 | Descriptive only |

Across CD4 conditions, Brier loss averaged 0.20583 for state prevalence, 0.16453 for zero history and 0.15884 for the logistic model. The paired improvement over zero history averaged 0.00569 (95% target-bootstrap CI 0.00488 to 0.00641). The logistic calibration slope was 1.00 across conditions and ranged from 0.93 to 1.11 within conditions.

With 440 slots per CD4 condition, the logistic and zero-history policies selected 62.43% and 62.02% observed zero calls, respectively. The estimated difference was 0.41 percentage points (95% CI −1.70 to 2.61). Random selection would yield 29.00%. The original low-count, state and efficacy lists yielded 61.06%, 61.67% and 61.67%. The original ridge and two boosting lists yielded 56.82%, 53.33% and 53.41%. The conditional intervals in the contrast table cover every comparison.

For the primary decision rule, each outer fold receives the same fraction of its targets' available slots. Comparing all held-out probabilities in one global ranking increased the estimated logistic advantage over zero history to 2.23 percentage points (95% CI 0.33 to 4.49). Training prevalence varies across folds. Global ranking on held-state prevalence alone selected 26.31% observed zeros, below its 29.00% expected yield under the fold-balanced policy. Incremental shortlist yield depends on how probabilities from different fits compete for slots. Both policies allocate fractional credit to all targets tied at the probability cutoff. The historical lists retain the published integer selection and tie rule.

The melanoma conditions supplied four zero-call observations among 603 target-condition pairs. Each fell below the prespecified requirement of 20 event and 20 nonevent targets per condition. Their probability and selection summaries remain available as descriptive estimates. The study could assess CD4 probability accuracy. External decision performance remains unresolved. Both cohorts were already inspected for other endpoints, and each cohort trained its own models.

## Reproduction

From the repository root, run the following commands in the pinned Python environment.

```sh
python analyses/direct_decision/run.py
python analyses/direct_decision/verify.py
python -m pytest -q tests/test_direct_decision.py
```

The [protocol](protocol.json) defines the complete denominator, source features, event gate, ten target folds, calibration and target bootstrap. The [input hashes](SHA256SUMS.txt) identify the frozen cohort tables and specification. Intervals are conditional on the fitted probabilities. Each of 2,000 target-level draws preserves the three-condition pairing, recalculates archive midranks and reselects the same number of slots. The archived score models were reused.

| File | Contents |
| --- | --- |
| [predictions.parquet](results/predictions.parquet) | Source states and summaries, held-state outcome, training history cell size, probabilities and target-level selection credit |
| [performance.csv](results/performance.csv) | Complete state and cohort denominators, observed and predicted prevalence, shortlist yields, Brier losses and calibration |
| [contrasts.csv](results/contrasts.csv) | Paired differences. Positive values indicate lower Brier loss or higher observed-zero yield. Rows marked ineligible retain descriptive estimates. |
| [fold_fits.csv](results/fold_fits.csv) | Coefficients, training scaling, target counts, overlap checks, iterations and elapsed fit and prediction times |
| [verification.json](results/verification.json) | Population and interval checks, archived list identity, output hashes, software versions and bootstrap runtimes |
| [independent_checks.json](results/independent_checks.json) | Source feature, probability, selection and primary interval replay counts |

The independent replay rebuilds all five source features, probabilities, archived selections and fractional decision credits. It reproduces the primary Brier differences and intervals by direct target sampling. Elapsed times depend on the machine. No held test-target count, cis effect or expression enters that condition's predictors.
