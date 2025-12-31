# Response scoring evaluation

Protocol version 1, 5 December 2026. This evaluation was specified after the original CD4 and external results were known and before the new comparisons. Historical results are retained. It is not a retrospective preregistration.

## Task and contribution

The primary task is prioritising targets with reproducibly low distal response after accounting for efficacy and measurement covariates. The contribution under evaluation is a reproducible diagnostic and comparison workflow, not a claim that residualisation, boosting, split calibration or module decomposition are new statistical techniques. A separate candidate adds held-out calibration and support flags. Its usefulness must be demonstrated.

Methods receive the same observations and target folds: raw log burden; state means; efficacy and state adjustment; regularised linear adjustment; the original gradient-boosting residual; and a separately fitted boosting model with a target calibration split. Ridge penalties are selected only inside training-target folds. Historical CD4 boosting predictions are reused. Simulation models are evaluated on shared generated datasets.

The calibrated model reserves one quarter of outer-training targets. Residual standard deviations are estimated from this calibration split, not model-training residuals. Its prediction interval uses the maximum absolute **unscaled** log-burden error across each calibration target's observed states. The finite-sample conformal quantile is computed across targets. This is an interval for a new exchangeable target's observed response vector, not a confidence interval for its biological mechanism. Coverage outside training support, under distribution shift, or for new states is not guaranteed. Standardised score scaling does not enter the conformal nonconformity statistic.

Support is flagged outside the fitting subset's 1st to 99th covariate percentiles, for unseen states, or with fewer than 20 calibration targets. All observations remain in all-target comparisons; supported-subset summaries are secondary. Deciles are comparative rankings, not discoveries. Method-specific abstention and retained denominators are reported.

## Evaluation and decisions

The primary simulated endpoint is selection error at a fixed 10% state-specific prioritisation budget, against the independently specified latent response ranking. Its practical margin is five percentage points, equivalent to one additional correct target per twenty prioritised. Constant-response nulls have no true bottom decile and receive no artificial rank-recovery score. They evaluate nuisance-associated selection and observed-response interval coverage.

The real-data test selects using two states and evaluates observed burden and a separately cross-fitted ridge-adjusted burden in the third. The primary effect is comparator minus candidate held-state adjusted burden in state-specific standard-deviation units. A difference of 0.10 is the prespecified operational margin. This tests prioritisation within the source, not generalisation to an unseen state or donor population. Agreement with the ridge-adjusted outcome is a diagnostic reference; simulations supply the independent known-truth assessment. Raw held-state burden remains co-reported to expose dependence on that reference.

Two core comparisons form the confirmatory family, with Holm correction: average simulation selection-error improvement across nonconstant scenario families, and pooled complete-state prioritisation improvement. Family averages weight scenario families equally. Secondary method, state and scenario comparisons use separate declared Benjamini-Hochberg families. Paired confidence intervals and practical margins are reported alongside adjusted P values. Null, contradictory and unresolved findings are retained.

The 12 simulation families each have baseline and stress settings. Three use gene-level effects and detection, including changing measured-gene universes and programme composition. Nine generate target burden. Simulation parameters do not derive from the proposed score. The computational pilot uses different seeds and is used only to choose production repetitions from the frozen timing rule. No comparative pilot outcomes are used for model or scenario selection. Production repetitions are locked before their output is inspected; Monte Carlo precision limits remain explicit.

## Independent evidence and retained failures

Previously inspected CD4, K562, RPE1, Th1/Th2 and GRN data cannot be new untouched confirmation. Existing independent-confirmation integrity and power gates remain in force. Metadata screening is bounded and outcome-blind. No failed branch is promoted through a different name. If no dataset qualifies, the independent claim remains unavailable.

RPE1 analysis reuses all saved target predictions to quantify paired errors, calibration and influence for full versus vector-ablated models. It does not retune the reduced model. Guide, occupancy, disease and mediation branches reopen only if a new input resolves their documented obstruction. Existing negative results remain in the release.

## Prior art

The source CD4 work already maps state-specific regulators and programmes; its atlas and biological discoveries are not new measurements in this study ([Zhu and colleagues](https://doi.org/10.1016/j.cell.2026.08.002)). scMAGeCK estimates perturbation associations with expression phenotypes; it is an upstream effect-estimation method, not an interchangeable target-burden residual ([Yang and colleagues](https://doi.org/10.1186/s13059-020-1928-4)). SCEPTRE addresses association-test calibration and motivates sensitivity to upstream detection errors ([Barry and colleagues](https://doi.org/10.1186/s13059-024-03254-2)). Existing integration tools such as [BILBO](https://doi.org/10.1007/s10142-026-02091-9) and [SUMMER](https://doi.org/10.1007/s10142-025-01534-z) illustrate that operational benefit must be measured. This is a bounded comparison, not an exhaustive novelty search.

The estimand, scenarios, information budgets and performance measures follow an explicit simulation-design structure ([Morris and colleagues](https://doi.org/10.1002/sim.8086)). Numerical values, seeds, input identities and stopping rules are recorded in `config/response_scoring.yaml`. Failed executions are retained with their causes. Frozen historical outputs are verified by checksum instead of refitted.
