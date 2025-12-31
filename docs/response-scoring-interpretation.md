# Interpreting response scores

The primary user task is to prioritise targets with low distal response in a measured state using their responses in two other measured states. This is not prediction of an unobserved transcriptome or proof of biological buffering.

The revision compares raw burden, a state-only expectation, efficacy adjustment, regularised linear adjustment, the historical boosted expectation and an experimental calibrated boosted expectation. Every method uses the same target folds and eligible observations. The historical expectation is reused exactly. All comparisons remain available, including methods that perform worse.

Ridge is the conservative default for the new-data interface. This is a pragmatic choice after comparing the observed task, not proof of universal superiority. The adjusted evaluation outcome is itself a ridge residual and therefore embodies that reference model. Raw held-state burden is reported separately. Neither outcome measures latent mechanistic truth.

The first compute budget could support only 23 of the required 40 repetitions per scenario. A compute amendment set 40 before comparative simulation results were opened. All 960 datasets completed. Eighty had constant truth and no defined true low-response ranking. Across the other 880, calibrated boosting selected 1.62 percentage points more incorrect targets than ridge (95% interval 1.17 to 2.06). Five of six gene-detection settings favoured boosting by more than the five-point practical margin throughout their intervals. Both originally specified primary comparisons now have Holm-adjusted tests. The CD4 result was known when the compute amendment was made. [Simulation design and results](../analyses/response_simulation/README.md).

Prediction intervals cover log significant-gene burden under target exchangeability. Their observed coverage does not validate the upstream gene-level tests, the score's causal interpretation, a new biological system, or measurement-error uncertainty. Target-bootstrap intervals condition on the fitted models and frozen outcomes. Targets are reselected in each bootstrap for the prioritisation comparison.

## Programme composition

The signed response matrix retains significant coefficients scaled by cis magnitude. It is not a complete unfiltered response matrix. A zero can reflect non-significance, an unavailable coefficient or the removed cis entry. Module energy squares coefficients and therefore discards direction; signed vectors must be consulted separately.

Existing cross-target permutation tests ask whether matched measurements of the same target are more or less similar than measurements of different targets with comparable magnitude. They do not test whether within-target changes exceed experimental measurement noise. The Aitchison sensitivity analysis places matched target programmes closer than the cross-target null. This supports retained target identity, not excess causal rerouting. Without replicate-level response vectors, a noise-referenced rerouting test remains unavailable. No matrix was reconstructed by treating unavailable entries as observed zero effects.

## External prediction

RPE1 is development evidence after inspection and model comparison. Its target-held-out readout uses external training labels and a source CD4 representation, so it is not zero-shot transport. The full-atlas source representation also makes this a transductive target-feature setting. Removing the vector block is a fixed ablation, not an independent confirmation. Paired errors, all 490 targets, outcome-defined degree strata, cis strata and leave-one-target effects are reported. Improved mean performance does not imply that every target improves or identify a causal biological reason for failure.

The independent melanoma screen evaluated the score-selection procedure across three measured culture conditions. Of 248 designed targets, 201 met the native-panel rules and 99 met the separate CD4-overlap rules. The latter fell below the 100-target minimum. Within the native panel, calibrated boosting had lower held-target prediction R² than ridge. Its adjusted selection contrast was −0.023 SD (95% interval −0.241 to 0.190). This screen used within-study fitted models. The original RPE1 ablation and independent primary T-cell replication remain separate questions. [Design, eligibility and results](../analyses/independent_prioritisation/README.md).

The shared selector uses exact integer midranks before breaking ties by target identifier. The correction preserved all 18 observed CD4 selection sets and changed one melanoma co-culture selection. Original estimates remain available with the correction records.
