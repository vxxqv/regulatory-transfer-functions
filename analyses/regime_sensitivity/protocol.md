# Sensitivity to the choice of simulation families

Specified 6 December 2026 before this secondary calculation. The aggregate and individual scenario results were already known. This analysis asks how choosing different simulation families changes the apparent advantage of a response score. It is exploratory. It uses the archived results at commit `6dcc22c` without new simulation runs or model fits.

## Population and outcome

Retain all 12 families, both severities, all 40 production seeds per family and severity, and all archived fit statuses. The 80 constant-truth instances have no true ranking and enter the inventory only. Compare ridge and calibrated boosting on the other 880 identical simulated datasets. The paired contrast is 100 times ridge selection error minus calibrated boosting selection error, in percentage points. A positive difference means that boosting selected fewer incorrect targets at the fixed 10% budget.

Three families generate 320 gene effects and apply multiple testing to generate the observed burden: `composition_change`, `missing_universe` and `adverse_detection`. The other eight ranked families generate the burden count directly. The first group orders truth by the number of active genes; the second orders it by a latent continuous response. Thus changing group weight changes the mix of target definitions as well as the observation models. No real-data cohort weight is identified by this analysis.

## Weighting and intervals

Within each family average the two severity means equally. Within each group average families equally. With D and B denoting the mean contrasts for the detection and count generators, respectively, the overall difference at detection-family weight w is (1 − w)B + wD for 0 ≤ w ≤ 1. The original benchmark has w = 3/11. Report both group endpoints, every 0.01 of weight, and the exact original weight. Also report the entire line by giving its intercept and slope. For the zero and five percentage point margins, report the crossing (margin − B)/(D − B) only when a unique crossing lies in [0, 1]. A flat line at the margin has no unique crossing.

Resample the 40 production seeds with replacement separately in each family and severity, keeping method pairs together. Production uses distinct seeds across these strata, even for the same numbered repeat. Use 10,000 bootstrap draws, NumPy PCG64 seed 202612062. Report two-sided 95% pointwise percentile intervals and the 95% simultaneous band obtained by adding and subtracting the 95th percentile of the maximum absolute centred deviation at the two endpoints. The latter bounds the corresponding deviation over the whole line. For each margin, report the fraction of draws with no unique crossing and the 2.5th and 97.5th percentiles of crossing locations among draws with a unique crossing. These intervals reflect Monte Carlo uncertainty for the fixed generators. They do not account for a choice of generators or identify the prevalence of a mechanism in actual assays.

Leave out each of the 11 ranked families in turn. Renormalise the family weights within its group. Report both thresholds, the effect at w = 3/11, and the effect giving equal weight to each of the ten remaining families. Retain every omission, including those with no margin crossing. No new significance tests or model-selection thresholds will be introduced. The five-point margin is inherited from the original simulation.

## Checks and stopping rules

Match the frozen unique seeds, six methods, statuses and scenario membership to the production specification. Verify the scenario contrasts, the original aggregate at 3/11 and the eligible/evaluable denominator. If a nonconstant scenario has incomplete paired data, retain its counts and stop before interpreting a complete-design curve. Do not replace seeds. A design table will list all 12 families, the features an experimenter could ordinarily inspect and the assumptions that cannot be checked without independent evidence. The table describes applicability; it supplies no model-selection rule.
