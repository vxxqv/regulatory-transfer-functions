# Response score sensitivity to simulation design

The comparison uses paired error rates from the published 960-run benchmark. The [analysis specification](protocol.md) fixed this weighting exercise after the original results were known. Each scenario retains its original data, fitted scores, 10% selection budget and target ranking. [Generator features](design_features.tsv) lists the experimental observations and assumptions relevant to each family.

Run from the repository root:

```sh
python -m analyses.regime_sensitivity.calculate
python -m pytest -q tests/test_regime_sensitivity.py
```

The difference in selection error (ridge minus calibrated boosting) was −7.02 percentage points for eight count-generating families and +12.78 points for three gene-detection families. Giving every ranked family equal weight assigns 3/11 of the total to gene detection, reproducing the original −1.62 points. The sign reversed at a gene-detection weight of 35.45% (95% bootstrap interval 33.23% to 37.72%). The difference reached the existing five-point practical margin at 60.71% (58.12% to 63.45%). Every one of 10,000 resamples crossed both thresholds. Omitting one family at a time placed the zero crossing between 31.85% and 38.99%.

Both classes of generator specify how to observe a response and what constitutes a correct ranking. The gene-detection families rank by active-gene count; the count-generating families rank by a latent response. The intervals reflect 40 independent simulation replicates in each fixed scenario. Assigning a real screen to either class, or establishing the weight appropriate to that screen, would require external evidence about its measurement process and biological target.

| File in `results/` | Contents |
|---|---|
| `weight_curve.csv` | Paired error differences across the full weight range, pointwise 95% intervals and a simultaneous 95% band |
| `crossings.csv` | Weights at which each margin is crossed, conditional intervals and frequency of absent or nonunique crossings |
| `leave_one_family_out.csv` | All family omissions at the original fixed group weight and the remaining equal-family weight |
| `scenario_inventory.csv` | All 24 settings, planned datasets, fit failures, ranked pairs and paired mean differences |
| `verification.json` | Denominators, continuous line coefficients, interval for its slope and numerical comparison with the archived mean |
