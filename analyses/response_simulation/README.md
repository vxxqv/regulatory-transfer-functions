# Known-truth response benchmark

From the repository root, with the versions in `environments/requirements.txt` installed:

```sh
python -m analyses.response_simulation.run_production --workers 4
python -m analyses.response_simulation.summarize_production
python -m pytest -q tests/test_simulation_production.py
```

The first command verifies the published results and exits when they are already present. To reproduce model fits, use a separate checkout and move the archived `results/completion.json` and `results/all_simulation_results.parquet` outside that checkout first. Intermediate files are written atomically under `work/response_simulation_checkpoints` and can be resumed. One to five single-thread workers are supported.

The original pilot stopped before any production comparisons. The compute extension fixed 40 repetitions for each of 24 conditions. The 960 seeds, generating functions, score definitions, folds and selection budget are recorded in `production_extension.json`, `run_simulation.py` and `config/response_scoring.yaml`. The earlier correction to the efficacy-only regression is included. All six methods use each generated dataset.

The primary endpoint is the fraction of selected targets outside the true state-specific bottom decile. Lower error is better. Differences subtract each method’s error from ridge error. The pooled estimate weights the 11 nonconstant families equally and gives the two severities within each family equal weight. Constant-response nulls have no defined true bottom decile. Within-state ties in score or truth use the target identifier. Intervals resample generated datasets and retain pairing across methods. The budget is rounded upward. Each shifted-covariate dataset selects four of 32 targets per state in the designated fold. Other scenarios select 16 of 160 targets per state.

Nine families simulate counts from a latent response and measurement covariates. Three generate 320 gene-level effects per observation and define ranking truth by the number of active genes. In the missing-universe family, unavailable tests receive p values of one in the original 320-feature adjustment. True module energy sums squared unthresholded effects. Observed energy uses detected effects. Each mean divergence uses pairs with defined composition on both sides. Coverage is evaluated for observed log burden simultaneously across all evaluated states of a target.

| File in `results/` | Contents |
|---|---|
| `all_simulation_results.parquet` | Seeds, method-level outcomes, timing, post-fit worker memory, generator diagnostics and fit status |
| `scenario_performance.csv` | Method means, percentile intervals, Monte Carlo standard errors and observed denominators |
| `scenario_contrasts.csv` | Paired selection-error contrasts and adjusted two-sided p values |
| `detection_diagnostics.csv` | True and detected module divergence and counts of zero observed programmes |
| `primary_comparisons.csv` | Pooled simulation effect and the previously evaluated CD4 contrast, with Holm adjustment |
| `scenario_resources.csv` | Fit counts, elapsed time and post-dataset resident memory by scenario |
| `completion.json` | Runtime, dependency versions and the result checksum |

Missing numeric fields denote an undefined or inapplicable metric. The adjacent fit status and denominators distinguish these from execution errors. `p_holm` and `q_bh` test zero difference. Practical superiority additionally requires the lower 95% limit to exceed the relevant positive margin. The CD4 bootstrap conditions on previously fitted scores. Its result was known when the compute extension was recorded.
