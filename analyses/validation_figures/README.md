# Validation figures

Figure 6 compares bottom-decile selection against known truth. Panel A gives the paired ridge-minus-boosting error. Panel B retains all six scores and both severities. Panel C measures nuisance dependence under constant response. Panel D gives coverage and width of the calibrated prediction intervals. A missing ranking denotes constant truth.

Figure 7 compares predictive accuracy and held-condition prioritisation in the independent melanoma screen. Open points without intervals denote descriptive comparisons. The pooled external intervals resample targets. Positive selection contrasts favour boosting. The source CD4 experiment used its own assay and eligibility criteria.

To regenerate the panels from the archived results, run these commands from the repository root.

```text
python -m analyses.validation_figures.simulation
python -m analyses.validation_figures.independent
```

Panel tables are in `results/`. Artwork is written to `figures/methodology/`. The plotting scripts read saved scores and comparisons. Numerical checks are in `tests/test_validation_figures.py`.
