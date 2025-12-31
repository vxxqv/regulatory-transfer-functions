# Recovery of targets with low detected response counts

Several targets can share the observed count at the edge of a lowest-decile shortlist. This analysis asks how much the reported difference between two shortlists can change when both are scored against the same choice of tied targets. All six archived methods are evaluated against ridge in each held condition. The budget is 440 of 4,399 CD4 targets or 21 of 201 melanoma targets.

## Estimation

Let $k$ be the budget and $c$ the observed $k$th smallest count. Every admissible low-count set contains all $L$ targets strictly below $c$ and exactly $r=k-L$ of the $B$ targets tied at $c$. For the candidate and ridge lists define $d_i$ as the candidate indicator minus the ridge indicator. Write $F$ for the sum of $d_i$ below $c$. The sharp lower and upper differences in hit counts are $F$ plus the sum of the $r$ smallest and largest boundary values of $d_i$, respectively. Choosing those boundary members attains each endpoint. Shared shortlist members contribute zero. Because hits are discrete, some values between the extrema can be unattainable.

Under uniform selection of $r$ boundary targets, the expected difference is $F+r\bar d$. This equals the original fractional-yield contrast because each tied target receives $r/B$ credit. With boundary variance $v$ computed using denominator $B$, the variance of the hit-count difference is $r(B-r)v/(B-1)$ for $B>1$, and zero for $B=1$. Multiply hit counts by $100/k$ for percentage points. Replacing $d_i$ by the indicator of one shortlist gives its absolute bounds. With identical lists the paired difference is zero. When the entire boundary is included the bounds meet at the observed difference.

The row labelled `All` averages three equally weighted held conditions. The extrema add because each condition can have its own admissible resolution. Only the uniform-allocation standard deviation assumes independent resolutions across conditions. Extremes are specific to a given pair of methods. The target-bootstrap intervals describe variation from resampling the targets and reselecting each list, conditional on the fitted scores. The sharp bounds describe uncertainty from the observed ties in the fixed lists.

## Results

All three CD4 cutoffs were zero. Rest, 8 h and 48 h had 1,333, 1,286 and 1,208 zero-count targets for 440 places each. The calibrated model minus ridge contrast averaged −1.18 percentage points under uniform allocation, with an archived target-bootstrap interval of −2.03 to −0.26. Across common tie resolutions it ranged from −15.68 to +12.27. For the identifiable endpoint of **any zero count**, the calibrated and ridge shortlists captured 705 and 750 of 3,827 zero-count target-condition slots. Each shortlist supplied 1,320 slots among 13,197 measured. The difference was −3.41 percentage points with a target-bootstrap interval of −5.83 to −0.76. Zero means the source assay detected no distal responses under its criteria.

In melanoma the held cutoffs were 5 in control, 4 with IFNγ and 2 in co-culture. The calibrated model's pooled lowest-decile advantage was positive across admissible allocations, from +6.35 to +12.70 percentage points. All five alternatives to ridge had positive pooled bounds, including the raw ranking (+7.94 to +14.29). For the broader endpoint including everyone at the cutoff, 85 of 603 slots qualified. The calibrated model captured 16 in 63 selections, versus 10 for ridge (+9.52 percentage points, target-bootstrap interval −3.17 to +22.22). Only four melanoma slots had zero counts. IFNγ had none, so recall for that endpoint is undefined.

## Files

- `results/paired_bounds.csv` is the primary plotting table. For each pair it contains attainable lower and upper gains, the uniform mean and standard deviation, the archived target-bootstrap interval on fractional yield and the number of differing memberships at the boundary.
- `results/list_bounds.csv` gives absolute hit-count and percentage bounds per method, the number of boundary ties and the places they compete for. The combined row leaves the cutoff blank since it summarizes three condition-specific cutoffs.
- `results/threshold_recovery.csv` gives all measured slots, selected slots, qualifying slots and captured slots for the zero and inclusive cutoff endpoints. Precision divides captured by selected slots. Recall divides captured by all qualifying slots. The pointwise 95% intervals use 2,000 paired target resamples with shortlist and inclusive cutoff recomputation.
- `protocol.json` records the precomputation decisions, prior result knowledge and frozen inputs. `results/verification.json` records the source correspondence checks.

Run `python -m analyses.shortlist_identification.run` at the repository root. Run `python -m pytest -q tests/test_shortlist_identification.py` for independent exhaustive, archive and bootstrap checks. For one held condition, `paired_bounds(observed, selected, comparator)` in the same module accepts observed integer counts and aligned binary shortlist indicators.
