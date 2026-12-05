# Superseded CD4 rank calculations

These files preserve the earlier CD4 bootstrap and intervals. The original code averaged floating-point percentiles across two conditions. Two mathematically equal rank sums could then differ at the final decimal place, preceding the specified target identifier tie break.

The current selector sums integer doubled midranks. All observed CD4 selections were identical under the two calculations. Some bootstrap samples changed selected targets or their mean burdens. The corrected results are in `../results`, including a comparison for each method, state and endpoint. The matched permutations used only observed memberships and remain unchanged. The independent known-truth benchmark ranks each state separately and required no change.

To verify the archived inputs and corrected results from the repository root:

```sh
python -m analyses.score_benchmark.correct_rank_ties
```

The two versions of the CD4 bootstrap and the combined endpoint summary have distinct checksums in `../results/rank_tie_correction.json`. For new analyses, use the results directory.
