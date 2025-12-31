"""Compare matched guide shuffles using the archived three-state observations."""
from hashlib import sha256

import numpy as np
import pandas as pd

from .run import OUT, STATES, compare, observations


def paired_difference(history, partner, permutation):
    # Pair A_i with B_p(i) in both directions at all three states.
    forward = compare(history[:, ::2], partner[permutation, ::2])
    reverse = compare(history[permutation, 1::2], partner[:, 1::2])
    return 50 * (forward.mean() + reverse.mean())


def permutation_summary(scheme, status, draws, observed, targets):
    mean = draws.mean()
    extreme = int(np.count_nonzero(np.abs(draws - mean) >= abs(observed - mean)))
    lower, upper = np.quantile(draws, [0.025, 0.975])
    return dict(scheme=scheme, analysis_status=status, targets=targets, draws=len(draws),
                extreme_draws=extreme, observed_pp=observed, matched_mean_pp=mean,
                null_low_pp=lower, null_high_pp=upper, two_sided_p=(extreme + 1) / (len(draws) + 1))


def main():
    source = OUT / "guide_counts.parquet"
    if sha256(source.read_bytes()).hexdigest() != "103083172057801fe3592e51b82e9dde991752f3a13592e922863d7f4898c5df":
        raise ValueError("The archived guide panel differs from the analysis input.")
    panel = pd.read_parquet(source)
    archive = pd.read_csv(OUT / "matched_test.csv").iloc[0]
    original = pd.read_csv(OUT / "matched_null.csv").difference_pp.to_numpy()
    columns = [f"{state}_{guide}" for state in STATES for guide in "AB"]
    history, partner, _ = observations(panel[columns].to_numpy().reshape(-1, 3, 2))
    observed = 100 * compare(history, partner).mean()
    if len(panel) != archive.targets or len(original) != archive.draws:
        raise ValueError("The archived denominators do not match the guide panel.")
    first = permutation_summary("Outcome block", "Prespecified", original, observed, len(panel))
    for field in ("observed_pp", "matched_mean_pp", "null_low_pp", "null_high_pp", "two_sided_p"):
        np.testing.assert_allclose(first[field], archive[field], rtol=0, atol=1e-11)

    rng = np.random.default_rng(931203)
    ids = np.arange(len(panel))
    strata = list(panel.groupby("stratum", sort=True).indices.values())
    reciprocal = np.empty(len(original))
    for i in range(len(reciprocal)):
        permutation = ids.copy()
        for group in strata:
            permutation[group] = rng.permutation(group)
        reciprocal[i] = paired_difference(history, partner, permutation)
    second = permutation_summary("Guide pair", "Post hoc sensitivity", reciprocal, observed, len(panel))
    pd.DataFrame({"draw": np.arange(1, len(reciprocal) + 1), "difference_pp": reciprocal}).to_csv(
        OUT / "reciprocal_null.csv", index=False, lineterminator="\n")
    pd.DataFrame([first, second]).to_csv(OUT / "permutation_comparison.csv", index=False, lineterminator="\n")


if __name__ == "__main__":
    main()
