from pathlib import Path
import numpy as np
import pandas as pd

from analyses.donor_validation.verify import verify

RESULTS = Path(__file__).resolve().parents[1] / "analyses/donor_validation/results"


def test_donor_results_match_locked_lists_and_stored_counts():
    expected = verify(RESULTS)
    actual = pd.read_csv(RESULTS / "source_coverage.csv")
    pd.testing.assert_frame_equal(expected, actual, check_dtype=False)
    y = pd.read_csv(RESULTS / "donor_yields.csv")
    d = pd.read_csv(RESULTS / "donor_contrasts.csv")
    e = pd.read_csv(RESULTS / "donor_exposures.csv")
    assert len(y) == 4 * 19 and len(d) == 6 * 19 and len(e) == 3 * 19
    for name, df, metric in [("yield", y, "pct"), ("contrast", d, "pp"), ("exposure", e, "pct")]:
        pairs = df[[f"ci_low_{metric}", f"ci_high_{metric}"]]
        keep = df.valid_draws >= 1900
        assert (pairs.notna().all(axis=1) == keep).all(), name
        assert (pairs[keep].iloc[:,0] <= pairs[keep].iloc[:,1]).all()
        assert df.valid_draws.between(0,2000).all()
    cells = e[e.scope == "cell"].groupby(["source_pair","held_state"])
    for _, group in cells:
        np.testing.assert_allclose([group.exposure_candidates.sum(),group.exposure_evaluated.sum(),group.exposure_zero.sum()],
                                   group[["candidates","evaluated","evaluated_zero"]].iloc[0].to_numpy(float))
