from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
PLOTS = ROOT / "analyses/validation_figures/results"


def test_decision_panels_preserve_values_and_denominators():
    source = pd.read_csv(ROOT / "analyses/endpoint_sensitivity/results/contrasts.csv")
    index = ["cohort", "method", "endpoint", "held_state"]
    for letter, cohort in [("A", "CD4"), ("B", "melanoma"), ("C", None)]:
        actual = pd.read_csv(PLOTS / f"figure8_{letter}.csv")
        expected = source.loc[source.held_state.eq("All")]
        if cohort:
            expected = expected.loc[expected.cohort.eq(cohort) & expected.method.ne("ridge")
                                    & expected.endpoint.isin(["ridge_adjusted_sd", "stratified_burden_sd"])]
        else:
            expected = expected.loc[expected.method.isin(["efficacy", "calibrated_hgb"])
                                    & expected.endpoint.eq("bottom_decile_hit_fraction")]
        pd.testing.assert_frame_equal(actual.set_index(index).sort_index(), expected.set_index(index).sort_index())
        assert (actual.targets == actual.cohort.map({"CD4": 4399, "melanoma": 201})).all()
        assert (actual.selected_per_state == actual.cohort.map({"CD4": 440, "melanoma": 21})).all()


def test_simulation_panel_shows_full_weight_curve():
    curve = pd.read_csv(PLOTS / "figure8_D.csv")
    saved = pd.read_csv(ROOT / "analyses/regime_sensitivity/results/weight_curve.csv")
    pd.testing.assert_frame_equal(curve, saved)
    np.testing.assert_allclose(curve.detection_weight.iloc[[0, -1]], [0, 1])
    np.testing.assert_allclose(curve.loc[curve.original_mix, "detection_weight"], 3/11)
    np.testing.assert_array_less(curve.simultaneous_low_pp, curve.estimate_pp)
    np.testing.assert_array_less(curve.estimate_pp, curve.simultaneous_high_pp)
