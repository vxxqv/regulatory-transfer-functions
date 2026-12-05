from pathlib import Path
import hashlib
import json
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
METHODS=['raw','state','efficacy','ridge','historical_hgb','calibrated_hgb']
STATES=['Rest','Stim8hr','Stim48hr']


def read(path):
    p=ROOT/path
    return pd.read_parquet(p) if p.suffix=='.parquet' else pd.read_csv(p)


def test_every_figure_source_hash():
    manifest=json.loads((ROOT/'analyses/response_figures/results/source_manifest.json').read_text())
    for row in manifest:
        payload=(ROOT/row['path']).read_bytes()
        if row['hash_normalization']=='lf_utf8':payload=payload.replace(b'\r\n',b'\n')
        assert hashlib.sha256(payload).hexdigest()==row['sha256'],row['path']


def test_all_twenty_panels_match_saved_results():
    primary=read('analyses/primary/results/transfer_phenotypes.parquet')
    scores=read('analyses/response_calibration/results/all_method_scores.parquet')
    metrics=read('analyses/response_calibration/results/prediction_metrics.csv')
    stability=read('analyses/primary/results/transfer_stability_summary.csv')
    candidate=scores.loc[scores.method.eq('calibrated_hgb')]
    performance=read('analyses/score_benchmark/results/held_state_performance.csv')
    differences=read('analyses/score_benchmark/results/paired_method_differences.csv')
    delta=differences.loc[differences.metric.eq('ridge_adjusted_burden')].set_index('method').reindex(METHODS).reset_index()
    external=read('analyses/negative_transfer/results/all_target_diagnostics.parquet')
    strata=read('analyses/negative_transfer/results/stratum_effects.csv')
    pairs=read('analyses/vectors/results/context_rerouting_pairs.parquet')
    valid=pairs.loc[pairs.pair_evaluable & pairs.module_js_divergence.notna() & pairs.absolute_log2_gain_ratio.notna()]
    expected={
        '1_A':primary[['cis_magnitude','log1p_n_downstream','culture_condition','target_contrast']],
        '1_B':primary[['target_contrast','culture_condition','transfer_residual']],
        '1_C':metrics.set_index('method').reindex(METHODS[1:]).reset_index(),
        '1_D':stability.loc[stability.metric.isin(['buffered_rank_retention','amplified_rank_retention','buffered_fixed_retention','amplified_fixed_retention'])],
        '2_A':read('analyses/response_calibration/results/calibration_bins.csv'),
        '2_B':candidate[['target','state','lower_log_burden','upper_log_burden']],
        '2_C':read('analyses/response_calibration/results/coverage_diagnostics.csv'),
        '2_D':candidate.groupby('state',sort=False).outside_support.agg(['sum','size']).reindex(STATES).reset_index(),
        '3_A':performance.loc[performance.metric.eq('log_burden')],
        '3_B':performance.loc[performance.metric.eq('ridge_adjusted_burden')],
        '3_C':delta,'3_D':delta,
        '4_A':external,'4_B':external[['target_gene','squared_error_improvement']],
        '4_C':strata.loc[strata.stratum_variable.eq('cis_quartile')].sort_values('quartile'),
        '4_D':read('analyses/negative_transfer/results/target_influence.csv'),
        '5_A':valid,
        '5_B':pairs.groupby(['left_state','right_state']).pair_evaluable.agg(['sum','size']).reindex([('Rest','Stim8hr'),('Rest','Stim48hr'),('Stim8hr','Stim48hr')]).reset_index(),
        '5_C':read('analyses/vectors/results/composition_sensitivity_summary.csv'),
        '5_D':valid[['target_contrast','left_state','right_state','response_cosine']],
    }
    assert len(expected)==20
    for panel,frame in expected.items():
        plotted=read(f'analyses/response_figures/results/figure{panel}.csv')
        for column in frame:
            if str(frame[column].dtype)=='float32':plotted[column]=plotted[column].astype('float32')
        pd.testing.assert_frame_equal(plotted,frame.reset_index(drop=True),check_dtype=False,check_exact=False,rtol=1e-12,atol=1e-12,obj=panel)


def test_displayed_counts_and_influence():
    import numpy as np
    from analyses.response_figures import graphics, make_figures

    a = graphics.table("1_A")
    for _, group in a.groupby("culture_condition"):
        counts = graphics.tile_counts(group.cis_magnitude, group.log1p_n_downstream,
                                      np.linspace(0, 60, 25), np.linspace(0, 9, 28))
        np.testing.assert_equal(counts.n.sum(), len(group))
    pairs = graphics.table("5_A")
    counts = graphics.tile_counts(pairs.absolute_log2_gain_ratio, pairs.module_js_divergence,
                                  np.linspace(0, 8, 33), np.linspace(0, 1, 41))
    assert counts.n.sum() == len(pairs) == 8168
    _, negative, _, positive, exact_zero = make_figures.signed_bins(graphics.table("5_D").response_cosine)
    assert (negative.sum(), exact_zero, positive.sum()) == (26, 2388, 5754)
    f = graphics.table("4_A")
    observed = f.log1p_differentially_expressed_genes.to_numpy()
    full = f.frozen_cd4_transfer.to_numpy()
    reduced = f.without_vector.to_numpy()
    paired = (observed-full)**2 - (observed-reduced)**2
    improvement = paired.sum() / np.sum((observed - observed.mean())**2)
    np.testing.assert_allclose(improvement, graphics.table("4_D_reference").r2_improvement.iloc[0])
    assert (np.count_nonzero(paired < 0), np.count_nonzero(paired > 0)) == (238, 252)


def test_prioritisation_panels_match_target_selections():
    import numpy as np

    selected = read("analyses/score_benchmark/results/all_target_selections.parquet")
    chosen = selected.loc[selected.selected].copy()
    actual = chosen.groupby(["method", "held_state"])[["held_log_burden", "held_adjusted_burden"]].mean()
    for panel, outcome in (("A", "held_log_burden"), ("B", "held_adjusted_burden")):
        points = read(f"analyses/response_figures/results/figure3_{panel}.csv").set_index(["method", "held_state"])
        np.testing.assert_allclose(actual.loc[points.index, outcome], points.estimate, atol=1e-12)

    pooled = read("analyses/response_figures/results/figure3_C.csv").set_index("method")
    overlaps = read("analyses/response_figures/results/figure3_D.csv").set_index("method")
    target_sets = chosen.groupby(["method", "held_state"]).target.agg(frozenset)
    for method in METHODS:
        difference = (actual.loc["ridge", "held_adjusted_burden"] - actual.loc[method, "held_adjusted_burden"]).mean()
        shared = np.mean([len(target_sets[method, s] & target_sets["ridge", s]) / len(target_sets["ridge", s])
                          for s in STATES])
        np.testing.assert_allclose(pooled.loc[method, "improvement"], difference, atol=1e-12)
        np.testing.assert_allclose(1 - overlaps.loc[method, "fraction_selected_different_from_ridge"], shared)
    tests = read("analyses/score_benchmark/results/state_permutation_tests.csv")
    caption = read("analyses/response_figures/results/figure3_permutations.csv")
    pd.testing.assert_frame_equal(tests, caption, check_exact=False, rtol=1e-14)
