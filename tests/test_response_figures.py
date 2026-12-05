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
        '2_C':read('analyses/response_calibration/results/coverage_diagnostics.csv').iloc[:4],
        '2_D':candidate.groupby('state',sort=False).outside_support.agg(['sum','size']).reindex(STATES).reset_index(),
        '3_A':performance.loc[performance.metric.eq('log_burden')],
        '3_B':performance.loc[performance.metric.eq('ridge_adjusted_burden')],
        '3_C':delta,'3_D':delta,
        '4_A':external,'4_B':external[['target_gene','squared_error_improvement']],
        '4_C':strata.loc[strata.stratum_variable.eq('cis_quartile')].sort_values('quartile'),
        '4_D':read('analyses/negative_transfer/results/target_influence.csv'),
        '5_A':valid,
        '5_B':pairs.groupby(['left_state','right_state']).pair_evaluable.agg(['sum','size']).reindex([('Rest','Stim8hr'),('Rest','Stim48hr'),('Stim8hr','Stim48hr')]).reset_index(),
        '5_C':read('analyses/vectors/results/composition_sensitivity_summary.csv').iloc[1:],
        '5_D':valid[['target_contrast','left_state','right_state','response_cosine']],
    }
    assert len(expected)==20
    for panel,frame in expected.items():
        plotted=read(f'analyses/response_figures/results/figure{panel}.csv')
        for column in frame:
            if str(frame[column].dtype)=='float32':plotted[column]=plotted[column].astype('float32')
        pd.testing.assert_frame_equal(plotted,frame.reset_index(drop=True),check_dtype=False,check_exact=False,rtol=1e-12,atol=1e-12,obj=panel)
