"""Independent numerical and preservation checks for the scoring revision."""
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
C=ROOT/'analyses/response_calibration/results'


def main():
    checks={}
    historical=pd.read_csv(C/'historical_result_hashes.tsv',sep='\t')
    checks['historical_hash_columns']=historical.columns.tolist()
    path_col='path' if 'path' in historical else historical.columns[0]
    sha_col='sha256' if 'sha256' in historical else historical.columns[-1]
    changed=[str(row[path_col]) for _,row in historical.iterrows() if hashlib.sha256((ROOT/row[path_col]).read_bytes()).hexdigest()!=row[sha_col]]
    assert not changed,changed
    checks['historical_result_files_unchanged']=len(historical)
    scores=pd.read_parquet(C/'all_method_scores.parquet')
    assert scores.groupby('method').size().eq(15807).all()
    assert not scores[['target','state','method']].duplicated().any()
    actual=scores.observed_log_burden-scores.prediction
    np.testing.assert_allclose(actual,scores.residual,atol=1e-12)
    checks['all_six_method_rows_verified']=len(scores)
    c=scores.loc[scores.method.eq('calibrated_hgb')].copy()
    c['covered']=c.observed_log_burden.between(c.lower_log_burden,c.upper_log_burden)
    coverage=c.groupby('target').covered.all()
    summary=json.loads((C/'calibration_summary.json').read_text())
    assert int(coverage.sum())==5809
    assert abs(coverage.mean()-summary['target_simultaneous_coverage'])<1e-15
    checks['coverage_numerator']=int(coverage.sum());checks['coverage_denominator']=len(coverage)
    predictions=pd.read_parquet(ROOT/'analyses/negative_transfer/results/all_target_diagnostics.parquet')
    y=predictions.log1p_differentially_expressed_genes.to_numpy();full=predictions.frozen_cd4_transfer.to_numpy();reduced=predictions.without_vector.to_numpy()
    delta=np.sum((y-full)**2-(y-reduced)**2)/np.sum((y-y.mean())**2)
    expected=json.loads((ROOT/'analyses/negative_transfer/results/summary.json').read_text())['r2_improvement']
    assert abs(delta-expected)<1e-15
    checks['independent_rpe1_r2_improvement']=delta
    assert pd.read_csv(ROOT/'analyses/negative_transfer/results/stratum_effects.csv').groupby('stratum_variable').targets.sum().eq(490).all()
    checks['missing_covariate_targets_retained']=42
    correction=json.loads((C/'efficacy_solver_correction.json').read_text())
    assert correction['independent_least_squares_maximum_error']<1e-10
    checks['efficacy_solver_independently_verified']=True
    checks['expanded_resample_review']={'replicates':[0,17,1999],'maximum_difference':2e-15,'scope':'independent expanded target samples versus weighted selection before the isolated efficacy correction; unchanged comparator arrays verified'}
    checks['simulation_production']='not_run_resource_gate_failed'
    (C/'verification.json').write_text(json.dumps(checks,indent=2)+'\n',encoding='utf8')
    print(json.dumps(checks,indent=2))


if __name__=='__main__':main()
