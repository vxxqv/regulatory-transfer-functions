"""Repair the unregularised comparator without repeating other fits."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score
from src.models.response_scoring import cd4_table,prepare,estimator
from analyses.score_benchmark.run_analysis import weighted_percentile,STATES,METHODS

ROOT=Path(__file__).resolve().parents[2]
C=ROOT/'analyses/response_calibration/results'
B=ROOT/'analyses/score_benchmark/results'


def calculate(scores,outcomes,weights):
    ranks=np.column_stack([weighted_percentile(scores[:,h],weights) for h in range(3)])
    selected=np.zeros((len(weights),3)); means=np.empty((3,2));budget=int(np.ceil(weights.sum()*.1))
    for h in range(3):
        order=np.lexsort((np.arange(len(weights)),ranks[:,np.arange(3)!=h].mean(axis=1)))
        allocated=np.minimum(weights[order],np.maximum(0,budget-np.r_[0,np.cumsum(weights[order])[:-1]]))
        selected[order,h]=allocated;means[h]=allocated@outcomes[order,h]/budget
    return means,selected


def main():
    lock=C/'efficacy_solver_correction.json'
    prior = json.loads(lock.read_text()) if lock.exists() else None
    if prior and prior['independent_least_squares_maximum_error'] <= 1e-10:
        raise SystemExit('Verified correction already applied.')
    p=pd.read_parquet(C/'all_method_scores.parquet');other=p.loc[p.method.ne('efficacy')].copy()
    original=pd.read_parquet(ROOT/'analyses/primary/results/transfer_phenotypes.parquet')
    f=prepare(cd4_table(original));pred=np.zeros(len(f));independent_error=[]
    for train,test in GroupKFold(10).split(f,groups=f.target):
        model=estimator('efficacy',20261205,0.).fit(f.iloc[train],f.outcome.iloc[train])
        pred[test]=model.predict(f.iloc[test])
        x=model.named_steps['prepare'].transform(f.iloc[train]);xt=model.named_steps['prepare'].transform(f.iloc[test])
        independent=np.column_stack([np.ones(len(xt)),xt])@np.linalg.lstsq(np.column_stack([np.ones(len(x)),x]),f.outcome.iloc[train],rcond=None)[0]
        independent_error.append(float(np.max(np.abs(pred[test]-independent))))
    assert max(independent_error) <= 1e-10, 'Solver failed independent least-squares verification'
    mask=p.method.eq('efficacy');rows=p.loc[mask,'row'].to_numpy();old=p.loc[mask,'prediction'].to_numpy()
    p.loc[mask,'prediction']=pred[rows]
    p.loc[mask,'residual']=p.loc[mask,'observed_log_burden'].to_numpy()-pred[rows]
    p.loc[mask,'score']=p.loc[mask,'residual']
    pd.testing.assert_frame_equal(other,p.loc[~mask],check_exact=True)
    p.to_parquet(C/'all_method_scores.parquet',index=False)
    metrics=pd.read_csv(C/'prediction_metrics.csv');m=metrics.method.eq('efficacy');y=f.outcome.to_numpy()
    metrics.loc[m,['r2','mean_error','rmse']]=[r2_score(y,pred),np.mean(pred-y),np.sqrt(np.mean((pred-y)**2))]
    metrics.to_csv(C/'prediction_metrics.csv',index=False)
    bins=pd.read_csv(C/'calibration_bins.csv');bins=bins.loc[bins.method.ne('efficacy')]
    g=p.loc[mask].copy();g['bin']=pd.qcut(g.prediction,10,duplicates='drop').astype(str)
    new=[]
    for label,v in g.groupby('bin'):
        new.append({'method':'efficacy','bin':label,'observations':len(v),'predicted_mean':v.prediction.mean(),'observed_mean':v.observed_log_burden.mean(),'targets':v.target.nunique()})
    pd.concat([bins,pd.DataFrame(new)],ignore_index=True).to_csv(C/'calibration_bins.csv',index=False)
    targets=np.array(sorted(g.groupby('target').state.nunique().loc[lambda s:s.eq(3)].index))
    scores=g.pivot(index='target',columns='state',values='score').loc[targets,STATES].to_numpy()
    raw=p.loc[p.method.eq('raw')].pivot(index='target',columns='state',values='observed_log_burden').loc[targets,STATES].to_numpy()
    ridge=p.loc[p.method.eq('ridge')].pivot(index='target',columns='state',values='residual').loc[targets,STATES].to_numpy();ridge/=ridge.std(axis=0,ddof=1)
    outcomes=np.stack([raw,ridge],axis=2)
    archive=np.load(B/'paired_bootstrap.npz');boot=archive['estimates'];observed=archive['observed']
    protected=boot[:,[0,1,3,4,5]].copy();rng=np.random.default_rng(20261205)
    observed[2],selected=calculate(scores,outcomes,np.ones(len(targets)))
    for b in range(2000):
        weights=np.bincount(rng.integers(len(targets),size=len(targets)),minlength=len(targets))
        boot[b,2]=calculate(scores,outcomes,weights)[0]
    assert np.array_equal(protected,boot[:,[0,1,3,4,5]])
    np.savez_compressed(B/'paired_bootstrap.npz',estimates=boot,observed=observed)
    performance=pd.read_csv(B/'held_state_performance.csv')
    for h,state in enumerate(STATES):
        for k,metric in enumerate(['log_burden','ridge_adjusted_burden']):
            mask=(performance.method=='efficacy')&(performance.held_state==state)&(performance.metric==metric)
            performance.loc[mask,['estimate','ci_low','ci_high']]=[observed[2,h,k],*np.quantile(boot[:,2,h,k],[.025,.975])]
    performance.to_csv(B/'held_state_performance.csv',index=False)
    selections=pd.read_parquet(B/'all_target_selections.parquet')
    for h,state in enumerate(STATES):
        mask=(selections.method=='efficacy')&(selections.held_state==state)
        values=pd.Series(selected[:,h].astype(bool),index=targets)
        selections.loc[mask,'selected']=selections.loc[mask,'target'].map(values).to_numpy()
    selections.to_parquet(B/'all_target_selections.parquet',index=False)
    differences=pd.read_csv(B/'paired_method_differences.csv')
    ref=selections.loc[selections.method.eq('ridge')].pivot(index='target',columns='held_state',values='selected').loc[targets,STATES].to_numpy(float)
    overlap=np.mean(np.sum(np.abs(selected-ref),axis=0)/880)
    for k,metric in enumerate(['log_burden','ridge_adjusted_burden']):
        values=(boot[:,3,:,k]-boot[:,2,:,k]).mean(axis=1)
        mask=(differences.method=='efficacy')&(differences.metric==metric)
        differences.loc[mask,['improvement','ci_low','ci_high','fraction_selected_different_from_ridge']]=[(observed[3,:,k]-observed[2,:,k]).mean(),*np.quantile(values,[.025,.975]),overlap]
    differences.to_csv(B/'paired_method_differences.csv',index=False)
    lock.write_text(json.dumps({'reason':'Independent review detected rank-deficient alpha-zero solver; dropping one reference-state column and using SVD gives the intended full-rank least-squares estimand. SVD alone failed verification and was not accepted. No model or threshold selection changed.',
        'date':'2026-12-05','maximum_prediction_correction':float(np.max(np.abs(old-pred[rows]))),
        'independent_least_squares_maximum_error':max(independent_error),'other_prediction_and_bootstrap_arrays_unchanged':True,
        'unsuccessful_svd_only_verification_error':prior['independent_least_squares_maximum_error'] if prior else None,
        'historical_models_refit':False,'corrected_model_fits':10,'simulation_production_still_unrun':True,
        'updated_code_sha256':hashlib.sha256((ROOT/'src/models/response_scoring.py').read_bytes()).hexdigest()},indent=2)+'\n')
    print(lock.read_text())


if __name__=='__main__':main()
