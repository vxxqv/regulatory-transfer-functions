"""Resolve interpretation checks from frozen rows without fitting models."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
C=ROOT/'analyses/response_calibration/results'
B=ROOT/'analyses/score_benchmark/results'


def main():
    targets=pd.read_csv(C/'target_coverage.csv')
    rows=[]
    groups=[('All targets',targets)] + [(f'{n} measured states',targets.loc[targets.states.eq(n)]) for n in [1,2,3]]
    groups += [(label,targets.loc[targets.flagged.eq(flag)]) for label,flag in [('Within support',False),('Outside support',True)]]
    for name,g in groups:
        n=len(g);p=g.covered.mean();z=1.959963984540054
        centre=(p+z*z/(2*n))/(1+z*z/n);half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
        rows.append({'group':name,'targets':n,'covered':int(g.covered.sum()),'coverage':p,'ci_low':centre-half,'ci_high':centre+half,'interval':'Wilson_target_binomial_descriptive'})
    pd.DataFrame(rows).to_csv(C/'coverage_diagnostics.csv',index=False)
    primary=pd.read_parquet(ROOT/'analyses/primary/results/transfer_phenotypes.parquet')
    selections=pd.read_parquet(B/'all_target_selections.parquet')
    null=pd.read_parquet(B/'matched_permutations.parquet')
    checks=[]
    for state in ['Rest','Stim8hr','Stim48hr']:
        cov=primary.loc[primary.culture_condition.ne(state)].groupby('target_contrast')[['cis_magnitude','target_baseMean']].mean()
        sets={m:selections.loc[(selections.held_state==state)&(selections.method==m)&selections.selected,'target'] for m in ['ridge','calibrated_hgb']}
        d=null.loc[null.held_state.eq(state),'difference']
        row={'held_state':state,'null_mean':d.mean(),'null_median':d.median(),'null_sd':d.std()}
        for col in cov:
            left,right=cov.loc[sets['ridge'],col],cov.loc[sets['calibrated_hgb'],col]
            row[col+'_standardised_difference']=(left.mean()-right.mean())/np.sqrt((left.var()+right.var())/2)
        checks.append(row)
    pd.DataFrame(checks).to_csv(B/'permutation_diagnostics.csv',index=False)
    tests=pd.read_csv(B/'state_permutation_tests.csv').rename(columns={'p_two_sided':'p_absolute_statistic'})
    tests.to_csv(B/'state_permutation_tests.csv',index=False)
    path=ROOT/'analyses/negative_transfer/results/summary.json';summary=json.loads(path.read_text())
    summary['feature_audit']='Source transfer features use CD4 only, alongside RPE1 cell count, control expression and on-target effect. Full-atlas CD4 representation is transductive with respect to target identity; the external readout is fitted within RPE1 target folds, not zero-shot.'
    path.write_text(json.dumps(summary,indent=2)+'\n')
    print(pd.DataFrame(rows).to_string(index=False))


if __name__=='__main__':main()
