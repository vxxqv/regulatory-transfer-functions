"""Assess prediction and selection in the independent three-condition screen."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from analyses.independent_prioritisation.prepare import CONDITIONS, OUT, digest, record
from analyses.score_benchmark.run_analysis import evaluate
from src.models.response_scoring import METHODS, crossfit


def fdr(values):
    p=np.asarray(values)
    order=np.argsort(p)
    result=np.empty_like(p)
    result[order]=np.minimum(1,np.minimum.accumulate((p[order]*len(p)/np.arange(1,len(p)+1))[::-1])[::-1])
    return result


def paired_r2(raw, ridge, candidate, w):
    mean=(raw*w[:,None]).sum()/(len(CONDITIONS)*w.sum())
    sst=(w[:,None]*(raw-mean)**2).sum()
    return np.nan if sst==0 else float((w[:,None]*((raw-ridge)**2-(raw-candidate)**2)).sum()/sst)


def compare_panel(data, panel, scores, folds, boot_n=2000, perm_n=1000):
    data=data.sort_values(["target","state"]).reset_index(drop=True)
    targets=sorted(data.target.unique())
    k=int(np.ceil(.1*len(targets)))
    def rect(f,col):
        return f.pivot(index="target",columns="state",values=col).loc[targets, CONDITIONS].to_numpy()
    cube=np.stack([rect(scores.loc[scores.method.eq(m)],"score") for m in METHODS])
    raw=np.log1p(rect(data,"distal_count"))
    rid=rect(scores.loc[scores.method.eq("ridge")],"prediction")
    candidate=rect(scores.loc[scores.method.eq("calibrated_hgb")],"prediction")
    scale=(raw-rid).std(axis=0,ddof=1)
    if (scale==0).any():
        raise ValueError("Constant adjusted held-condition outcome")
    adjusted=(raw-rid)/scale
    outcomes=np.stack([raw,adjusted],axis=2)
    n=len(targets)
    observed,selected=evaluate(cube,outcomes,np.ones(n))
    b=np.empty((boot_n,3,2))
    bp=np.empty(boot_n)
    rg=np.random.default_rng(20261205)
    for j in range(boot_n):
        weights=np.bincount(rg.integers(n,size=n),minlength=n)
        pick,_=evaluate(cube,outcomes,weights)
        b[j]=pick[3]-pick[5]
        bp[j]=paired_r2(raw,rid,candidate,weights)
    if not np.isfinite(b).all() or not np.isfinite(bp).all():
        raise ValueError("Undefined bootstrap contrast")
    contrasts=[]
    def item(name,condition,estimate,values):
        lo,hi=np.quantile(values,[.025,.975])
        contrasts.append({"panel":panel,"comparison":name,"condition":condition,"estimate":float(estimate),
                          "ci_low":lo,"ci_high":hi,"targets":n,"selected_per_condition":k,"bootstrap_n":boot_n})
    item("delta_r2","All",paired_r2(raw,rid,candidate,np.ones(n)),bp)
    for s,label in enumerate(CONDITIONS):
        item("raw_selection_gain",label,observed[3,s,0]-observed[5,s,0],b[:,s,0])
        item("adjusted_selection_gain",label,observed[3,s,1]-observed[5,s,1],b[:,s,1])
    for j,label in enumerate(["raw_selection_gain","adjusted_selection_gain"]):
        item(label,"All", (observed[3,:,j]-observed[5,:,j]).mean(),b[:,:,j].mean(axis=1))
    performance=[]
    calibration=[]
    selection=[]
    for j,m in enumerate(METHODS):
        group=scores.loc[scores.method.eq(m)]
        predicted=rect(group,"prediction")
        for h,state in enumerate([*CONDITIONS,"All"]):
            y,yhat=(raw[:,h],predicted[:,h]) if h<3 else (raw.ravel(),predicted.ravel())
            means=observed[j,h] if h<3 else observed[j].mean(axis=0)
            r2=1-((y-yhat)**2).sum()/((y-y.mean())**2).sum()
            performance.append({"panel":panel,"method":m,"condition":state,"r2":r2 if m!="raw" else np.nan,
                "mean_log_burden_selected":means[0],"mean_adjusted_burden_selected":means[1],"targets":n,"selected":k})
            if m!="raw":
                slope=float(np.cov(y,yhat,ddof=0)[0,1]/yhat.var()) if np.ptp(yhat)>1e-12 else np.nan
                calibration.append({"panel":panel,"method":m,"condition":state,"targets":n,"rows":len(y),
                    "observed_mean":float(y.mean()),"predicted_mean":float(yhat.mean()),"slope":slope,
                    "intercept":float(y.mean()-slope*yhat.mean())})
        for h,state in enumerate(CONDITIONS):
            selection.extend({"panel":panel,"method":m,"condition":state,"target":tar,"selected":bool(flag)}
                             for tar,flag in zip(targets,selected[j,:,h]))
    ci=scores.loc[scores.method.eq("calibrated_hgb")].copy()
    ci["covered"]=ci.observed_log_burden.between(ci.lower_log_burden,ci.upper_log_burden)
    ci["width"]=ci.upper_log_burden-ci.lower_log_burden
    coverage=[]
    for state,x in [("All",ci)]+[(s,ci.loc[ci.state.eq(s)]) for s in CONDITIONS]:
        by=x.groupby("target").covered.all()
        coverage.append({"panel":panel,"condition":state,"targets":len(by),"covered_targets":int(by.sum()),
                         "coverage":float(by.mean()),"mean_width":float(x.width.mean()),"rows":len(x),
                         "flagged_rows":int(x.support_status.ne("supported").sum())})
    cismean=abs(rect(data,"cis_effect"))
    expression=rect(data,"expression")
    null=[]
    null_tests=[]
    rng=np.random.default_rng(20261206)
    for h,state in enumerate(CONDITIONS):
        train=np.arange(3)!=h
        xc=pd.qcut(cismean[:,train].mean(1),5,labels=False,duplicates="drop")
        xe=pd.qcut(expression[:,train].mean(1),5,labels=False,duplicates="drop")
        if not np.isfinite(xc).all() or not np.isfinite(xe).all():
            raise ValueError("Unable to form the prespecified matching strata")
        labs=5*xc+xe
        strata=[np.flatnonzero(labs==x) for x in np.unique(labs)]
        w=(selected[3,:,h]-selected[5,:,h])/k
        delta=float(w@adjusted[:,h])
        results=[]
        for rep in range(perm_n):
            ix=np.arange(n)
            for s in strata:
                ix[s]=rng.permutation(s)
            value=float(w@adjusted[ix,h])
            results.append(value)
            null.append({"panel":panel,"condition":state,"iteration":rep,"contrast":value})
        null_tests.append({"panel":panel,"condition":state,"targets":n,"strata":len(strata),
                           "singletons":sum(len(s)==1 for s in strata),"null_mean":np.mean(results),
                           "observed":delta,"p_absolute":float((1+sum(abs(v)>=abs(delta) for v in results))/(perm_n+1))})
    for row,q in zip(null_tests,fdr([x["p_absolute"] for x in null_tests])):
        row["q_three_conditions"]=q
    boot={"delta_r2":bp,"raw_selection_gain":b[:,:,0],"adjusted_selection_gain":b[:,:,1]}
    return {"all_scores": scores.assign(panel=panel), "folds":folds.assign(panel=panel),
            "all_selections":pd.DataFrame(selection),"method_performance":pd.DataFrame(performance),
            "paired_contrasts":pd.DataFrame(contrasts),"coverage":pd.DataFrame(coverage),
            "calibration":pd.DataFrame(calibration),"matched_null":pd.DataFrame(null),
            "matched_tests":pd.DataFrame(null_tests)},boot


def main(destination=OUT, frozen_scores=False):
    start=time.perf_counter()
    destination.mkdir(parents=True, exist_ok=True)
    if (destination/"decision.json").exists():
        raise FileExistsError("Completed external evaluation already exists")
    lock=json.loads((OUT/"metadata_lock.json").read_text())
    obs=OUT/"target_condition_response.csv"
    if digest(obs)!=json.loads((OUT/"numerical_checks.json").read_text())["table_sha256"]:
        raise ValueError("External response table changed")
    data=pd.read_csv(obs)
    frames={}
    draws={}
    decisions={}
    for panel,gate in [("mapped",lock["mapped_gate"]),("native",lock["native_gate"])]:
        if not gate:
            decisions[panel]={"decision":"below_minimum_complete_targets", "minimum_targets":100,
                              "eligible_targets":lock["complete_"+panel+"_targets"]}
            continue
        run=data.loc[data.cd4_mapped] if panel=="mapped" else data
        ordered=run.sort_values(['target','state']).reset_index(drop=True)
        if frozen_scores:
            scores=pd.read_parquet(OUT/"all_scores.parquet",filters=[("panel","=",panel)])
            folds=pd.read_csv(OUT/"folds.csv").query("panel==@panel")
        else:
            scores,folds=crossfit(ordered,folds=10,seed=20261205)
        results,boot=compare_panel(ordered,panel,scores,folds)
        for k,v in boot.items():
            draws[panel+"_"+k]=v
        for k,v in results.items():
            frames.setdefault(k,[]).append(v)
        est=results["paired_contrasts"].query("condition == 'All'").set_index("comparison")
        p=est.loc["delta_r2"]
        s=est.loc["adjusted_selection_gain"]
        decisions[panel]={"targets":int(run.target.nunique()),"all_three_conditions":True,
           "prediction_improvement_established":bool(p.ci_low>0),
           "prediction_improvement_contradicted":bool(p.ci_high<0),
           "decision_gain_below_practical_margin":bool(s.ci_high<.10),
           "decision_direction_reversed":bool(s.ci_high<0),
           "gain_above_practical_margin":bool(s.ci_low>.10),
           "joint_prediction_and_selection_pattern_replicated":bool(p.ci_low>0 and s.ci_high<.10)}
    for k,parts in frames.items():
        result=pd.concat(parts,ignore_index=True)
        if k in {"all_scores","all_selections","matched_null"}:
            result.to_parquet(destination/(k+".parquet"),index=False)
        else:
            result.to_csv(destination/(k+".csv"),index=False,lineterminator="\n")
    np.savez_compressed(destination/"paired_draws.npz",**draws)
    record(destination/"decision.json",{"study":"SCP1064","assay":"patient-derived melanoma CRISPR knockout",
           "score_fit":"within-study target cross-fitting", "seconds":round(time.perf_counter()-start,3),
           "panels":decisions})


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--frozen-scores",action="store_true",help="Reuse the archived target-held-out fits")
    parser.add_argument("--output",type=Path,default=OUT,help="Destination for evaluation outputs")
    args=parser.parse_args()
    main(args.output,args.frozen_scores)
