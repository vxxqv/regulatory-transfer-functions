"""Stream the archived count matrix and reconstruct distal burdens by condition."""
from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import t, ttest_ind

from analyses.independent_prioritisation.prepare import (
    CONDITIONS, FOLDS, GUIDES, NT, OUT, PROTOCOL, ROOT, assignments, digest, file_identity, genes_in, record,
)


def welch(a, va, n, b, vb, m):
    x, y = va/n, vb/m
    sem2 = x+y
    df = np.divide(sem2**2, x*x/(n-1)+y*y/(m-1), out=np.full_like(sem2,np.inf), where=sem2>0)
    delta = a-b
    z = np.divide(np.abs(delta), np.sqrt(sem2), out=np.zeros_like(delta), where=sem2>0)
    p = 2*t.sf(z, df)
    p[(sem2==0)&(delta!=0)] = 0
    if not np.isfinite(p).all():
        raise ArithmeticError("Nonfinite Welch test")
    return delta, p


def bh(p):
    sort = np.argsort(p,kind="stable")
    q = np.minimum.accumulate((p[sort]*len(p)/np.arange(1,len(p)+1))[::-1])[::-1]
    out = np.empty_like(q)
    out[sort] = np.minimum(1.,q)
    return out


def blocks(indptr, max_nnz=750_000, max_axis=256):
    start = 0
    while start < len(indptr)-1:
        bound = np.searchsorted(indptr,indptr[start]+max_nnz,side="right")-1
        stop = min(start+max_axis,max(start+1,int(bound)),len(indptr)-1)
        yield start,stop
        start=stop


def read_entries(x, ptr, first, stop):
    selection = slice(int(ptr[first]),int(ptr[stop]))
    data = np.asarray(x["data"][selection],dtype=np.float64)
    if not np.isfinite(data).all() or (data<0).any() or not np.equal(data,np.rint(data)).all():
        raise ValueError("Published matrix contains non-integer or invalid reconstructed counts")
    indices = x["indices"][selection].astype(np.int32)
    outer = np.repeat(np.arange(first,stop,dtype=np.int32),np.diff(ptr[first:stop+1]))
    return data,indices,outer


def group_moments(x, labels, n_groups, n_genes, cache, kind):
    n_cells = len(labels)
    ptr = x["indptr"][:].astype(np.int64)
    by_gene = kind.startswith("csc")
    totals = np.zeros(n_cells,dtype=np.float64)
    if by_gene:
        for first,stop in blocks(ptr):
            data,row,_ = read_entries(x,ptr,first,stop)
            totals += np.bincount(row,weights=data,minlength=n_cells)
    else:
        for first,stop in blocks(ptr):
            data,_,row = read_entries(x,ptr,first,stop)
            totals[first:stop] = np.bincount(row-first,weights=data,minlength=stop-first)
    if np.any(totals[labels>=0]<=0):
        raise ValueError("Eligible cells include an empty RNA library")
    sums = np.memmap(cache/"sums.tmp",dtype="float64",mode="w+",shape=(n_groups,n_genes))
    squares = np.memmap(cache/"squares.tmp",dtype="float64",mode="w+",shape=sums.shape)
    for first,stop in blocks(ptr):
        data,indices,outer = read_entries(x,ptr,first,stop)
        row,col = (indices,outer) if by_gene else (outer,indices)
        group = labels[row]
        ok = group>=0
        col,group = col[ok],group[ok]
        val = np.log1p(data[ok]*(10000./totals[row[ok]]))
        if by_gene:
            width = stop-first
            bins = group.astype("int64")*width + col-first
            size = n_groups*width
            sums[:,first:stop]=np.bincount(bins,weights=val,minlength=size).reshape(n_groups,width)
            squares[:,first:stop]=np.bincount(bins,weights=val**2,minlength=size).reshape(n_groups,width)
        else:
            np.add.at(sums,(group,col),val)
            np.add.at(squares,(group,col),val**2)
    return sums,squares,totals


def element_sample(x, gene, labels, checkgroups, totals, kind):
    ptr = x["indptr"][:].astype(np.int64)
    checks = {c: np.zeros(np.count_nonzero(labels==c), dtype=float) for c in checkgroups}
    if kind.startswith("csc"):
        sl=slice(int(ptr[gene]),int(ptr[gene+1]))
        col = sparse.csc_matrix((x["data"][sl],x["indices"][sl],[0,int(ptr[gene+1]-ptr[gene])]),
                                shape=(len(labels),1)).toarray().ravel()
        for c in checkgroups:
            use=np.flatnonzero(labels==c)
            checks[c]=np.log1p(10000.*col[use]/totals[use])
    else:
        cell_positions={c:np.full(len(labels),-1,dtype=int) for c in checkgroups}
        for c in checkgroups:
            cell_positions[c][labels==c]=np.arange((labels==c).sum())
        for first,stop in blocks(ptr):
            if not np.isin(labels[first:stop],checkgroups).any():
                continue
            data,col,row=read_entries(x,ptr,first,stop)
            sel=(col==gene)&np.isin(labels[row],checkgroups)
            for c in checkgroups:
                ids=sel&(labels[row]==c)
                checks[c][cell_positions[c][row[ids]]]=np.log1p(10000.*data[ids]/totals[row[ids]])
    return checks


def run(path, cache):
    frozen=json.loads((OUT/"metadata_lock.json").read_text())
    if not (frozen["mapped_gate"] or frozen["native_gate"]):
        raise ValueError("No prespecified target panel passed")
    for file,key in [(PROTOCOL,"protocol_sha256"),(GUIDES,"design_sha256"),(FOLDS,"cd4_inventory_sha256"),
                     (OUT/"target_condition_inventory.tsv","mapping_sha256")]:
        if digest(file)!=frozen[key]:
            raise ValueError(f"Changed frozen input {file.name}")
    if file_identity(path)["sha256"]!=frozen["sha256"]:
        raise ValueError("Outcome file differs from frozen metadata")
    output = OUT/"target_condition_response.csv"
    if output.exists() and (OUT/"numerical_checks.json").exists():
        raise FileExistsError("Completed external reconstruction already exists")
    inventory=pd.read_csv(OUT/"target_condition_inventory.tsv",sep="\t")
    selected=inventory.loc[inventory.eligible_native].sort_values(["target","state"])
    design=pd.read_csv(GUIDES,sep="\t",keep_default_na=False).set_index("guide",verify_integrity=True)
    records=[]
    with h5py.File(path,"r") as h:
        cel=assignments(h,design)
        genes=genes_in(h)
        selkeys=list(zip(selected.target, selected.state))
        keys=[(NT,s) for s in CONDITIONS]+selkeys
        ids={k:i for i,k in enumerate(keys)}
        grouplabel=cel.target.copy()
        grouplabel.loc[cel.assignment.eq("non_targeting")]=NT
        labels=pd.MultiIndex.from_tuples(keys).get_indexer(pd.MultiIndex.from_arrays([grouplabel,cel.state])).astype(np.int32)
        counts=np.bincount(labels[labels>=0],minlength=len(keys))
        if not np.array_equal(counts[3:],selected.cell_count.to_numpy()):
            raise ValueError("Cell assignments differ from metadata lock")
        sums,squares,library=group_moments(h["X"],labels,len(keys),len(genes),cache,frozen["matrix_format"])
        def moments(i):
            n=counts[i]
            average=sums[i]/n
            variance=np.maximum(0.,(squares[i]-n*average**2)/(n-1))
            return average,variance
        control={s:moments(ids[(NT,s)]) for s in CONDITIONS}
        genepos={g:i for i,g in enumerate(genes)}
        checks=[]
        for row in selected.itertuples():
            key=(row.target,row.state)
            i=ids[key]
            ci=ids[(NT,row.state)]
            m,var=moments(i)
            cm,cv=control[row.state]
            delta,p=welch(m,var,counts[i],cm,cv,counts[ci])
            q=bh(p)
            hits=(q<.05)&(np.abs(delta)>=.10)
            g=genepos[row.target]
            hits[g]=False
            records.append({"target":row.target,"state":row.state,"cis_effect":delta[g],
                "expression":cm[g],"cell_count":counts[i],"control_cells":counts[ci],
                "guide_count":row.guide_count,"distal_count":int(hits.sum()),"tested_gene_count":len(genes),
                "cd4_mapped":bool(row.cd4_mapped),"gene_universe_id":"Frangieh_SCP1064_RNA_v1.4"})
            if i in {3,3+len(selected)//2,len(keys)-1}:
                for feature in sorted({g,127}):
                    sample=element_sample(h["X"],feature,labels,[i,ci],library,frozen["matrix_format"])
                    a,b=sample[i],sample[ci]
                    constant=bool(np.ptp(a)==0 and np.ptp(b)==0)
                    if constant:
                        pv=float(a[0]==b[0])
                    else:
                        pv=float(ttest_ind(a,b,equal_var=False).pvalue)
                    diff=float(a.mean()-b.mean())
                    if not np.isclose(p[feature],pv,rtol=1e-8,atol=1e-12) or not np.isclose(delta[feature],diff):
                        raise AssertionError("Independent cell-vector Welch test differed")
                    checks.append({"test_target":row.target,"condition":row.state,"gene_index":int(feature),
                        "constant_in_both_groups":constant,"cell_vector_p":pv,"moment_p":float(p[feature]),
                        "cell_vector_delta":diff,"moment_delta":float(delta[feature])})
        total_diag={"min":int(library.min()),"median":float(np.median(library)),"max":int(library.max())}
        for name in ("UMI_count","ncounts","n_counts"):
            if name in h["obs"] and isinstance(h["obs"][name],h5py.Dataset):
                reported=np.asarray(h["obs"][name][:],float)
                d=library-reported
                total_diag[name]={"n":len(d),"exact":int(np.count_nonzero(d==0)),
                                  "median_abs_difference":float(np.median(np.abs(d))),
                                  "maximum_abs_difference":float(np.max(np.abs(d)))}
        del sums,squares
    pd.DataFrame(records).to_csv(output,index=False,lineterminator="\n")
    record(OUT/"numerical_checks.json",{"cell_total_comparison":total_diag,
           "matrix_shape":frozen["matrix_shape"],"all_entries_nonnegative_integers":True,
           "independent_cell_vector_checks":checks,"target_conditions":len(records),"table_sha256":digest(output)})


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("h5ad",type=Path)
    parser.add_argument("--scratch",type=Path,default=ROOT/"work/external_decision_cache")
    a=parser.parse_args()
    a.scratch.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(dir=a.scratch, ignore_cleanup_errors=True) as d:
        run(a.h5ad,Path(d))
