from analyses.independent_prioritisation.verify import verify
import json

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import ttest_ind

from analyses.independent_prioritisation.reconstruct import bh, group_moments, welch
from analyses.independent_prioritisation.prepare import CONDITIONS, GUIDES, OUT, digest
from analyses.independent_prioritisation.evaluate import paired_r2


def test_streamed_sparse_moments_match_dense_calculation(tmp_path):
    raw=np.array([[1,0,3,6],[0,0,1,4],[3,0,0,7],[0,2,3,0],[2,7,4,1],
                  [6,3,0,0],[0,0,2,1],[4,0,2,6]],dtype=float)
    labels=np.array([0,1,0,-1,1,0,1,1])
    dense=np.log1p(1e4*raw/raw.sum(1)[:,None])
    for kind in ["csc","csr"]:
        x=getattr(sparse,kind+"_matrix")(raw)
        store={k:getattr(x,k) for k in ("indptr","indices","data")}
        folder=tmp_path/kind
        folder.mkdir()
        a,b,total=group_moments(store,labels,2,len(raw.T),folder,kind)
        assert np.array_equal(total,raw.sum(1))
        for i in (0,1):
            assert np.allclose(a[i],dense[labels==i].sum(0))
            assert np.allclose(b[i],np.square(dense[labels==i]).sum(0))
        del a,b
    A,B=dense[labels==0],dense[labels==1]
    diff,p=welch(A.mean(0),A.var(0,ddof=1),len(A),B.mean(0),B.var(0,ddof=1),len(B))
    assert np.allclose(diff,A.mean(0)-B.mean(0))
    assert np.allclose(p,ttest_ind(A,B,axis=0,equal_var=False).pvalue)
    np.testing.assert_allclose(bh(np.array([.004,.018,.93])),[.012,.027,.93])


def test_prediction_contrast_counts_whole_targets():
    y=np.array([[0.,1.,0.],[1.,3.,2.],[0.,3.,1.]])
    r=y+.5
    h=y+.1
    w=np.array([0,2,1])
    copies=np.repeat(np.arange(3),w)
    p=paired_r2(y,r,h,w)
    numerator=((r[copies]-y[copies])**2-(h[copies]-y[copies])**2).sum()
    np.testing.assert_allclose(p,numerator/((y[copies]-y[copies].mean())**2).sum())


def test_study_control_and_target_denominators():
    meta=json.loads((OUT/"metadata_lock.json").read_text())
    guides=pd.read_csv(GUIDES,sep="\t")
    assert guides.guide.is_unique
    assert (guides.category=="non_targeting").sum()==379
    assert (guides.category=="intergenic").sum()==379
    assert meta["design_sha256"]==digest(GUIDES)
    inv=pd.read_csv(OUT/"target_condition_inventory.tsv",sep="\t")
    counts=pd.read_csv(OUT/"cell_assignments.csv")
    assert counts.cells.sum()==meta["matrix_shape"][0]
    assert inv.target.nunique()==meta["designed_targets"] and len(inv)==len(CONDITIONS)*inv.target.nunique()
    complete=inv.groupby("target").agg(complete=("eligible_row","all"),mapped=("cd4_mapped","all"))
    assert complete.complete.sum()==meta["complete_native_targets"]
    assert (complete.complete & complete.mapped).sum()==meta["complete_mapped_targets"]
    assert not meta["mapped_gate"] and meta["native_gate"]
    assert all(meta["control_cells"][s]>=500 for s in CONDITIONS)


def test_archived_independent_comparison():
    audit = verify()
    assert audit["independently_verified_selection_flags"] == 3618
    assert audit["bootstrap_quantiles_verified"]
    paired = pd.read_csv(OUT / "paired_contrasts.csv")
    native = paired.loc[(paired.panel=="native")&(paired.condition=="All")].set_index("comparison")
    assert native.loc["delta_r2","ci_high"] < 0
    assert native.loc["adjusted_selection_gain","ci_low"] < 0.1 < native.loc["adjusted_selection_gain","ci_high"]
