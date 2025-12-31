"""Render held-guide and held-condition comparisons from the frozen guide counts."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from analyses.validation_figures.style import settings, title, NAVY, TEAL, RUST, INK, FAINT, GREY

ROOT = Path(__file__).resolve().parents[2]
STATES = ["Rest", "Stim8hr", "Stim48hr"]
CAPTION = ("Zero counts across guides and experimental conditions. Of 4,399 targets with three aggregate CD4 "
           "measurements, 2,878 had the same two eligible guides at every state. The held state was omitted from "
           "both source measurements. (a) Proportion with zero detected distal genes in the held state by the number of "
           "zero counts in the other two states. Faint lines give individual state and guide directions. Bold lines "
           "give their unweighted means. (b) Difference in zero-call rate between targets with two source zeros and "
           "those with none, evaluated with the other guide. A and B are the two guides ordered by identifier within "
           "each target. (c) Equal-weight means over the six directions and their paired difference. Whiskers in b "
           "and c are percentile 95% intervals from 2,000 whole-target bootstrap samples. (d) Matched null "
           "distributions with common bins and count scale. The prespecified shuffle reassigns six outcomes "
           "together. The post hoc shuffle reassigns guide B across targets and uses each new pair in both "
           "directions. Each test uses 1,999 draws within cell-count and control-expression strata. Dots mark "
           "null means. The vertical line marks the observed 7.73-point difference. Two-sided P values use "
           "deviations from each null mean. All guides come from the same CD4 experiment.")


def build(root=ROOT):
    inputs = root/"analyses/paired_guide_validation/results"
    out = root/"figures/methodology_validation/fig09"
    data = root/"analyses/guide_figure/results"
    out.mkdir(parents=True,exist_ok=True)
    data.mkdir(parents=True,exist_ok=True)
    rates = pd.read_csv(inputs/"rates.csv")
    comp = pd.read_csv(inputs/"contrasts.csv")
    shuffles = pd.read_csv(inputs/"permutation_comparison.csv")
    draws = [pd.read_csv(inputs/f"{name}.csv").difference_pp.to_numpy()
             for name in ("matched_null", "reciprocal_null")]
    assert shuffles.scheme.tolist() == ["Outcome block", "Guide pair"]
    settings()
    fig = plt.figure(figsize=(12,7.6))
    a = fig.add_axes((.095,.605,.32,.27))
    b = fig.add_axes((.595,.605,.35,.27))
    c = fig.add_axes((.175,.183,.24,.235))
    d = fig.add_axes((.595,.183,.35,.235))
    for ax in [a,b,c,d]:
        ax.tick_params(pad=4)
    for name,col,mark in [("same guide",NAVY,"o"),("partner guide",TEAL,"s")]:
        sub = rates[rates.challenge.eq(name)]
        for _,grp in sub.groupby(["held_state","source_guide"]):
            a.plot(grp.zero_history,grp.rate_pc,color=col,linewidth=.8,alpha=.22,zorder=1)
        avg = sub.groupby("zero_history").rate_pc.mean()
        a.plot(avg.index,avg,color=col,marker=mark,linewidth=2.4,markersize=5.8,zorder=3)
    a.set(xticks=[0,1,2],xlim=(-.15,2.15),ylim=(0,85),yticks=[0,20,40,60,80],
          xlabel="Zero calls in the two source conditions",ylabel="Held zero calls (%)")
    bb = comp[(comp.comparison=="partner guide") & comp.held_state.isin(STATES)]
    for k,state in enumerate(STATES):
        for j,g in enumerate("AB"):
            r = bb[(bb.held_state==state) & (bb.source_guide==g)].iloc[0]
            y = 2-k+(.14 if j==0 else -.14)
            b.plot([r.ci_low_pp,r.ci_high_pp],[y,y],color=TEAL,lw=1.6)
            b.scatter(r.difference_pp,y,s=44,marker="o" if j==0 else "s",edgecolor=TEAL,
                      facecolor=TEAL if j==0 else "white",zorder=3)
    b.set(yticks=[2,1,0],yticklabels=["Rest","8 h","48 h"],ylim=(-.49,2.49),
          xlabel="Difference in zero calls (percentage points)")
    b.axvline(0,color=GREY,lw=.8,ls=":",zorder=0)
    cc=comp[comp.held_state.eq("All")].copy().set_index("comparison").loc[
        ["same guide","partner guide","partner minus same"]].reset_index()
    for y,(_,r),col in zip([2,1,0],cc.iterrows(),[NAVY,TEAL,INK],strict=True):
        c.plot([r.ci_low_pp,r.ci_high_pp],[y,y],color=col,lw=2)
        c.scatter(r.difference_pp,y,color=col,s=44,marker="D" if y==0 else "o",zorder=3)
    c.set(yticks=[2,1,0],yticklabels=["Same guide","Partner guide","Partner minus same"],ylim=(-.56,2.56),
          xlim=(-70,75),xticks=[-60,-30,0,30,60],xlabel="Difference (percentage points)")
    c.axvline(0,color=GREY,ls=":",lw=.8,zorder=0)
    edges = np.histogram_bin_edges(np.concatenate(draws), bins=28)
    frequencies = np.stack([np.histogram(values, bins=edges)[0] for values in draws])
    histograms, labels = [], []
    for test, freq, baseline in zip(shuffles.itertuples(), frequencies, [1.0, 0.13], strict=True):
        histograms.append(pd.DataFrame({"scheme":test.scheme, "bin_left_pp":edges[:-1],
                                        "bin_right_pp":edges[1:], "permutations":freq}))
        heights = baseline + 0.64 * freq / frequencies.max()
        d.stairs(heights, edges, baseline=baseline, fill=True, facecolor="#D9E5EA", edgecolor=NAVY, lw=1)
        d.plot(test.matched_mean_pp, baseline, "o", color=NAVY, markersize=5.5, zorder=4)
        labels.append(f"{test.scheme}\nP = {test.two_sided_p:.3f}")
    hist = pd.concat(histograms, ignore_index=True)
    d.axvline(shuffles.observed_pp.iloc[0], color=RUST, lw=1.75, zorder=3)
    d.set(xlabel="Partner-guide difference (percentage points)", ylim=(-.04,1.74),
          yticks=[1.18,.31], yticklabels=labels)
    d.tick_params(axis="y", length=0, labelsize=12, pad=6)
    d.spines["left"].set_visible(False)
    for ax,let,lab in [(a,"a","Zero calls across conditions"),(b,"b","Partner guide by held state"),
                       (d,"d","Matched permutation tests")]:
        title(fig,ax,let,lab,top=.027)
    fig.text(.095,.446,"c",weight="bold",fontsize=17)
    fig.text(.122,.446,"Guide identity",weight="bold",fontsize=15.5)
    handles=[Line2D([],[],color=NAVY,marker="o",label="Same guide"),Line2D([],[],color=TEAL,marker="s",label="Partner guide"),
             Line2D([],[],ls="",marker="o",color=TEAL,label="Source A"),Line2D([],[],ls="",marker="s",mec=TEAL,mfc="white",label="Source B"),
             Line2D([],[],color=NAVY,marker="o",ls="",label="Null mean"),Line2D([],[],color=RUST,label="Observed difference")]
    fig.legend(handles=handles,loc="lower center",ncol=3,bbox_to_anchor=(.5,.006),columnspacing=2.5,
               fontsize=11.5,handlelength=2.4)
    for label,frame in [("A",rates),("B",bb),("C",cc),("D",hist),("D_references",shuffles)]:
        frame.to_csv(data/f"figure9_{label}.csv",index=False,lineterminator="\n")
    stem=out/"fig09"
    fig.savefig(stem.with_suffix(".png"),dpi=600,metadata={"Author":"Vivaan Patni"})
    fig.savefig(stem.with_suffix(".svg"),metadata={"Creator":"Vivaan Patni","Date":None})
    fig.savefig(stem.with_suffix(".pdf"),metadata={"Author":"Vivaan Patni","CreationDate":None})
    (out/"caption.txt").write_text("Figure 9. "+CAPTION+"\n",encoding="utf8")
    plt.close(fig)


if __name__=="__main__":
    build()
