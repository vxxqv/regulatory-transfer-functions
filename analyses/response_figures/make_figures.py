"""Source-linked diagnostic figures from frozen comparison outputs."""
from pathlib import Path
import json
import hashlib
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import LogNorm

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'figures/methodology'
DATA = ROOT/'analyses/response_figures/results'
COLORS = ['#0072B2', '#D55E00', '#009E73']
STATES = ['Rest', 'Stim8hr', 'Stim48hr']
STATE_LABELS = ['Rest', '8 hours', '48 hours']
METHODS = ['raw','state','efficacy','ridge','historical_hgb','calibrated_hgb']
LABELS = ['Raw burden','State adjustment','Efficacy adjustment','Ridge','Historical boosting','Calibrated boosting']
SOURCES = []
FORCE = {int(x) for x in sys.argv[1:]}
plt.rcParams.update({'font.family':'Arial','font.size':12,'axes.titlesize':14,'axes.titleweight':'bold',
                     'axes.labelsize':12,'xtick.labelsize':12,'ytick.labelsize':12,'axes.spines.top':False,
                     'axes.spines.right':False,'axes.linewidth':.7,'lines.linewidth':1.2,
                     'legend.frameon':False,'pdf.fonttype':42,'svg.fonttype':'none','figure.facecolor':'white'})


def load(path):
    p = ROOT/path
    payload=p.read_bytes()
    normalization='binary' if p.suffix=='.parquet' else 'lf_utf8'
    if normalization=='lf_utf8':payload=payload.replace(b'\r\n',b'\n')
    SOURCES.append({'path':path,'sha256':hashlib.sha256(payload).hexdigest(),'hash_normalization':normalization})
    return pd.read_parquet(p) if p.suffix=='.parquet' else pd.read_csv(p)


def panel_data(number, panel, frame):
    frame.to_csv(DATA/f'figure{number}_{panel}.csv', index=False)


def setup():
    fig, axes = plt.subplots(2,2,figsize=(11.4,10.4))
    fig.subplots_adjust(left=.18,right=.98,top=.94,bottom=.15,hspace=.65,wspace=.90)
    return fig, axes.ravel()


def title(ax, letter, text):
    ax.set_title(letter.lower()+'   '+text, loc='left',pad=13)
    ax.tick_params(length=3)


def save(fig, number, caption, legend=None):
    folder = OUT/f'fig{number:02}'
    if number not in FORCE and all((folder/f'fig{number:02}.{ext}').exists() for ext in ['png','pdf','svg']):
        plt.close(fig)
        return
    if legend:
        handles = [Line2D([0],[0],color=c,marker='o',lw=1,ms=4,label=l) for c,l in legend]
        fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.53,.018),ncol=min(3,len(handles)),fontsize=12)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    errors = []
    for ax in fig.axes:
        ticks = [t.label1 for t in ax.xaxis.get_major_ticks() if min(ax.get_xlim()) <= t.get_loc() <= max(ax.get_xlim())]
        ticks += [t.label1 for t in ax.yaxis.get_major_ticks() if min(ax.get_ylim()) <= t.get_loc() <= max(ax.get_ylim())]
        for item in [ax.title, ax._left_title, ax.xaxis.label, ax.yaxis.label,*ticks]:
            if not item.get_visible() or not item.get_text(): continue
            box = item.get_window_extent(renderer)
            if box.x0 < 0 or box.y0 < 0 or box.x1 > fig.bbox.width or box.y1 > fig.bbox.height:
                errors.append(item.get_text())
    assert not errors, errors
    folder.mkdir(parents=True,exist_ok=True)
    for ext in ['png','pdf','svg']:
        fig.savefig(folder/f'fig{number:02}.{ext}',dpi=600,metadata={'Creator':'Vivaan Patni'} if ext!='png' else {'Author':'Vivaan Patni'})
    svg=(folder/f'fig{number:02}.svg').read_text()
    assert '<image' not in svg, 'Unexpected raster layer'
    (folder/'caption.txt').write_text(caption+'\n',encoding='utf-8')
    plt.close(fig)


def main():
    OUT.mkdir(parents=True,exist_ok=True); DATA.mkdir(parents=True,exist_ok=True)
    primary=load('analyses/primary/results/transfer_phenotypes.parquet')
    scores=load('analyses/response_calibration/results/all_method_scores.parquet')
    metrics=load('analyses/response_calibration/results/prediction_metrics.csv')
    stability=load('analyses/primary/results/transfer_stability_summary.csv')
    fig,axes=setup()
    a=primary[['cis_magnitude','log1p_n_downstream','culture_condition','target_contrast']]
    for state,color in zip(STATES,COLORS):
        x=a.loc[a.culture_condition.eq(state)]
        axes[0].scatter(x.cis_magnitude,x.log1p_n_downstream,s=2,alpha=.18,color=color,lw=0)
    axes[0].set(xlabel='Absolute reported cis effect',ylabel='log(1 + distal gene count)')
    title(axes[0],'A','Perturbation and response');panel_data(1,'A',a)
    for state,color in zip(STATES,COLORS):
        values=np.sort(primary.loc[primary.culture_condition.eq(state),'transfer_residual'])
        axes[1].plot(values,np.arange(1,len(values)+1)/len(values),color=color)
    axes[1].axvline(0,c='.65',lw=.7,ls=':');axes[1].set(xlabel='Cross-fitted response residual',ylabel='Cumulative fraction')
    title(axes[1],'B','Adjusted response');panel_data(1,'B',primary[['target_contrast','culture_condition','transfer_residual']])
    m=metrics.set_index('method').reindex(METHODS[1:]); ypos=np.arange(len(m))
    axes[2].barh(ypos,m.r2,color='#75808A',height=.55)
    axes[2].set(yticks=ypos,yticklabels=LABELS[1:],xlabel='Target-held-out prediction R²');axes[2].invert_yaxis();axes[2].axvline(0,c='.7',lw=.7)
    title(axes[2],'C','Burden prediction');panel_data(1,'C',m.reset_index())
    s=stability.loc[stability.metric.isin(['buffered_rank_retention','amplified_rank_retention','buffered_fixed_retention','amplified_fixed_retention'])].copy()
    positions=np.arange(4)
    axes[3].errorbar(s.estimate,positions,xerr=[s.estimate-s.ci_low,s.ci_high-s.estimate],fmt='o',c='#404040',capsize=2)
    axes[3].set(yticks=positions,yticklabels=['Buffered rank','Amplified rank','Buffered cutoff','Amplified cutoff'],xlabel='Fraction retained after shrinkage',xlim=(0,1));axes[3].invert_yaxis()
    title(axes[3],'D','Rank and cutoff stability');panel_data(1,'D',s)
    save(fig,1,'Figure 1. Distal response scoring and its interpretation. (A) All 15,807 target-state observations across 6,105 targets; translucent points retain every observation. (B) Historical residuals are log significant-gene burden minus the target-held-out expectation; they are not causal transfer coefficients. (C) Prediction R² uses the same ten target folds. Historical predictions are reused without refitting. Calibrated boosting is experimental because known-truth validation did not pass the resource gate. (D) The separate degree-adjusted target-level stability sensitivity has 611 targets in each unshrunken tail. Shrinkage retains 187 buffered and 202 amplified targets beyond those fixed cutoffs; rank-defined tails use re-estimated cutoffs. These are not the primary target-state classes. Bars are target-bootstrap 95% intervals conditional on those outputs. Colors identify measured states, not individual-cell trajectories.',list(zip(COLORS,STATE_LABELS)))

    fig,axes=setup();bins=load('analyses/response_calibration/results/calibration_bins.csv')
    selected=['ridge','historical_hgb','calibrated_hgb']
    for method,color in zip(selected,COLORS):
        b=bins.loc[bins.method.eq(method)].sort_values('predicted_mean')
        axes[0].plot(b.predicted_mean,b.observed_mean,'o-',ms=3,color=color)
    axes[0].plot([0,4],[0,4],c='.7',ls=':',lw=.8);axes[0].set(xlabel='Mean predicted log burden',ylabel='Mean observed log burden')
    title(axes[0],'A','Prediction calibration');panel_data(2,'A',bins)
    c=scores.loc[scores.method.eq('calibrated_hgb')].copy()
    width=c.upper_log_burden-c.lower_log_burden
    axes[1].hist(width,bins=30,color='#009E73',alpha=.75);axes[1].set(xlabel='95% interval width (log burden)',ylabel='Target-state observations')
    title(axes[1],'B','Interval width');panel_data(2,'B',c[['target','state','lower_log_burden','upper_log_burden']])
    summary=json.loads((ROOT/'analyses/response_calibration/results/calibration_summary.json').read_text())
    est=summary['target_simultaneous_coverage'];lo=summary['coverage_target_bootstrap_low'];hi=summary['coverage_target_bootstrap_high']
    coverage=load('analyses/response_calibration/results/coverage_diagnostics.csv').iloc[:4]
    axes[2].errorbar(coverage.coverage,np.arange(4),xerr=[coverage.coverage-coverage.ci_low,coverage.ci_high-coverage.coverage],fmt='o',color='#009E73',capsize=3)
    axes[2].axvline(.95,c='.55',ls=':',lw=1);axes[2].set(yticks=np.arange(4),yticklabels=['All targets','1 measured state','2 measured states','3 measured states'],xlim=(.92,1),ylim=(3.5,-.5),xlabel='Target-level simultaneous coverage')
    title(axes[2],'C','Target coverage');panel_data(2,'C',coverage)
    flags=c.groupby('state',sort=False).outside_support.agg(['sum','size']).reindex(STATES)
    axes[3].bar(np.arange(3),flags['sum']/flags['size'],color='#75808A',width=.55)
    axes[3].set(xticks=np.arange(3),xticklabels=STATE_LABELS,ylabel='Fraction outside training support',ylim=(0,max(.1,(flags['sum']/flags['size']).max()*1.2)))
    title(axes[3],'D','Support limits');panel_data(2,'D',flags.reset_index())
    save(fig,2,'Figure 2. Calibration of the experimental score. (A) Predictions are grouped into within-method deciles; these descriptive bins contain all 15,807 observations. (B) Split-conformal interval widths are reported in log significant-gene burden units. (C) An interval covers a target only when every available state is covered. Coverage is 95.15% across 6,105 targets and 97.88%, 95.69% and 94.54% across the 802, 904 and 4,399 targets with one, two and three measured states. Displayed intervals are descriptive 95% Wilson target-binomial intervals. The dotted line is 95% nominal coverage. Calibration uses targets separate from fitting and test targets, assuming exchangeability; conditional coverage is not guaranteed. These intervals quantify predictive residual spread, not cis measurement error or causal uncertainty. (D) Outside-support flags use the frozen training 1st and 99th percentiles of model covariates; all flagged observations are retained. A timing-only simulation pilot permitted 23 repetitions below the required 40, so no known-truth production comparisons were run. Apparent real-data coverage does not resolve that validation gap.',list(zip(COLORS,['Ridge','Historical boosting','Calibrated boosting'])))

    fig,axes=setup();performance=load('analyses/score_benchmark/results/held_state_performance.csv');diff=load('analyses/score_benchmark/results/paired_method_differences.csv')
    for panel,metric,label in [(0,'log_burden','Held-state log burden'),(1,'ridge_adjusted_burden','Held-state adjusted burden (SD)')]:
        p=performance.loc[performance.metric.eq(metric)]
        for h,(state,color) in enumerate(zip(STATES,COLORS)):
            d=p.loc[p.held_state.eq(state)].set_index('method').reindex(METHODS)
            y=np.arange(6)+(h-1)*.18
            axes[panel].errorbar(d.estimate,y,xerr=[d.estimate-d.ci_low,d.ci_high-d.estimate],fmt='o',ms=3,color=color,capsize=1.5)
        axes[panel].set(yticks=np.arange(6),yticklabels=LABELS,xlabel=label,ylim=(5.5,-.5));panel_data(3,'AB'[panel],p)
    title(axes[0],'A','Held-state burden');title(axes[1],'B','Held-state adjusted burden')
    d=diff.loc[diff.metric.eq('ridge_adjusted_burden')].set_index('method').reindex(METHODS)
    axes[2].errorbar(d.improvement,np.arange(6),xerr=[d.improvement-d.ci_low,d.ci_high-d.improvement],fmt='o',ms=4,color='#404040',capsize=2)
    axes[2].axvline(0,c='.6',lw=.8);axes[2].axvline(.1,c='.65',ls=':',lw=.8)
    axes[2].set(yticks=np.arange(6),yticklabels=LABELS,xlabel='Improvement over ridge (SD)',xlim=(-.14,.12),ylim=(5.5,-.5));title(axes[2],'C','Paired method differences');panel_data(3,'C',d.reset_index())
    axes[3].barh(np.arange(6),1-d.fraction_selected_different_from_ridge,color='#75808A',height=.55)
    axes[3].set(yticks=np.arange(6),yticklabels=LABELS,xlabel='Selected-target overlap with ridge',xlim=(0,1),ylim=(5.5,-.5));title(axes[3],'D','Selection agreement');panel_data(3,'D',d.reset_index())
    save(fig,3,'Figure 3. Comparative prioritisation in 4,399 complete-state targets. For each held state, 440 targets are selected by their mean within-state score percentile in the other two states. (A) Held-state raw log burden. (B) Separately cross-fitted ridge residual divided by its held-state standard deviation. This reference defines an adjusted diagnostic outcome rather than latent biological truth. (C) Ridge-selected minus method-selected adjusted burden averaged over the three states. Positive values favor the labelled method; the dotted line marks the frozen 0.10-SD practical margin. (D) Mean selected-target overlap with ridge. All intervals use 2,000 paired target bootstraps, recomputing ranks and selections within each sample while retaining frozen predictions. Neither boosted score improved this task. The state is withheld from target selection, not from nuisance-model training on other targets. Candidate comparisons remain exploratory because the simulation gate was unmet. Matched-covariate permutation tests did not establish additional information (corrected P = 0.5784, 0.5874 and 0.5784).',list(zip(COLORS,STATE_LABELS)))

    fig,axes=setup();f=load('analyses/negative_transfer/results/all_target_diagnostics.parquet');strata=load('analyses/negative_transfer/results/stratum_effects.csv');influence=load('analyses/negative_transfer/results/target_influence.csv');cal=load('analyses/negative_transfer/results/calibration.csv')
    y=f.log1p_differentially_expressed_genes
    for column,color in [('frozen_cd4_transfer',COLORS[0]),('without_vector',COLORS[1])]:
        axes[0].scatter(y,f[column],s=8,alpha=.3,c=color,lw=0)
    limits=[min(y.min(),f.frozen_cd4_transfer.min(),f.without_vector.min()),max(y.max(),f.frozen_cd4_transfer.max(),f.without_vector.max())]
    axes[0].plot([y.min(),y.max()],[y.min(),y.max()],c='.6',ls=':',lw=.7);axes[0].set(xlabel='Observed RPE1 log burden',ylabel='Target-held-out prediction',xlim=(y.min()-.3,y.max()+.3),ylim=(limits[0]-.5,limits[1]+.5));title(axes[0],'A','Full and reduced predictions');panel_data(4,'A',f)
    values=np.sort(f.squared_error_improvement)
    axes[1].plot(values,np.arange(1,len(values)+1)/len(values),color='#0072B2');axes[1].axvline(0,c='.6',lw=.8);axes[1].set_xscale('symlog',linthresh=.2)
    axes[1].set_xticks([-10,-1,0,1,10,100],labels=['-10','-1','0','1','10','100']);axes[1].minorticks_off()
    axes[1].set(xlabel='Squared-error improvement',ylabel='Cumulative target fraction');title(axes[1],'B','Benefit across every target');panel_data(4,'B',f[['target_gene','squared_error_improvement']])
    d=strata.loc[strata.stratum_variable.eq('cis_quartile')].sort_values('quartile')
    labels=['Unavailable' if q==0 else f'Quartile {int(q)}' for q in d.quartile]
    axes[2].errorbar(d.mse_improvement,np.arange(len(d)),xerr=[d.mse_improvement-d.ci_low,d.ci_high-d.mse_improvement],fmt='o',c='#D55E00',capsize=2)
    axes[2].axvline(0,c='.6',lw=.8);axes[2].set(yticks=np.arange(len(d)),yticklabels=labels,xlabel='Mean squared-error improvement',ylim=(len(d)-.5,-.5));title(axes[2],'C','Cis-strength strata');panel_data(4,'C',d)
    axes[3].hist(influence.leave_one_target_r2_improvement,bins=30,color='#009E73',alpha=.8)
    axes[3].axvline(0,c='.6',lw=.8);axes[3].set(xlabel='Leave-one-target R² improvement',ylabel='Omitted targets');title(axes[3],'D','Target influence');panel_data(4,'D',influence)
    save(fig,4,'Figure 4. Negative transfer from the CD4 vector feature block in the inspected RPE1 benchmark. All panels reuse frozen predictions for 490 targets without refitting. (A) Predictions from the full model and its vector ablation. (B) Positive paired squared-error differences favor removing vectors; 252 targets improve and 238 worsen. (C) Fixed cis-strength quartiles and the 42 targets with unavailable cis covariates. Bars are paired target-bootstrap 95% intervals within each stratum. (D) Leave-one-target R² improvements remain positive (0.0462-0.1267), although effect size is sensitive to individual targets. Overall R² increases from 0.0714 to 0.1909, difference 0.1196 (95% interval 0.0150-0.2936). This is development evidence with target-held-out external readout fitting, not zero-shot prediction or untouched confirmation. The analysis identifies predictive negative transfer and does not establish its biological cause.',[(COLORS[0],'Full model'),(COLORS[1],'Without vectors')])

    fig,axes=setup();pairs=load('analyses/vectors/results/context_rerouting_pairs.parquet');comp=load('analyses/vectors/results/composition_sensitivity_summary.csv')
    valid=pairs.loc[pairs.pair_evaluable & pairs.module_js_divergence.notna() & pairs.absolute_log2_gain_ratio.notna()]
    axes[0].scatter(valid.absolute_log2_gain_ratio,valid.module_js_divergence,s=3,color='#0072B2',alpha=.15,lw=0)
    axes[0].set(xlabel=r'Absolute $\log_{2}$ response-gain ratio',ylabel='Module Jensen-Shannon divergence');title(axes[0],'A','Magnitude and composition');panel_data(5,'A',valid)
    counts=pairs.groupby(['left_state','right_state']).pair_evaluable.agg(['sum','size']).reindex([('Rest','Stim8hr'),('Rest','Stim48hr'),('Stim8hr','Stim48hr')]).reset_index()
    x=np.arange(len(counts));axes[1].bar(x,counts['sum'],color='#0072B2',width=.55);axes[1].bar(x,counts['size']-counts['sum'],bottom=counts['sum'],color='#D0D0D0',width=.55)
    axes[1].set(xticks=x,xticklabels=['Rest to\n8 h','Rest to\n48 h','8 to\n48 h'],ylabel='Matched target-state pairs');title(axes[1],'B','Composition denominator');panel_data(5,'B',counts)
    d=comp.iloc[1:]
    axes[2].errorbar(d.observed_minus_null_median,np.arange(3),xerr=[d.observed_minus_null_median-d.cluster_bootstrap_ci_low,d.cluster_bootstrap_ci_high-d.observed_minus_null_median],fmt='o',color='#009E73',capsize=2)
    axes[2].axvline(0,c='.6',lw=.8);axes[2].set(yticks=np.arange(3),yticklabels=['Rest to 8 h','Rest to 48 h','8 to 48 h'],xlabel='Aitchison distance minus cross-target null',xlim=(-.45,.03),ylim=(2.5,-.5));title(axes[2],'C','Matched-target identity');panel_data(5,'C',d)
    v=valid.response_cosine.dropna().to_numpy()
    axes[3].hist(v,bins=40,color='#0072B2',alpha=.75);axes[3].axvline(0,c='.6',ls=':',lw=.8);axes[3].set(xlabel='Signed response-vector cosine',ylabel='Evaluable matched pairs');title(axes[3],'D','Signed programme similarity');panel_data(5,'D',valid[['target_contrast','left_state','right_state','response_cosine']])
    save(fig,5,'Figure 5. Programme composition and evidential limits. (A) All evaluable matched pairs show magnitude change and module divergence as distinct descriptive measurements. (B) Of 14,101 candidate state pairs, 8,168 have evaluable nonzero response programmes; gray segments retain the unavailable denominator. (C) Frozen Aitchison sensitivity contrasts compare matched targets with magnitude-matched cross-target permutations. Negative values mean that the same target retains more similar programme composition than the cross-target null. Bars are existing clustered-bootstrap 95% intervals; every upper-tail enrichment test has q = 1. (D) Signed cosine uses the same eligible pairs and preserves negative similarities. The matrix contains significance-filtered coefficients scaled by cis magnitude, rather than unfiltered transcriptomes. Module energy discards sign. None of these panels tests state changes against replicate-level measurement noise, and they do not establish causal rerouting.',[('#0072B2','Evaluable response'),('#D0D0D0','Unavailable composition')])
    (DATA/'source_manifest.json').write_text(json.dumps(SOURCES,indent=2)+'\n')
    print('Exported five source-linked figures in PNG, PDF and SVG.')


if __name__=='__main__':
    main()
