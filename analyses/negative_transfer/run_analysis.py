"""Paired diagnostics of saved RPE1 predictions; no model refitting."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from analyses.external_benchmark.run_benchmark import feature_table

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'analyses/negative_transfer/results'


def complete_missing_strata():
    f = pd.read_parquet(OUT / 'all_target_diagnostics.parquet')
    strata = pd.read_csv(OUT / 'stratum_effects.csv')
    new = []
    for variable in ['degree_quartile', 'cis_quartile']:
        missing = f[variable].isna()
        if not missing.any() or ((strata.stratum_variable == variable) & (strata.quartile == 0)).any():
            continue
        delta = f.loc[missing, 'squared_error_improvement'].to_numpy()
        rng = np.random.default_rng(20261205)
        boot = np.array([rng.choice(delta, len(delta), replace=True).mean() for _ in range(2000)])
        low, high = np.quantile(boot, [.025,.975])
        new.append({'stratum_variable': variable, 'quartile': 0, 'targets': len(delta),
                    'mse_improvement': delta.mean(), 'ci_low': low, 'ci_high': high,
                    'stratum_type': 'missing_covariate_retained'})
    if new:
        pd.concat([strata, pd.DataFrame(new)], ignore_index=True).to_csv(OUT / 'stratum_effects.csv', index=False)
    assert pd.read_csv(OUT / 'stratum_effects.csv').groupby('stratum_variable').targets.sum().eq(len(f)).all()


def r2(y, p):
    return 1 - np.sum((y-p)**2) / np.sum((y-y.mean())**2)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / 'summary.json').exists():
        complete_missing_strata()
        return
    f = pd.read_parquet(ROOT / 'analyses/external_benchmark/results/all_eligible_target_predictions.parquet')
    features, blocks = feature_table()
    keep = ['target_gene', 'cd4_cis_magnitude', 'external_abs_on_target', 'external_log1p_cells']
    f = f.merge(features[keep], on='target_gene', validate='one_to_one')
    y = f.log1p_differentially_expressed_genes.to_numpy()
    full, reduced = f.frozen_cd4_transfer.to_numpy(), f.without_vector.to_numpy()
    delta = (y-full)**2 - (y-reduced)**2
    f['squared_error_improvement'] = delta
    f['full_error'] = full-y
    f['reduced_error'] = reduced-y
    f['degree_quartile'] = pd.qcut(f.log1p_differentially_expressed_genes.rank(method='first'), 4, labels=False)
    f['cis_quartile'] = pd.qcut(f.external_abs_on_target.rank(method='first'), 4, labels=False)
    rng = np.random.default_rng(20261205)
    boot = []
    for b in range(2000):
        draw = rng.integers(len(f), size=len(f))
        boot.append({'replicate': b, 'r2_improvement': r2(y[draw], reduced[draw])-r2(y[draw], full[draw]),
                     'mse_improvement': delta[draw].mean()})
    boot = pd.DataFrame(boot)
    boot.to_csv(OUT / 'paired_bootstrap.csv', index=False)
    strata = []
    for variable in ['degree_quartile', 'cis_quartile']:
        for q in range(4):
            indices = np.flatnonzero(f[variable].eq(q))
            estimates = np.array([delta[rng.choice(indices, len(indices), replace=True)].mean() for _ in range(2000)])
            low, high = np.quantile(estimates, [.025, .975])
            strata.append({'stratum_variable': variable, 'quartile': q+1, 'targets': len(indices),
                           'mse_improvement': delta[indices].mean(), 'ci_low': low, 'ci_high': high,
                           'stratum_type': 'outcome_descriptive' if variable=='degree_quartile' else 'measured_covariate'})
    pd.DataFrame(strata).to_csv(OUT / 'stratum_effects.csv', index=False)
    influence = []
    for i, target in enumerate(f.target_gene):
        keep_rows = np.arange(len(f)) != i
        influence.append({'target_gene': target, 'leave_one_target_r2_improvement': r2(y[keep_rows], reduced[keep_rows])-r2(y[keep_rows], full[keep_rows])})
    pd.DataFrame(influence).to_csv(OUT / 'target_influence.csv', index=False)
    calibration = []
    for name, p in [('full', full), ('without_vector', reduced)]:
        intercept, slope = np.linalg.lstsq(np.column_stack([np.ones(len(p)), p]), y, rcond=None)[0]
        calibration.append({'model': name, 'r2': r2(y,p), 'intercept': intercept, 'slope': slope,
                            'mean_error': np.mean(p-y), 'prediction_min': p.min(), 'prediction_max': p.max()})
    pd.DataFrame(calibration).to_csv(OUT / 'calibration.csv', index=False)
    f.to_parquet(OUT / 'all_target_diagnostics.parquet', index=False)
    low, high = boot.r2_improvement.quantile([.025,.975])
    loo = pd.DataFrame(influence).leave_one_target_r2_improvement
    summary = {'targets': len(f), 'full_r2': r2(y,full), 'reduced_r2': r2(y,reduced),
               'r2_improvement': r2(y,reduced)-r2(y,full), 'ci_low': low, 'ci_high': high,
               'leave_one_target_minimum_improvement': loo.min(), 'leave_one_target_maximum_improvement': loo.max(),
               'targets_improved': int((delta>0).sum()), 'targets_worsened': int((delta<0).sum()),
               'response_degree_error_association': float(spearmanr(y,delta).statistic),
               'status': 'previously_inspected_development_evidence', 'model_fits': 0,
               'feature_audit': 'Source transfer features use CD4 only, alongside RPE1 cell count, control expression and on-target effect. Full-atlas CD4 representation is transductive with respect to target identity; the external readout is fitted within RPE1 target folds, not zero-shot.',
               'interpretation': 'Identifies predictive negative transfer from the vector block, not a causal biological explanation.'}
    (OUT/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    complete_missing_strata()
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
