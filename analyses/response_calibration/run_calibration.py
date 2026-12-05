"""Compare frozen burden scores with target-held-out alternatives."""

from pathlib import Path
import hashlib
import json
import time

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import r2_score

from src.models.response_scoring import cd4_table, crossfit

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'analyses/response_calibration/results'


def main():
    config = yaml.safe_load((ROOT / 'config/response_scoring.yaml').read_text())
    source = ROOT / config['source']
    assert hashlib.sha256(source.read_bytes()).hexdigest() == config['source_sha256']
    if (OUT / 'calibration_summary.json').exists():
        raise SystemExit('Completed output exists. Audit before replacing validated results.')
    started = time.perf_counter()
    original = pd.read_parquet(source)
    table = cd4_table(original)
    predictions, folds = crossfit(table, config['real_folds'], config['seed'],
                                 original.expected_log1p_n_downstream.to_numpy())
    assert len(predictions) == len(table) * len(config['methods'])
    assert not predictions[['target', 'state', 'method']].duplicated().any()
    predictions.to_parquet(OUT / 'all_method_scores.parquet', index=False)
    folds.to_parquet(OUT / 'fold_manifest.parquet', index=False)
    metrics, bins = [], []
    for method, frame in predictions.groupby('method', sort=False):
        y, p = frame.observed_log_burden.to_numpy(), frame.prediction.to_numpy()
        metrics.append({'method': method, 'observations': len(frame), 'targets': frame.target.nunique(),
                        'r2': r2_score(y, p) if method != 'raw' else np.nan,
                        'mean_error': np.mean(p-y) if method != 'raw' else np.nan,
                        'rmse': np.sqrt(np.mean((p-y)**2)) if method != 'raw' else np.nan})
        if method == 'raw':
            continue
        frame = frame.assign(bin=pd.qcut(frame.prediction, 10, duplicates='drop').astype(str))
        for label, group in frame.groupby('bin', observed=True):
            bins.append({'method': method, 'bin': label, 'observations': len(group),
                         'predicted_mean': group.prediction.mean(), 'observed_mean': group.observed_log_burden.mean(),
                         'targets': group.target.nunique()})
    pd.DataFrame(metrics).to_csv(OUT / 'prediction_metrics.csv', index=False)
    pd.DataFrame(bins).to_csv(OUT / 'calibration_bins.csv', index=False)
    c = predictions.loc[predictions.method.eq('calibrated_hgb')].copy()
    c['covered'] = c.observed_log_burden.between(c.lower_log_burden, c.upper_log_burden)
    targets = c.groupby('target').agg(covered=('covered', 'all'), states=('state', 'size'),
                                    flagged=('outside_support', 'any'))
    targets.to_csv(OUT / 'target_coverage.csv')
    rng = np.random.default_rng(config['seed'])
    coverage = targets.covered.to_numpy(float)
    boot = np.array([rng.choice(coverage, len(coverage), replace=True).mean() for _ in range(2000)])
    summary = {'rows': len(table), 'targets': len(targets), 'target_simultaneous_coverage': coverage.mean(),
               'coverage_target_bootstrap_low': np.quantile(boot, .025),
               'coverage_target_bootstrap_high': np.quantile(boot, .975),
               'nominal_coverage': .95, 'flagged_observations': int(c.outside_support.sum()),
               'flagged_targets': int(targets.flagged.sum()),
               'mean_interval_width': float((c.upper_log_burden-c.lower_log_burden).mean()),
               'seconds': time.perf_counter()-started,
               'historical_models_refit': False, 'candidate_status': 'experimental_simulation_resource_gate_failed',
               'scope': 'conditional fixed-model prediction intervals for log significant-gene burden; not cis measurement or mechanistic uncertainty',
               'coverage_assumption': 'exchangeable perturbed targets with the represented state pattern; no conditional or external coverage guarantee'}
    (OUT / 'calibration_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
