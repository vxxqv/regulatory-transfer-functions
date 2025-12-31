"""Known-truth comparison of target response scores."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.special import expit
from scipy.stats import norm, spearmanr
from sklearn.model_selection import GroupKFold

from src.models.response_scoring import crossfit

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'analyses/response_simulation/results'
CONFIG = ROOT / 'config/response_scoring.yaml'


def bh_rows(p):
    order = np.argsort(p, axis=1)
    ranked = np.take_along_axis(p, order, axis=1)
    q = ranked * p.shape[1] / np.arange(1, p.shape[1]+1)
    q = np.minimum.accumulate(q[:, ::-1], axis=1)[:, ::-1]
    result = np.empty_like(q)
    np.put_along_axis(result, order, np.minimum(q, 1.), axis=1)
    return result


def js(a, b):
    a = a / np.maximum(a.sum(1, keepdims=True), 1e-20)
    b = b / np.maximum(b.sum(1, keepdims=True), 1e-20)
    middle = .5 * (a+b)
    with np.errstate(divide='ignore', invalid='ignore'):
        aa = np.where(a > 0, a*np.log2(a/np.maximum(middle, 1e-20)), 0.)
        bb = np.where(b > 0, b*np.log2(b/np.maximum(middle, 1e-20)), 0.)
    distance = .5*(aa+bb).sum(1)
    distance[(a.sum(1) == 0) | (b.sum(1) == 0)] = np.nan
    return distance


def generate(family, severity, seed, targets=160, genes=320):
    rng = np.random.default_rng(seed)
    stress = severity == 'stress'
    target = np.repeat(np.array([f'T{i:05d}' for i in range(targets)]), 3)
    state_id = np.tile(np.arange(3), targets)
    latent_base = rng.normal(0, .7, targets)
    latent = np.repeat(latent_base, 3)
    expression_log = rng.normal(3., .7, targets*3)
    cell_log = rng.normal(6.4, .5, targets*3)
    efficacy = rng.uniform(.25, 1.8, targets*3)
    true_efficacy = efficacy.copy()
    if family == 'null_observability':
        latent[:] = 0.
        cell_log = 6.4 + (1.1 if stress else .2) * rng.normal(size=len(target))
    if family == 'latent_response' and not stress:
        expression_log[:] = 3.
        cell_log[:] = 6.4
        true_efficacy[:] = efficacy[:] = 1.
    if family == 'signal_confounding':
        expression_log += latent * (1.4 if stress else .2)
    if family == 'state_change':
        latent += np.repeat(rng.normal(0, .9, targets), 3) * (state_id-1) * (1. if stress else 0.)
    if family == 'guide_error':
        true_efficacy *= .25 if stress else 1.
        efficacy = np.maximum(.01, true_efficacy + rng.normal(0, .45 if stress else .03, len(target)))
    evaluation = np.ones(len(target), bool)
    if family == 'covariate_shift':
        _, held = next(GroupKFold(5).split(np.zeros(len(target)), groups=target))
        evaluation[:] = False
        evaluation[held] = True
        expression_log[held] += 2.5 if stress else 0.
        cell_log[held] += 1.5 if stress else 0.
    cells = np.maximum(30, np.round(np.exp(cell_log))).astype(int)
    expression = np.maximum(0., np.expm1(expression_log))
    states = np.array(['Rest', 'Stim8hr', 'Stim48hr'])[state_id]
    nuisance = .55*(true_efficacy-1.) + .30*(expression_log-3.) + .45*(cell_log-6.4) + .2*state_id
    if family in ['nonlinear_nuisance', 'covariate_shift']:
        nuisance += (1.2 if stress else .1) * ((true_efficacy-1.)**2 + .5*np.sin(2*expression_log))
    noise_sd = .15 + (np.abs(efficacy-1.)*.6 if family == 'sparse_heteroscedastic' and stress else 0.)
    logmean = 2.8 + latent + nuisance + rng.normal(0, noise_sd, len(target))
    if family == 'sparse_heteroscedastic':
        logmean -= 3. if stress else 1.
    if family == 'influential_targets':
        corrupt = rng.random(targets) < (.04 if stress else .005)
        logmean[np.repeat(corrupt, 3)] += 4.
    counts = rng.poisson(np.exp(np.clip(logmean, -8, 10)))
    if family == 'sparse_heteroscedastic':
        counts[rng.random(len(target)) < (.5 if stress else .1)] = 0
    truth = latent.copy()
    measured = np.full(len(target), 100000)
    diagnostics = {'true_mean_module_js': np.nan, 'observed_mean_module_js': np.nan,
                   'zero_observed_programmes': 0}
    if family in ['composition_change', 'missing_universe', 'adverse_detection']:
        base_active = rng.random((targets, genes)) < (.04 + .28*expit(latent_base[:, None]))
        active = np.repeat(base_active, 3, axis=0)
        if family == 'composition_change' and stress:
            for i, state in enumerate(state_id):
                active[i] = np.roll(active[i], state*(genes//4))
        signs = np.repeat(rng.choice([-1., 1.], (targets, genes)), 3, axis=0)
        effect = active * signs * .40
        if family == 'composition_change' and not stress:
            effect *= np.array([.65, 1., 1.35])[state_id, None]
        if family == 'adverse_detection':
            effect *= rng.lognormal(-1. if stress else 0., .9 if stress else .15, effect.shape)
        truth = active.sum(1).astype(float)
        effect *= true_efficacy[:, None]
        se = (.16 if stress else .10) * np.sqrt(600/cells)[:, None]
        observed = effect + rng.normal(size=effect.shape)*se
        measured_mask = np.ones_like(active, bool)
        if family == 'missing_universe':
            retention = np.clip(.85 - (.5 if stress else .1)*expit(expression_log-3.), .1, 1.)
            measured_mask = rng.random(active.shape) < retention[:, None]
        p = 2*norm.sf(np.abs(observed/se))
        p[~measured_mask] = 1.
        hit = bh_rows(p) <= .1
        counts = hit.sum(1)
        measured = measured_mask.sum(1)
        true_energy = np.square(effect).reshape(targets*3, 4, -1).sum(2)
        obs_energy = np.square(np.where(hit, observed, 0.)).reshape(targets*3, 4, -1).sum(2)
        true_js, obs_js = [], []
        for left, right in [(0,1), (1,2), (0,2)]:
            true_js.extend(js(true_energy[left::3], true_energy[right::3]))
            obs_js.extend(js(obs_energy[left::3], obs_energy[right::3]))
        diagnostics = {'true_mean_module_js': float(np.nanmean(true_js)),
                       'observed_mean_module_js': float(np.nanmean(obs_js)) if np.isfinite(obs_js).any() else np.nan,
                       'zero_observed_programmes': int((obs_energy.sum(1) == 0).sum())}
    frame = pd.DataFrame({'target': target, 'state': states, 'cis_effect': -efficacy,
        'expression': expression, 'cell_count': cells, 'guide_count': 2, 'distal_count': counts,
        'tested_gene_count': measured, 'latent_truth': truth, 'evaluation_row': evaluation,
        'gene_universe_id': 'simulated_known_universe'})
    return frame, diagnostics


def metrics(frame, scores):
    selected_rows = []
    use = frame.evaluation_row.to_numpy()
    for method, group in scores.groupby('method', sort=False):
        group = group.sort_values('row')
        group = group.loc[use].copy()
        truth = frame.loc[use, 'latent_truth'].to_numpy()
        rho = float(spearmanr(group.score, truth).statistic) if np.ptp(truth) > 1e-10 and np.ptp(group.score) > 0 else np.nan
        errors = []
        for state in frame.state.unique():
            sub = np.flatnonzero(group.state.to_numpy() == state)
            if np.ptp(truth[sub]) <= 1e-10:
                continue
            k = max(1, int(np.ceil(.1*len(sub))))
            ids = group.target.to_numpy()[sub]
            observed_order = sub[np.lexsort((ids, group.score.to_numpy()[sub]))[:k]]
            true_order = sub[np.lexsort((ids, truth[sub]))[:k]]
            errors.append(1-len(np.intersect1d(observed_order, true_order))/k)
        result = {'method': method, 'rank_rho': rho,
            'selection_error': float(np.mean(errors)) if errors else np.nan,
            'mse': float(np.mean(np.square(group.residual))) if method != 'raw' else np.nan,
            'evaluated_targets': group.target.nunique(), 'evaluated_rows': len(group),
            'coverage': np.nan, 'supported_fraction': np.nan, 'interval_width': np.nan,
            'confounder_rho': float(spearmanr(group.score, frame.loc[use, 'cell_count']).statistic)
                if np.ptp(frame.loc[use, 'cell_count']) > 0 and np.ptp(group.score) > 0 else np.nan}
        if method == 'calibrated_hgb':
            covered = (group.observed_log_burden >= group.lower_log_burden) & (group.observed_log_burden <= group.upper_log_burden)
            result.update(coverage=float(covered.groupby(group.target).all().mean()),
                supported_fraction=float(group.support_status.eq('supported').mean()),
                interval_width=float((group.upper_log_burden-group.lower_log_burden).mean()))
        selected_rows.append(result)
    return selected_rows


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pilot', action='store_true')
    args = parser.parse_args()
    cfg = yaml.safe_load(CONFIG.read_text())
    sim = cfg['simulation']
    OUT.mkdir(parents=True, exist_ok=True)
    code_files = [Path(__file__), ROOT/'src/models/response_scoring.py', CONFIG]
    hashes = {p.relative_to(ROOT).as_posix(): digest(p) for p in code_files}
    lock = OUT/'production_freeze.json'
    if args.pilot:
        if lock.exists():
            raise RuntimeError('Production already locked; do not repeat the timing pilot')
        timings = []
        for i, family in enumerate(sim['pilot_families']):
            f, _ = generate(family, 'stress', sim['pilot_seed']+i, sim['targets'], sim['gene_count'])
            started = time.perf_counter()
            scored, _ = crossfit(f, folds=cfg['simulation_folds'], seed=cfg['seed'])
            assert len(scored) == len(f)*6
            timings.append(time.perf_counter()-started)
        seconds = float(np.median(timings))
        planned = min(sim['maximum_replicates'], int(sim['production_budget_seconds']/(24*seconds*1.25)))
        record = {'code_hashes': hashes, 'pilot_seconds': timings, 'replicates': planned,
            'scenarios': 24, 'status': 'ready' if planned >= sim['minimum_replicates'] else 'resource_gate_failed',
            'model_comparisons_inspected': False, 'seed': sim['production_seed'],
            'maximum_binomial_mcse': float(np.sqrt(.25/max(planned,1))),
            'mcse_at_probability_005': float(np.sqrt(.05*.95/max(planned,1)))}
        lock.write_text(json.dumps(record, indent=2)+'\n')
        print(json.dumps(record), flush=True)
        return
    frozen = json.loads(lock.read_text())
    if hashes != frozen['code_hashes']:
        raise RuntimeError('Frozen implementation differs; record an amendment before proceeding')
    if frozen['status'] != 'ready':
        raise RuntimeError('Simulation production failed its resource gate')
    outputs = OUT/'replicates'
    outputs.mkdir(exist_ok=True)
    for replicate in range(frozen['replicates']):
        path = outputs/f'replicate_{replicate:04d}.parquet'
        if path.exists():
            continue
        records = []
        for i, family in enumerate(sim['families']):
            for j, severity in enumerate(sim['severities']):
                seed = sim['production_seed'] + replicate*100 + i*2+j
                started = time.perf_counter()
                f, diagnostics = generate(family, severity, seed, sim['targets'], sim['gene_count'])
                try:
                    scores, _ = crossfit(f, cfg['simulation_folds'], cfg['seed'])
                    result = metrics(f, scores)
                    status, error = 'complete', ''
                except Exception as exc:
                    result = [{'method': m} for m in cfg['methods']]
                    status, error = 'failed', f'{type(exc).__name__}: {exc}'
                seconds = time.perf_counter()-started
                for record in result:
                    record.update(replicate=replicate, family=family, severity=severity, seed=seed,
                        status=status, error=error, dataset_seconds=seconds, **diagnostics)
                    records.append(record)
        pd.DataFrame(records).to_parquet(path, index=False)
        print(json.dumps({'replicate': replicate+1, 'planned': frozen['replicates'],
            'failures': sum(r['status']=='failed' for r in records)}), flush=True)
    all_results = pd.concat([pd.read_parquet(p) for p in sorted(outputs.glob('replicate_*.parquet'))], ignore_index=True)
    all_results.to_parquet(OUT/'all_simulation_results.parquet', index=False)
    (OUT/'completion.json').write_text(json.dumps({'replicates': frozen['replicates'], 'rows':len(all_results),
        'failed_method_rows':int(all_results.status.ne('complete').sum()), 'code_hashes':hashes}, indent=2)+'\n')


if __name__ == '__main__':
    main()
