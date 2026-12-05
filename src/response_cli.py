"""Validate summaries, compare descriptive scores, and apply a frozen model."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import re
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.models.response_scoring import (
    NUMERIC, REQUIRED, crossfit, fit_calibrated, fit_ridge, prepare, validate,
)

VERSION = 1
SIGNATURE = ['target_namespace', 'cis_effect_unit', 'expression_unit', 'cis_orientation',
             'control_definition', 'gene_universe_id', 'gene_universe_sha256',
             'significance_threshold', 'significance_correction', 'distal_definition']
FIXED = {'cis_effect_unit': 'log2_fold_change',
         'expression_unit': 'mean_normalized_count',
         'cis_orientation': 'perturbation_minus_control',
         'significance_correction': 'Benjamini-Hochberg',
         'distal_definition': 'significant_genes_excluding_perturbed_target'}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def versions():
    return {name: importlib.metadata.version(name)
            for name in ['numpy', 'pandas', 'scipy', 'scikit-learn', 'joblib']}


def memory_stats():
    if platform.system() == 'Windows':
        import ctypes
        from ctypes import wintypes
        class Counters(ctypes.Structure):
            _fields_ = [('cb', wintypes.DWORD), ('faults', wintypes.DWORD)] + [
                (name, ctypes.c_size_t) for name in ['peak', 'current', 'quota_peak_paged',
                    'quota_paged', 'quota_peak_nonpaged', 'quota_nonpaged', 'pagefile', 'peak_pagefile']]
        counter = Counters()
        counter.cb = ctypes.sizeof(counter)
        process = ctypes.windll.kernel32.GetCurrentProcess
        process.restype = wintypes.HANDLE
        measure = ctypes.windll.psapi.GetProcessMemoryInfo
        measure.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        if measure(process(), ctypes.byref(counter), counter.cb):
            return {'peak_process_rss_mib': counter.peak / 1024**2,
                    'current_process_rss_mib': counter.current / 1024**2}
    else:
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return {'peak_process_rss_mib': peak / (1024**2 if platform.system() == 'Darwin' else 1024),
                'current_process_rss_mib': None}
    return {'peak_process_rss_mib': None, 'current_process_rss_mib': None}


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def read_inputs(csv, metadata):
    meta = json.loads(Path(metadata).read_text(encoding='utf-8'))
    if not isinstance(meta, dict):
        raise ValueError('Metadata must be a JSON object')
    if meta.get('schema_version') != VERSION:
        raise ValueError('Unsupported metadata schema_version')
    for key in ['dataset_id', *SIGNATURE]:
        if key not in meta or meta[key] is None or str(meta[key]).strip() == '':
            raise ValueError(f'Metadata requires {key}')
    for key, value in FIXED.items():
        if meta[key] != value:
            raise ValueError(f'{key} must be {value}; convert explicitly before use')
    if not re.fullmatch('[0-9a-f]{64}', meta['gene_universe_sha256']):
        raise ValueError('gene_universe_sha256 must contain 64 lowercase hexadecimal characters')
    threshold = meta['significance_threshold']
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not 0 < threshold < 1:
        raise ValueError('significance_threshold must lie strictly between zero and one')
    mapping = meta.get('columns', {})
    if not isinstance(mapping, dict) or len(set(mapping.values())) != len(mapping):
        raise ValueError('columns must map distinct canonical names to distinct source columns')
    if set(mapping).difference([*REQUIRED, 'tested_gene_count', 'gene_universe_id']):
        raise ValueError('columns contains an unknown canonical name')
    frame = pd.read_csv(csv, dtype=str, keep_default_na=False).replace('', np.nan)
    if set(mapping.values()).difference(frame.columns):
        raise ValueError('A mapped source column is missing from the CSV')
    frame = frame.rename(columns={v: k for k, v in mapping.items()})
    if frame.columns.duplicated().any():
        raise ValueError('Column mapping creates duplicate canonical columns')
    for col in REQUIRED[2:]:
        if col in frame:
            frame[col] = pd.to_numeric(frame[col], errors='raise')
    if 'tested_gene_count' in frame:
        frame['tested_gene_count'] = pd.to_numeric(frame.tested_gene_count, errors='raise')
        known = frame.tested_gene_count.dropna().to_numpy(float)
        if not np.isfinite(known).all() or not np.equal(known, np.floor(known)).all():
            raise ValueError('Known tested_gene_count values must be finite integers')
    else:
        frame['tested_gene_count'] = np.nan
    if 'gene_universe_id' in frame:
        if frame.gene_universe_id.isna().any() or not frame.gene_universe_id.eq(meta['gene_universe_id']).all():
            raise ValueError('Row-level gene_universe_id disagrees with metadata')
    else:
        frame['gene_universe_id'] = meta['gene_universe_id']
    validate(frame)
    for col in ['target', 'state']:
        if not frame[col].eq(frame[col].str.strip()).all():
            raise ValueError(f'{col} contains surrounding whitespace; resolve identifiers explicitly')
    if frame.empty:
        raise ValueError('At least one observed target-state row is required')
    return frame, meta


def read_effects(path, frame, meta):
    declaration = meta.get('signed_effects', {})
    if (declaration.get('unit') != 'log2_fold_change'
            or declaration.get('normalization') != 'none'
            or declaration.get('selection') not in ['all_tested_genes', 'significant_only']
            or declaration.get('missing') != 'unavailable_not_zero'):
        raise ValueError('Optional effects require explicit signed_effects units, selection and missingness metadata')
    effects = pd.read_csv(path, dtype=str, keep_default_na=False).replace('', np.nan)
    if set(['target', 'state', 'gene', 'effect']).difference(effects.columns):
        raise ValueError('Effects require target, state, gene and effect columns')
    for col in ['target', 'state', 'gene']:
        if effects[col].isna().any() or not effects[col].eq(effects[col].str.strip()).all():
            raise ValueError(f'Invalid effects identifier: {col}')
    if effects[['target', 'state', 'gene']].duplicated().any():
        raise ValueError('Duplicate target-state-gene effect rows')
    keys = pd.MultiIndex.from_frame(frame[['target', 'state']])
    if not pd.MultiIndex.from_frame(effects[['target', 'state']]).isin(keys).all():
        raise ValueError('Effects contain a target-state absent from the summary table')
    effects['effect'] = pd.to_numeric(effects.effect, errors='raise')
    if not np.isfinite(effects.effect.dropna()).all():
        raise ValueError('Known effects must be finite')
    return effects


def compatibility(meta, training):
    changed = [key for key in SIGNATURE if meta[key] != training[key]]
    if changed:
        raise ValueError(f'Input is incompatible with the frozen model: {changed}')


def report_base(frame, meta, csv, metadata):
    return {'schema_version': VERSION, 'dataset_id': meta['dataset_id'],
            'input_sha256': digest(csv), 'metadata_sha256': digest(metadata),
            'rows': len(frame), 'targets': int(frame.target.nunique()),
            'states': sorted(frame.state.unique()), 'excluded_rows': 0,
            'unknown_tested_gene_count_rows': int(frame.tested_gene_count.isna().sum()),
            'dependencies': versions(), 'python': platform.python_version(),
            'calibrated_candidate_status': 'experimental; no overall selection advantage over ridge',
            'measurement_uncertainty': 'unavailable from summary input',
            'zero_is_observed_zero': True}


def attach_measurement_flags(scores, frame):
    counts = frame[['target', 'state', 'tested_gene_count']]
    result = scores.merge(counts, on=['target', 'state'], how='left', validate='many_to_one')
    result['unknown_tested_gene_count'] = result.tested_gene_count.isna()
    result['measurement_uncertainty_available'] = False
    return result


def fit_bundle(frame, meta, method, seed):
    fitted = prepare(frame)
    if fitted.target.nunique() < 8:
        raise ValueError('At least eight independent target identifiers are required')
    if method == 'ridge':
        model, alpha = fit_ridge(fitted, seed)
    else:
        model, alpha = fit_calibrated(frame, seed), None
    return {'schema_version': VERSION, 'method': method, 'model': model,
            'metadata': meta, 'dependencies': versions(), 'seed': seed,
            'training_target_ids': sorted(fitted.target.unique()),
            'states': sorted(fitted.state.unique()), 'ridge_alpha': alpha,
            'lower_support': fitted[NUMERIC].quantile(.01).to_dict(),
            'upper_support': fitted[NUMERIC].quantile(.99).to_dict(),
            'scoring_code_sha256': digest(Path(__file__).parent / 'models' / 'response_scoring.py')}


def apply_bundle(bundle, frame, meta):
    if bundle.get('schema_version') != VERSION:
        raise ValueError('Unsupported model schema_version')
    compatibility(meta, bundle['metadata'])
    if bundle['dependencies'] != versions():
        raise ValueError('Model dependency versions differ; use the recorded environment')
    if bundle['scoring_code_sha256'] != digest(Path(__file__).parent / 'models' / 'response_scoring.py'):
        raise ValueError('Frozen scoring implementation differs from this installation')
    f = prepare(frame)
    if bundle['method'] == 'calibrated_hgb':
        result = bundle['model'].predict(frame)
        result['interval_claim_eligible'] = result.support_status.eq('supported')
    else:
        pred = bundle['model'].predict(f)
        unseen = ~f.state.isin(bundle['states'])
        outside = unseen.copy()
        for col in NUMERIC:
            outside |= (f[col] < bundle['lower_support'][col]) | (f[col] > bundle['upper_support'][col])
        result = pd.DataFrame({'target': f.target, 'state': f.state,
            'observed_log_burden': f.outcome, 'prediction': pred,
            'residual': f.outcome - pred, 'score': f.outcome - pred,
            'outside_support': outside, 'unseen_state': unseen,
            'support_status': np.where(unseen, 'unseen_state',
                np.where(outside, 'outside_training_support', 'supported')),
            'lower_log_burden': np.nan, 'upper_log_burden': np.nan,
            'interval_claim_eligible': False})
    result['training_target_overlap'] = result.target.isin(bundle['training_target_ids'])
    result.loc[result.training_target_overlap, 'interval_claim_eligible'] = False
    result['method'] = bundle['method']
    result['evaluation_scope'] = np.where(result.training_target_overlap,
        'training_target_descriptive_only', 'new_target_not_independent_dataset_validation')
    return attach_measurement_flags(result, frame)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    for name in ['validate', 'score', 'fit', 'apply']:
        q = sub.add_parser(name)
        q.add_argument('--input', required=True, type=Path)
        q.add_argument('--metadata', required=True, type=Path)
        q.add_argument('--output', required=True, type=Path)
        q.add_argument('--effects', type=Path, help='Optional signed effects, preserved separately from burden scoring')
        if name in ['score', 'fit']:
            q.add_argument('--seed', type=int, default=20261205)
        if name == 'score':
            q.add_argument('--folds', type=int, default=10)
        if name == 'fit':
            q.add_argument('--method', choices=['ridge', 'calibrated_hgb'], default='ridge')
        if name == 'apply':
            q.add_argument('--model', required=True, type=Path)
            q.add_argument('--model-sha256', required=True)
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    started = time.perf_counter()
    try:
        if args.output.exists() and any(args.output.iterdir()):
            raise ValueError('Output directory is not empty; use a new directory to preserve previous results')
        frame, meta = read_inputs(args.input, args.metadata)
        report = report_base(frame, meta, args.input, args.metadata)
        effects = read_effects(args.effects, frame, meta) if args.effects else None
        if effects is not None:
            report['signed_effects'] = {'sha256': digest(args.effects), 'rows': len(effects),
                'missing_effect_rows': int(effects.effect.isna().sum()),
                'selection': meta['signed_effects']['selection'], 'used_in_scalar_model': False}
        scores = folds = bundle = None
        if args.command == 'score':
            if args.folds < 2 or frame.target.nunique() < 12:
                raise ValueError('Scoring requires at least two folds and twelve targets')
            nfold = min(args.folds, frame.target.nunique())
            if frame.target.nunique() - int(np.ceil(frame.target.nunique()/nfold)) < 8:
                raise ValueError('Each training partition needs at least eight targets')
            scores, folds = crossfit(frame, folds=args.folds, seed=args.seed)
            scores = attach_measurement_flags(scores, frame)
            report.update({'folds': nfold, 'seed': args.seed,
                           'scope': 'target-held-out descriptive comparison on supplied observations',
                           'historical_hgb_label': 'architecture refitted on supplied data; no historical study values'})
        elif args.command == 'fit':
            bundle = fit_bundle(frame, meta, args.method, args.seed)
            report.update({'method': args.method, 'seed': args.seed,
                           'training_target_ids': bundle['training_target_ids'],
                           'ridge_alpha': bundle['ridge_alpha'], 'states': bundle['states'],
                           'scoring_code_sha256': bundle['scoring_code_sha256']})
        elif args.command == 'apply':
            if digest(args.model) != args.model_sha256:
                raise ValueError('Model checksum mismatch; model was not loaded')
            bundle = joblib.load(args.model)
            scores = apply_bundle(bundle, frame, meta)
            report.update({'method': bundle['method'], 'model_sha256': args.model_sha256,
                           'refitted': False, 'training_overlap_rows': int(scores.training_target_overlap.sum())})
            bundle = None
        args.output.mkdir(parents=True, exist_ok=True)
        if effects is not None:
            effects.to_csv(args.output / 'signed_effects.csv', index=False)
        if scores is not None:
            scores.to_csv(args.output / 'scores.csv', index=False)
            report['score_rows'] = len(scores)
            if 'support_status' in scores:
                report['support_counts'] = scores.support_status.fillna('not_assessed_for_comparator').value_counts().to_dict()
        if folds is not None:
            folds.to_csv(args.output / 'folds.csv', index=False)
        if bundle is not None:
            joblib.dump(bundle, args.output / 'model.joblib', compress=3)
            report['model_sha256'] = digest(args.output / 'model.joblib')
            write_json(args.output / 'training_metadata.json', meta)
        report['seconds'] = time.perf_counter() - started
        report.update(memory_stats())
        report['command'] = args.command
        write_json(args.output / 'report.json', report)
        print(json.dumps({'status': 'complete', 'command': args.command, 'rows': len(frame), 'output': str(args.output)}))
        return 0
    except (ValueError, KeyError, TypeError, OSError) as exc:
        print(json.dumps({'status': 'invalid', 'message': str(exc)}))
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
