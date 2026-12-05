"""Target-held-out response scoring and split calibration."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC = ['cis_magnitude', 'log_expression', 'log_cells', 'guide_count']
REQUIRED = ['target', 'state', 'cis_effect', 'expression', 'cell_count', 'guide_count', 'distal_count']
METHODS = ['raw', 'state', 'efficacy', 'ridge', 'historical_hgb', 'calibrated_hgb']


def validate(frame: pd.DataFrame) -> None:
    missing = set(REQUIRED).difference(frame.columns)
    if missing:
        raise ValueError(f'Missing columns: {sorted(missing)}')
    for col in ['target', 'state']:
        if frame[col].isna().any() or frame[col].astype(str).str.strip().eq('').any():
            raise ValueError(f'{col} must contain nonempty identifiers')
    if frame[['target', 'state']].duplicated().any():
        raise ValueError('Duplicate target-state rows')
    for col in REQUIRED[2:]:
        v = pd.to_numeric(frame[col], errors='coerce').to_numpy(float)
        if not np.isfinite(v).all():
            raise ValueError(f'{col} must contain finite numeric measurements')
        if col != 'cis_effect' and (v < 0).any():
            raise ValueError(f'{col} must be nonnegative')
        if col in ['cell_count', 'guide_count', 'distal_count'] and not np.equal(v, np.floor(v)).all():
            raise ValueError(f'{col} must contain integers')
    if (frame.cell_count <= 0).any() or (frame.guide_count <= 0).any():
        raise ValueError('Cell and guide counts must be positive')
    if 'tested_gene_count' in frame:
        n = pd.to_numeric(frame.tested_gene_count, errors='coerce')
        known = n.notna()
        if ((n[known] < frame.loc[known, 'distal_count']) | (n[known] < 1)).any():
            raise ValueError('Distal count exceeds the declared tested-gene universe')


def prepare(frame: pd.DataFrame) -> pd.DataFrame:
    validate(frame)
    result = frame.copy().reset_index(drop=True)
    result['target'] = result.target.astype(str)
    result['state'] = result.state.astype(str)
    result['cis_magnitude'] = result.cis_effect.abs()
    result['log_expression'] = np.log1p(result.expression)
    result['log_cells'] = np.log1p(result.cell_count)
    result['outcome'] = np.log1p(result.distal_count)
    return result


def cd4_table(frame: pd.DataFrame) -> pd.DataFrame:
    mapping = {'target_contrast': 'target', 'culture_condition': 'state',
               'ontarget_effect_size': 'cis_effect', 'target_baseMean': 'expression',
               'n_cells_target': 'cell_count', 'n_guides': 'guide_count', 'n_downstream': 'distal_count'}
    result = frame[list(mapping)].rename(columns=mapping).copy()
    result['gene_universe_id'] = 'CD4_GWCD4i_10282_measured_features'
    return result


def estimator(kind: str, seed: int, alpha: float = 1.0) -> Pipeline:
    numeric = ['cis_magnitude'] if kind == 'efficacy' else NUMERIC
    transform = ColumnTransformer([
        ('numeric', StandardScaler(), numeric),
        ('state', OneHotEncoder(handle_unknown='ignore', sparse_output=False,
                               drop='first' if kind == 'efficacy' else None), ['state']),
    ])
    model = (HistGradientBoostingRegressor(learning_rate=0.05, max_iter=250,
             max_leaf_nodes=15, l2_regularization=1.0, random_state=seed)
             if kind == 'hgb' else Ridge(alpha=alpha, solver='svd' if alpha == 0 else 'auto'))
    return Pipeline([('prepare', transform), ('model', model)])


def fit_ridge(frame: pd.DataFrame, seed: int) -> tuple[Pipeline, float]:
    groups = frame.target.to_numpy()
    splits = list(GroupKFold(min(3, len(np.unique(groups)))).split(frame, groups=groups))
    scores = []
    for alpha in [0.1, 1., 10., 100.]:
        errors = []
        for train, test in splits:
            m = estimator('ridge', seed, alpha).fit(frame.iloc[train], frame.outcome.iloc[train])
            errors.extend(np.square(frame.outcome.iloc[test].to_numpy() - m.predict(frame.iloc[test])))
        scores.append(np.mean(errors))
    alpha = [0.1, 1., 10., 100.][int(np.argmin(scores))]
    model = estimator('ridge', seed, alpha).fit(frame, frame.outcome)
    return model, alpha


def conformal_radius(errors: np.ndarray, confidence: float = 0.95) -> float:
    errors = np.asarray(errors, float)
    if len(errors) == 0 or not np.isfinite(errors).all():
        return float('inf')
    index = int(np.ceil((len(errors) + 1) * confidence)) - 1
    return float(np.sort(errors)[index]) if index < len(errors) else float('inf')


@dataclass
class CalibratedModel:
    model: Pipeline
    scales: dict
    lower_support: dict
    upper_support: dict
    states: list
    targets: list
    fit_targets: list
    calibration_targets: list
    radius: float
    universe: list

    def predict(self, frame: pd.DataFrame) -> pd.DataFrame:
        f = prepare(frame)
        pred = self.model.predict(f)
        unseen = ~f.state.isin(self.states)
        outside = unseen.copy()
        for col in NUMERIC:
            outside |= (f[col] < self.lower_support[col]) | (f[col] > self.upper_support[col])
        residual = f.outcome.to_numpy() - pred
        scale = f.state.map(self.scales).fillna(1.).to_numpy()
        sufficient = len(self.calibration_targets) >= 20 and np.isfinite(self.radius)
        return pd.DataFrame({
            'target': f.target, 'state': f.state, 'observed_log_burden': f.outcome,
            'prediction': pred, 'residual': residual, 'score': residual / scale,
            'lower_log_burden': np.maximum(0., pred - self.radius),
            'upper_log_burden': np.maximum(0., pred + self.radius),
            'outside_support': outside, 'unseen_state': unseen,
            'insufficient_calibration': not sufficient,
            'support_status': np.where(unseen, 'unseen_state',
                np.where(not sufficient, 'insufficient_calibration',
                         np.where(outside, 'outside_training_support', 'supported'))),
        })


def fit_calibrated(frame: pd.DataFrame, seed: int) -> CalibratedModel:
    f = prepare(frame)
    targets = np.array(sorted(f.target.unique()))
    if len(targets) < 8:
        raise ValueError('At least eight targets are required for a fit/calibration split')
    shuffled = np.random.default_rng(seed).permutation(targets)
    calibration = shuffled[:max(2, int(np.ceil(len(targets) * .25)))]
    fitting = f.loc[~f.target.isin(calibration)]
    cal = f.loc[f.target.isin(calibration)]
    model = estimator('hgb', seed).fit(fitting, fitting.outcome)
    errors = cal.outcome.to_numpy() - model.predict(cal)
    cal = cal.assign(error=errors)
    scales = cal.groupby('state').error.std().fillna(1.).clip(lower=1e-8).to_dict()
    grouped = cal.assign(absolute=np.abs(errors)).groupby('target').absolute.max().to_numpy()
    return CalibratedModel(model=model, scales=scales,
        lower_support=fitting[NUMERIC].quantile(.01).to_dict(),
        upper_support=fitting[NUMERIC].quantile(.99).to_dict(),
        states=sorted(fitting.state.unique().tolist()), targets=targets.tolist(),
        fit_targets=sorted(fitting.target.unique().tolist()), calibration_targets=sorted(calibration.tolist()),
        radius=conformal_radius(grouped),
        universe=sorted(f.gene_universe_id.unique().tolist()) if 'gene_universe_id' in f else [])


def crossfit(frame: pd.DataFrame, folds: int = 10, seed: int = 20261205,
             historical: np.ndarray | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    f = prepare(frame)
    groups = f.target.to_numpy()
    nfold = min(folds, f.target.nunique())
    if nfold < 2:
        raise ValueError('At least two targets are required')
    records, audit = [], []
    for fold, (train, test) in enumerate(GroupKFold(nfold).split(f, groups=groups)):
        tr, te = f.iloc[train], f.iloc[test]
        assert not set(tr.target) & set(te.target)
        started = time.perf_counter()
        means = tr.groupby('state').outcome.mean()
        prediction = {'raw': np.zeros(len(te)), 'state': te.state.map(means).fillna(tr.outcome.mean()).to_numpy()}
        efficacy = estimator('efficacy', seed, 0.).fit(tr, tr.outcome)
        prediction['efficacy'] = efficacy.predict(te)
        ridge, alpha = fit_ridge(tr, seed)
        prediction['ridge'] = ridge.predict(te)
        if historical is None:
            hgb = estimator('hgb', seed).fit(tr, tr.outcome)
            prediction['historical_hgb'] = hgb.predict(te)
        else:
            prediction['historical_hgb'] = np.asarray(historical)[test]
        calibrated = fit_calibrated(tr, seed + fold)
        c = calibrated.predict(te)
        prediction['calibrated_hgb'] = c.prediction.to_numpy()
        for method in METHODS:
            residual = te.outcome.to_numpy() - prediction[method]
            result = pd.DataFrame({'row': test, 'target': te.target.to_numpy(), 'state': te.state.to_numpy(),
                'fold': fold, 'method': method, 'observed_log_burden': te.outcome.to_numpy(),
                'prediction': prediction[method], 'residual': residual, 'score': residual})
            if method == 'calibrated_hgb':
                for col in ['score', 'lower_log_burden', 'upper_log_burden', 'outside_support',
                            'unseen_state', 'insufficient_calibration', 'support_status']:
                    result[col] = c[col].to_numpy()
            records.append(result)
        audit.append({'fold': fold, 'training_targets': tr.target.nunique(), 'test_targets': te.target.nunique(),
            'fitting_targets': len(calibrated.fit_targets), 'calibration_targets': len(calibrated.calibration_targets),
            'ridge_alpha': alpha, 'conformal_radius': calibrated.radius, 'seconds': time.perf_counter()-started,
            'historical_prediction_reused': historical is not None,
            'training_target_ids': ';'.join(sorted(tr.target.unique())),
            'test_target_ids': ';'.join(sorted(te.target.unique())),
            'calibration_target_ids': ';'.join(calibrated.calibration_targets)})
    return pd.concat(records, ignore_index=True).sort_values(['method', 'row']), pd.DataFrame(audit)
