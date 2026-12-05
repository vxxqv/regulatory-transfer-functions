import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import response_cli as cli

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / 'examples' / 'response_scoring'


@pytest.fixture(scope='module')
def inputs():
    training, meta = cli.read_inputs(EXAMPLE / 'training.csv', EXAMPLE / 'metadata.json')
    application, _ = cli.read_inputs(EXAMPLE / 'application.csv', EXAMPLE / 'metadata.json')
    return training, application, meta


@pytest.fixture(scope='module')
def fitted(inputs):
    training, _, meta = inputs
    return cli.fit_bundle(training, meta, 'ridge', 20261205)


def write_input(tmp_path, frame, meta):
    table = tmp_path / 'input.csv'
    metadata = tmp_path / 'metadata.json'
    frame.to_csv(table, index=False)
    metadata.write_text(json.dumps(meta), encoding='utf-8')
    return table, metadata


def test_unknown_tested_counts_and_missing_states_are_not_imputed(tmp_path, inputs):
    _, application, meta = inputs
    subset = application.loc[application.state != 'early'].drop(columns='tested_gene_count').copy()
    table, metadata = write_input(tmp_path, subset, meta)
    result, _ = cli.read_inputs(table, metadata)
    assert len(result) == 48
    assert result.tested_gene_count.isna().all()
    assert set(result.state) == {'rest', 'late'}


@pytest.mark.parametrize('field,value', [('cis_effect_unit', 'ln_fold_change'),
    ('control_definition', ''), ('significance_threshold', True),
    ('significance_threshold', 0), ('gene_universe_sha256', 'unknown')])
def test_invalid_measurement_declarations_fail(tmp_path, inputs, field, value):
    training, _, meta = inputs
    broken = dict(meta, **{field: value})
    table, metadata = write_input(tmp_path, training, broken)
    with pytest.raises(ValueError):
        cli.read_inputs(table, metadata)


@pytest.mark.parametrize('value', [1.5, np.inf, -1, 1])
def test_invalid_tested_gene_counts_fail(tmp_path, inputs, value):
    training, _, meta = inputs
    broken = training.copy()
    broken['tested_gene_count'] = float(value)
    table, metadata = write_input(tmp_path, broken, meta)
    with pytest.raises(ValueError):
        cli.read_inputs(table, metadata)


def test_source_mapping_preserves_identifier_strings(tmp_path, inputs):
    training, _, meta = inputs
    source = training.iloc[:3].copy().rename(columns={'target': 'source_id'})
    source['source_id'] = '0000123'
    table, metadata = write_input(tmp_path, source, dict(meta, columns={'target': 'source_id'}))
    result, _ = cli.read_inputs(table, metadata)
    assert result.target.tolist() == ['0000123'] * 3


def test_optional_effects_preserve_missingness_and_selection(tmp_path, inputs):
    _, application, meta = inputs
    effects = pd.DataFrame({'target': ['SYNTHETIC_GENE_0120']*3, 'state': ['rest']*3,
        'gene': ['a', 'b', 'c'], 'effect': [-.5, np.nan, 0.]})
    file = tmp_path / 'effects.csv'
    effects.to_csv(file, index=False)
    declaration = dict(meta, signed_effects={'unit': 'log2_fold_change', 'normalization': 'none',
        'selection': 'significant_only', 'missing': 'unavailable_not_zero'})
    result = cli.read_effects(file, application, declaration)
    assert result.effect.isna().sum() == 1
    assert result.effect.eq(0).sum() == 1
    with pytest.raises(ValueError, match='explicit'):
        cli.read_effects(file, application, meta)
    pd.concat([effects, effects.iloc[:1]]).to_csv(file, index=False)
    with pytest.raises(ValueError, match='Duplicate'):
        cli.read_effects(file, application, declaration)


def test_example_universe_contains_all_perturbed_genes(inputs):
    training, application, meta = inputs
    genes = set((EXAMPLE / 'gene_universe.txt').read_text().splitlines())
    assert set(training.target) | set(application.target) <= genes
    assert not set(training.target) & set(application.target)
    assert cli.digest(EXAMPLE / 'gene_universe.txt') == meta['gene_universe_sha256']
    assert training.tested_gene_count.eq(len(genes) - 1).all()


def test_frozen_application_does_not_fit_or_use_test_outcomes(inputs, fitted, monkeypatch):
    _, application, meta = inputs
    def forbidden(*args, **kwargs):
        raise AssertionError('Application must not refit')
    monkeypatch.setattr(cli, 'fit_ridge', forbidden)
    first = cli.apply_bundle(fitted, application, meta)
    modified = application.copy()
    modified.distal_count = 200
    second = cli.apply_bundle(fitted, modified, meta)
    np.testing.assert_array_equal(first.prediction, second.prediction)
    assert not np.array_equal(first.score, second.score)
    assert not first.training_target_overlap.any()
    assert first.lower_log_burden.isna().all()
    expected = json.loads((EXAMPLE / 'expected.json').read_text())
    np.testing.assert_allclose(first.prediction.iloc[:6],
        [row['prediction'] for row in expected['first_ridge_predictions']],
        atol=expected['numeric_tolerance'], rtol=0)


def test_overlap_unknown_states_and_support_are_explicit(inputs, fitted):
    training, application, meta = inputs
    altered = application.copy()
    altered.loc[0, 'target'] = training.target.iloc[0]
    altered.loc[0, 'state'] = 'unseen'
    altered.loc[1, 'cis_effect'] = -100
    altered.loc[2, 'tested_gene_count'] = np.nan
    result = cli.apply_bundle(fitted, altered, meta)
    assert result.loc[0, 'training_target_overlap']
    assert result.loc[0, 'support_status'] == 'unseen_state'
    assert result.loc[1, 'support_status'] == 'outside_training_support'
    assert result.loc[2, 'unknown_tested_gene_count']
    assert not result.interval_claim_eligible.any()


@pytest.mark.parametrize('field,value', [('gene_universe_sha256', 'a'*64),
    ('target_namespace', 'changed'), ('control_definition', 'different controls')])
def test_incompatible_frozen_application_fails(inputs, fitted, field, value):
    _, application, meta = inputs
    with pytest.raises(ValueError, match='incompatible'):
        cli.apply_bundle(fitted, application, dict(meta, **{field: value}))


def test_checksum_failure_prevents_deserialization(tmp_path, inputs, monkeypatch):
    _, application, meta = inputs
    table, metadata = write_input(tmp_path, application, meta)
    artifact = tmp_path / 'untrusted.joblib'
    artifact.write_bytes(b'not a model')
    def forbidden(*args, **kwargs):
        raise AssertionError('Checksum failure must prevent loading')
    monkeypatch.setattr(cli.joblib, 'load', forbidden)
    assert cli.main(['apply', '--input', str(table), '--metadata', str(metadata),
        '--model', str(artifact), '--model-sha256', '0'*64, '--output', str(tmp_path / 'out')]) == 2
    assert not (tmp_path / 'out').exists()


def test_end_to_end_from_unrelated_directory(tmp_path):
    env = os.environ.copy()
    env['PYTHONPATH'] = str(ROOT) + os.pathsep + env.get('PYTHONPATH', '')
    env['OMP_NUM_THREADS'] = env['OPENBLAS_NUM_THREADS'] = '1'
    def run(*args):
        result = subprocess.run([sys.executable, '-m', 'src.response_cli', *args], cwd=tmp_path,
            env=env, capture_output=True, text=True, timeout=120)
        assert result.returncode == 0, result.stdout + result.stderr
        return result
    run('fit', '--input', str(EXAMPLE / 'training.csv'), '--metadata', str(EXAMPLE / 'metadata.json'),
        '--output', str(tmp_path / 'fit'))
    report = json.loads((tmp_path / 'fit' / 'report.json').read_text())
    model = tmp_path / 'fit' / 'model.joblib'
    run('apply', '--input', str(EXAMPLE / 'application.csv'), '--metadata', str(EXAMPLE / 'metadata.json'),
        '--model', str(model), '--model-sha256', report['model_sha256'], '--output', str(tmp_path / 'apply'))
    assert cli.digest(model) == report['model_sha256']
    applied = pd.read_csv(tmp_path / 'apply' / 'scores.csv')
    assert len(applied) == 72
    assert applied.target.nunique() == 24
    assert not json.loads((tmp_path / 'apply' / 'report.json').read_text())['refitted']
    run('score', '--input', str(EXAMPLE / 'training.csv'), '--metadata', str(EXAMPLE / 'metadata.json'),
        '--folds', '3', '--output', str(tmp_path / 'score'))
    scored = pd.read_csv(tmp_path / 'score' / 'scores.csv')
    folds = pd.read_csv(tmp_path / 'score' / 'folds.csv')
    assert len(scored) == 2160
    assert scored.method.nunique() == 6
    assert scored.groupby('target').fold.nunique().eq(1).all()
    for row in folds.itertuples():
        assert not set(row.training_target_ids.split(';')) & set(row.test_target_ids.split(';'))
    assert scored.loc[scored.method == 'calibrated_hgb', 'upper_log_burden'].notna().all()
