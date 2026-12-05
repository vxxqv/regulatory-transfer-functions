"""Regenerate synthetic interface inputs; not a biological benchmark."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def generate(destination):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    genes = ''.join(f'SYNTHETIC_GENE_{i:04d}\n' for i in range(1000))
    (destination / 'gene_universe.txt').write_bytes(genes.encode('utf-8'))
    rng = np.random.default_rng(137)
    for name, targets, offset in [('training', 120, 0), ('application', 24, 120)]:
        n = targets * 3
        efficacy = rng.uniform(.2, 1.8, n)
        expression = rng.uniform(5, 100, n)
        cells = rng.integers(100, 1500, n)
        state = np.tile(['rest', 'early', 'late'], targets)
        state_offset = np.tile([0, .2, .4], targets)
        log_rate = .4 + .7*efficacy + .2*np.log1p(expression) + state_offset
        frame = pd.DataFrame({'target': np.repeat([f'SYNTHETIC_GENE_{i+offset:04d}' for i in range(targets)], 3),
            'state': state, 'cis_effect': -efficacy, 'expression': expression,
            'cell_count': cells, 'guide_count': 3, 'distal_count': rng.poisson(np.exp(log_rate)),
            'tested_gene_count': 999})
        frame.to_csv(destination / f'{name}.csv', index=False, float_format='%.12g')
    metadata = {'schema_version': 1, 'dataset_id': 'synthetic_interface_example_v1',
        'target_namespace': 'synthetic_target_id', 'cis_effect_unit': 'log2_fold_change',
        'expression_unit': 'mean_normalized_count', 'cis_orientation': 'perturbation_minus_control',
        'control_definition': 'Synthetic non-targeting reference; no biological samples',
        'gene_universe_id': 'synthetic_1000_genes_v1',
        'gene_universe_sha256': hashlib.sha256(genes.encode('utf-8')).hexdigest(),
        'significance_threshold': .1, 'significance_correction': 'Benjamini-Hochberg',
        'distal_definition': 'significant_genes_excluding_perturbed_target',
        'synthetic': True,
        'note': 'Counts are generated directly for interface testing, not from significance testing.'}
    (destination / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    generate(Path(__file__).resolve().parent)
