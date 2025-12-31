from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'analyses/response_calibration/results'


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    source = ROOT / 'analyses/primary/results/transfer_phenotypes.parquet'
    frame = pd.read_parquet(source)
    tree = ast.parse((ROOT / 'src/models/empirical_transfer.py').read_text())
    features = next(ast.literal_eval(n.value) for n in ast.walk(tree)
                    if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'features' for t in n.targets))
    residual = frame.log1p_n_downstream - frame.expected_log1p_n_downstream
    scale = residual.groupby(frame.culture_condition).transform('std')
    r2 = 1 - np.square(residual).sum() / np.square(frame.log1p_n_downstream - frame.log1p_n_downstream.mean()).sum()
    assert np.allclose(residual, frame.transfer_residual, atol=1e-12)
    assert np.allclose(residual / scale, frame.transfer_z, atol=1e-12)
    assert not frame[['target_contrast', 'culture_condition']].duplicated().any()
    by_target = frame.groupby('target_contrast').target_contrast_gene_name.nunique()
    assert by_target.max() == 1
    records = []
    for path in sorted((ROOT / 'analyses').glob('*/results/*.json')):
        if path.parent == OUT or path.stat().st_size > 2_000_000:
            continue
        records.append({'path': path.relative_to(ROOT).as_posix(), 'sha256': digest(path), 'bytes': path.stat().st_size})
    pd.DataFrame(records).to_csv(OUT / 'historical_result_hashes.tsv', sep='\t', index=False)
    report = {
        'source_sha256': digest(source), 'rows': len(frame), 'targets': frame.target_contrast.nunique(),
        'complete_state_targets': int(frame.groupby('target_contrast').culture_condition.nunique().eq(3).sum()),
        'primary_features': features, 'primary_network_degree_adjustment': False,
        'recomputed_r2': float(r2), 'maximum_residual_error': float(np.abs(residual-frame.transfer_residual).max()),
        'maximum_standardisation_error': float(np.abs(residual/scale-frame.transfer_z).max()),
        'gene_symbol_aliases': int(frame.groupby('target_contrast_gene_name').target_contrast.nunique().gt(1).sum()),
        'historical_result_files': len(records), 'historical_model_refits': 0,
        'state_deletion_scope': 'state withheld from selection; original nuisance model is target-held-out',
        'vector_zero_semantics': 'non-significant, missing adjusted P, removed cis, or non-finite effect; indistinguishable in sparse matrix',
        'vector_scale': 'max(abs(cis_effect),0.1)', 'vector_fdr_cutoff': 0.10,
        'new_scientific_outcomes_examined': False,
    }
    (OUT / 'input_audit.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
