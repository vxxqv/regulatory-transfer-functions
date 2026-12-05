"""Verify complete provider objects, then inspect eligibility metadata only."""

import argparse
import hashlib
import json
from pathlib import Path
import urllib.request

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

REVISION = '5119439699a8a02b0f6ebe593cf0dd373891bd37'
REPO = 'arcinstitute/PIE_replogle_nadig_essential'
BASE = f'https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/'
FILES = {
    'hepg2': (270954797, 'e7aa41777c2edb717983203802179bf8eca3760696259a0365b9f04ab94d7b89'),
    'jurkat': (322822645, '4be98f03d7cce54aa4fce46552df08d7b52e31e8632eb01254356de48689b442'),
}
METADATA_COLUMNS = ['target', 'feature', 'target_ncells', 'ref_ncells']


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--project', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    out = root / 'analyses/response_evidence/results'
    out.mkdir(parents=True, exist_ok=True)
    cache = args.project / 'data/raw/independent_confirmation/pie_20261022'
    cache.mkdir(parents=True, exist_ok=True)
    old = root / 'analyses/independent_confirmation/metadata/perturbation_candidates.tsv'
    previous = pd.read_csv(old, sep='\t')
    prior = previous.loc[previous.candidate_id.str.contains('Nadig', case=False)]
    if len(prior) != 2 or not prior.current_outcome_artifacts_opened.astype(str).str.lower().eq('false').all():
        raise RuntimeError('Previous inspection scope needs adjudication')
    frozen = {
        'date': '2026-12-05', 'provider_revision': REVISION,
        'allowed_columns': METADATA_COLUMNS,
        'expression_and_statistical_outcome_columns_opened': False,
        'eligibility': {'minimum_cells': 50, 'minimum_mapped_targets': 100,
                        'minimum_response_genes': 500, 'mapping': 'exact_case_sensitive_symbol'},
        'ranking': 'frozen_gates_then_independence_then_mapped_targets_then_genes_then_repeated_units_then_accession',
        'prior_manifest_sha256': sha(old), 'files': FILES,
        'download_total_bytes': sum(x[0] for x in FILES.values()),
        'exclusions': ['K562 and RPE1 previously inspected', 'no outcome-based target selection'],
    }
    freeze_path = out / 'metadata_opening_rules.json'
    text = json.dumps(frozen, indent=2) + '\n'
    if freeze_path.exists() and freeze_path.read_text() != text:
        raise RuntimeError('Frozen metadata rules changed')
    freeze_path.write_text(text)
    cd4_path = args.project / 'analyses/primary/results/transfer_phenotypes.parquet'
    cd4 = pd.read_parquet(cd4_path, columns=['target_contrast', 'target_contrast_gene_name'])
    cd4 = cd4.drop_duplicates().rename(columns={'target_contrast': 'cd4_target_id',
                                               'target_contrast_gene_name': 'target'})
    if cd4.target.duplicated().any():
        raise RuntimeError('Ambiguous source identifiers')
    summaries = []
    incomplete = []
    for system, (size, expected) in FILES.items():
        path = cache / f'{system}.parquet'
        if not path.exists():
            partial = path.with_suffix('.part')
            incomplete.append({'context': system, 'bytes_present': partial.stat().st_size if partial.exists() else 0,
                'provider_bytes': size, 'verified': False, 'metadata_columns_opened': False,
                'status': 'acquisition_stopped_at_response_definition_gate'})
            continue
        if path.stat().st_size != size or sha(path) != expected:
            raise RuntimeError(f'Cached object integrity failure for {system}')
        schema = pq.read_schema(path).names
        if not set(METADATA_COLUMNS).issubset(schema):
            raise RuntimeError(f'Missing metadata columns for {system}: {schema}')
        data = pq.read_table(path, columns=METADATA_COLUMNS).to_pandas()
        assert data[['target', 'feature']].duplicated().sum() == 0
        if (data.groupby('target').target_ncells.nunique() != 1).any():
            raise RuntimeError('Inconsistent target cell counts')
        targets = data.groupby('target', sort=True).agg(
            cells=('target_ncells', 'first'), control_cells_min=('ref_ncells', 'min'),
            genes=('feature', 'nunique')).reset_index()
        targets = targets.merge(cd4, how='left', on='target', validate='one_to_one')
        targets['eligible'] = targets.cd4_target_id.notna() & targets.cells.ge(50) & targets.genes.ge(500)
        targets['reason'] = np.select([targets.cd4_target_id.isna(), targets.cells.lt(50), targets.genes.lt(500)],
                                      ['no_exact_CD4_mapping', 'fewer_than_50_cells', 'fewer_than_500_genes'],
                                      default='eligible')
        targets['system'] = system
        target_file = out / f'{system}_target_metadata.tsv'
        targets.to_csv(target_file, sep='\t', index=False, lineterminator='\n')
        eligible = targets.loc[targets.eligible, ['system', 'target', 'cd4_target_id', 'cells', 'genes']]
        map_path = out / f'{system}_eligible_mapping.tsv'
        eligible.to_csv(map_path, sep='\t', index=False, lineterminator='\n')
        summary = {
            'candidate_id': f'PIE_Nadig_{system}_20261022', 'accession': 'GSE264667',
            'context': system, 'role': 'metadata_only_candidate',
            'previous_outcome_inspection': False, 'new_outcome_inspection': False,
            'provider_url': BASE + f'de/{system}.parquet', 'provider_sha256': expected,
            'local_sha256': sha(path), 'bytes': size, 'columns_read': METADATA_COLUMNS,
            'schema_columns': schema, 'targets': len(targets),
            'mapped_targets_before_cell_filter': int(targets.cd4_target_id.notna().sum()),
            'eligible_targets': len(eligible),
            'eligible_targets_with_200_cells': int((eligible.cells >= 200).sum()),
            'genes_in_full_table': int(data.feature.nunique()),
            'minimum_genes_eligible': int(eligible.genes.min()) if len(eligible) else None,
            'minimum_control_cells': int(targets.control_cells_min.min()),
            'target_metadata_sha256': sha(target_file), 'mapping_sha256': sha(map_path),
            'non_targeting_controls': 'provider_readme_non_targeting_reference',
            'guide_resolved': False, 'donor_resolved': False, 'matched_activation_states': 1,
            'licence': 'no_dataset_licence_stated_in_pinned_provider_card',
            'target_count_gate': len(eligible) >= 100,
            'gate_status': 'unavailable_incompatible_response_definition',
            'source_metadata': 'https://huggingface.co/datasets/' + REPO + '/blob/' + REVISION + '/README.md',
        }
        summaries.append(summary)
        print(json.dumps({k: summary[k] for k in ['candidate_id', 'eligible_targets', 'eligible_targets_with_200_cells', 'gate_status']}), flush=True)
    summaries.sort(key=lambda r: (-r['eligible_targets'], -r['minimum_genes_eligible'], r['context']))
    for rank, row in enumerate(summaries, 1):
        row['selection_rank'] = rank
        row['selected'] = False
    (out / 'metadata_verification.json').write_text(json.dumps({
        'date': '2026-12-05', 'metadata_rules_sha256': sha(freeze_path),
        'metadata_rules_sha256_lf': hashlib.sha256(freeze_path.read_text().encode('utf-8')).hexdigest(),
        'metadata_rules_hash_scope': 'raw hash at execution; LF text hash is portable across Git checkouts',
        'old_manifest_unchanged': sha(old) == frozen['prior_manifest_sha256'],
        'independent_studies': 1, 'contexts': len(FILES),
        'outcome_arrays_opened': False, 'models_fitted': 0, 'candidates': summaries,
        'incomplete_acquisitions': incomplete,
        'response_definition_gate': {
            'required': 'Welch t test of log-normalized expression; BH below 0.05 and absolute mean difference above 0.10',
            'released': 'Mann-Whitney U test with CP10k normalization; no log-expression variance supplied',
            'decision': 'unavailable',
            'reason': 'Released summaries cannot reconstruct the required response definition and covariates exactly.',
            'new_harmonized_protocol_required': True,
        },
        'scope': 'Technical portability only. Cell-line contexts are not independent primary T-cell state replication.'
    }, indent=2) + '\n')


if __name__ == '__main__':
    main()
