"""Index frozen scientific summaries without recomputing statistics."""

import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'analyses/response_evidence/results'
SOURCES = [
    'primary/results/buffering_deletion_summary.csv',
    'primary/results/transfer_stability_summary.csv',
    'vectors/results/composition_sensitivity_summary.csv',
    'state_response_decomposition/results/summary_estimates.tsv',
    'state_response_decomposition/results/associations.tsv',
    'state_response_decomposition/results/availability_gates.tsv',
    'state_response_decomposition/results/heldout_prediction_comparison.tsv',
    'replication/results/condition_summary.csv',
    'replication/results/transfer_class_summary.csv',
    'guide_concordance/results/hypothesis_tests.csv',
    'guide_concordance/results/availability_gates.csv',
    'guide_dose_response/results/hypothesis_decisions.csv',
    'guide_dose_response/results/model_metrics.csv',
    'guide_dose_response/results/nonlinear_comparisons.csv',
    'guide_dose_response/results/negative_controls.csv',
    'guide_dose_response/results/unavailable_estimands.csv',
    'molecular_cascade/results/hypothesis_decisions.csv',
    'external_benchmark/results/hypothesis_decisions.csv',
    'external_benchmark/results/model_comparison.csv',
    'transportability/results/hypothesis_decisions.csv',
    'context_dynamics/results/independent_state_validation.csv',
    'information_retention/results/hypothesis_decisions.tsv',
    'information_retention/results/decoder_summary.tsv',
    'natural_genetics/results_audit_corrected/hypothesis_tests.csv',
    'disease/results/model_uncertainty.csv',
    'disease/results/amplified_disease_enrichment.csv',
    'causal_triangulation/results/locus_grades.csv',
    'causal_triangulation/results/unavailable_tests.csv',
    'grn_benchmark/results/paired_method_contrasts.csv',
    'grn_benchmark/results/dataset_heterogeneity.csv',
    'grn_benchmark/results/unavailable_datasets.csv',
    'compositionality/results/hypothesis_decisions.tsv',
    'independent_confirmation/results/hypothesis_decisions.tsv',
    'independent_confirmation/results/perturbation_hypothesis_decisions.tsv',
    'independent_confirmation/results/genetic_hypothesis_decisions.tsv',
    'multiverse/results/scalar_family_summary.csv',
    'multiverse/results/validation_family_summary.csv',
    'multiverse/results/scalar_unavailable.csv',
    'multiverse/results/validation_unavailable.csv',
    'network_decomposition/results/residual_gain_metrics.csv',
    'network_decomposition/results/external_degree_preserving_summary.csv',
    'supplementary_nulls/results/s09_null_summary.csv',
    'supplementary_nulls/results/s12_negative_disease_summary.csv',
    'supplementary_disease/results/s14_locus_grades.csv',
    'supplementary_disease/results/s14_unavailable_tests.csv',
    'supplementary_disease/results/s15_ancestry_availability.csv',
]
JSON_FIELDS = {
    'primary/results/primary_results.json': ['primary_rows', 'primary_targets', 'complete_three_state_targets', 'out_of_fold_r2', 'median_context_switch', 'transfer_class_counts'],
    'vectors/results/vector_results.json': ['components', 'rows', 'targets', 'genes', 'reference_explained_variance', 'nonzero_response_coefficients', 'median_module_js_divergence', 'median_oof_reconstruction_cosine', 'median_response_cosine'],
    'state_response_decomposition/results/audit.json': ['targets', 'nonzero_targets', 'zero_energy_targets', 'mean_core_fraction', 'matched_null_mean', 'matched_null_p', 'interpretation'],
    'replication/results/replication_results.json': ['rows', 'targets', 'median_observed_correlation', 'median_random_correlation', 'median_correlation_delta', 'target_cluster_bootstrap_ci_95', 'target_sign_flip_p'],
    'guide_dose_response/results/audit.json': ['eligible_guide_rows', 'eligible_target_states', 'targets', 'target_specific_nonlinearity_estimable', 'donor_held_out_estimable'],
    'guide_concordance/results/audit.json': ['complete_denominator', 'primary_denominator', 'released_pairs', 'eligible_pairs', 'eligible_targets', 'target_specific_underpowered'],
    'molecular_cascade/results/audit.json': ['eligible_regulators', 'eligible_regulator_target_states', 'primary_target_state_denominator', 'response_edge_denominator', 'evidence_tier_counts', 'edge_class_counts', 'direct_regulation_claims', 'unavailable_estimands', 'activity_limitation'],
    'external_benchmark/results/benchmark_results.json': ['eligible_targets', 'primary_decision', 'primary_delta_r2', 'primary_delta_r2_ci_95', 'models'],
    'grn_benchmark/results/paired_grn_audit.json': ['availability', 'decisions', 'heterogeneity', 'limitations'],
    'disease/results/disease_results.json': ['diseases', 'clusters', 'real_disease_rows', 'amplified_disease_tests', 'amplified_disease_fdr_significant', 'size_state_auroc', 'transfer_augmented_auroc', 'transfer_minus_size_state_auroc', 'negative_control_rows', 'negative_control_significant_links'],
    'natural_genetics/results/natural_genetics_results.json': ['pairs', 'direction_agreement', 'score_spearman_rho'],
    'natural_genetics/results_audit_corrected/natural_genetics_results.json': ['correction_id', 'pre_effect_selection_rows', 'identity_eligible_pairs', 'identity_ineligible_zero_or_nonfinite_pairs', 'primary_overall_direction_agreement', 'primary_overall_direction_ci_95', 'primary_overall_direction_q_fixed_16', 'primary_overall_score_spearman', 'primary_overall_score_q_fixed_16'],
    'context_dynamics/results/audit.json': None,
    'encode_validation/results/encode_validation_results.json': None,
    'manifold/results/manifold_results.json': None,
    'causal_triangulation/results/causal_triangulation_results.json': None,
    'loci/results/locus_results.json': None,
    'multiverse/results/rerouting_multiverse_results.json': None,
    'independent_confirmation/results/molecular_availability_audit.json': ['decision', 'hypotheses', 'denominators', 'gates', 'reason'],
}


def digest(path):
    return hashlib.sha256(path.read_text(encoding='utf-8').encode('utf-8')).hexdigest()


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream, delimiter='\t' if path.suffix == '.tsv' else ','))


def category(record):
    status = record.get('decision', record.get('status', 'descriptive'))
    if 'unavailable' in status or status == 'not_tested':
        return status, 'unavailable'
    if 'underpowered' in status:
        return status, 'underpowered'
    if status.startswith(('passed', 'supported')):
        return status, 'supported_with_source_qualification'
    if 'failed' in status:
        return status, 'not_supported_or_contradictory'
    if 'heterogeneous' in status:
        return status, 'heterogeneous'
    if status == 'unresolved':
        return status, 'unresolved'
    return status, 'descriptive'


def write_table(path, records):
    fields = list(records[0])
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fields, delimiter='\t', lineterminator='\n')
        writer.writeheader()
        writer.writerows(records)


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    records, index = [], []
    for suffix in SOURCES:
        path = ROOT / 'analyses' / suffix
        rows = read_csv(path)
        index.append({'source_path': path.relative_to(ROOT).as_posix(), 'sha256_lf': digest(path), 'rows_indexed': len(rows), 'extraction': 'every_source_row', 'authority': 'current_frozen_summary'})
        for number, row in enumerate(rows, 1):
            status, evidence = category(row)
            records.append({'branch': suffix.split('/')[0], 'source_path': index[-1]['source_path'],
                'source_record': str(number), 'status_as_reported': status, 'evidence_category': evidence,
                'authority': 'current_frozen_summary', 'source_row_json': json.dumps(row, ensure_ascii=True, sort_keys=True)})
    for suffix, fields in JSON_FIELDS.items():
        path = ROOT / 'analyses' / suffix
        original = json.loads(path.read_text(encoding='utf-8'))
        selected = {key: original[key] for key in fields} if fields is not None else original
        authority = 'superseded_by_NG-AUDIT-01' if suffix == 'natural_genetics/results/natural_genetics_results.json' else 'current_frozen_summary'
        index.append({'source_path': path.relative_to(ROOT).as_posix(), 'sha256_lf': digest(path), 'rows_indexed': len(selected), 'extraction': 'declared_scientific_fields', 'authority': authority})
        for key, value in selected.items():
            records.append({'branch': suffix.split('/')[0], 'source_path': index[-1]['source_path'],
                'source_record': key, 'status_as_reported': 'see_source_qualified_result',
                'evidence_category': 'descriptive', 'authority': authority,
                'source_row_json': json.dumps(value, ensure_ascii=True, sort_keys=True)})
    write_table(OUT / 'retained_results.tsv', records)
    write_table(OUT / 'source_index.tsv', index)
    validate()


def validate():
    index = read_csv(OUT / 'source_index.tsv')
    results = read_csv(OUT / 'retained_results.tsv')
    counts = {}
    for item in index:
        path = ROOT / item['source_path']
        assert digest(path) == item['sha256_lf'], item['source_path']
        source = json.loads(path.read_text()) if path.suffix == '.json' else read_csv(path)
        included = [r for r in results if r['source_path'] == item['source_path']]
        assert len(included) == int(item['rows_indexed'])
        for row in included:
            exact = source[row['source_record']] if path.suffix == '.json' else source[int(row['source_record']) - 1]
            assert json.loads(row['source_row_json']) == exact
        counts[item['source_path']] = len(included)
    (OUT / 'register_verification.json').write_text(json.dumps({
        'source_files': len(index), 'retained_records': len(results),
        'all_extracted_values_match_source': True, 'historical_files_changed': False,
        'statistical_refits': 0, 'extraction_script_sha256_lf': digest(Path(__file__)),
        'hash_definition': 'SHA256 of UTF-8 text with LF newlines; values and whitespace otherwise unchanged',
        'records_per_source': counts}, indent=2) + '\n')
    print(f'Verified {len(results)} records from {len(index)} scientific summaries.')


if __name__ == '__main__':
    build()
