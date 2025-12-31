# Response scoring for a new dataset

This interface accepts observed target-state summaries. It compares adjusted distal-response burdens and applies a saved model without refitting. Ridge is the default. Split-calibrated boosting remains experimental. Its mean selection error exceeded that of ridge in the known-truth benchmark, with gains under some gene-detection settings. Individual scores describe relative burden under the declared measurement rules.

## Input

Supply one CSV row per target and state, with these columns:

| Column | Meaning |
| --- | --- |
| `target` | Stable perturbed-target identifier, shared across states |
| `state` | Observed condition label |
| `cis_effect` | Signed log2 fold change of the perturbed target versus controls |
| `expression` | Nonnegative mean normalized target count |
| `cell_count` | Positive number of perturbed cells |
| `guide_count` | Positive number of contributing guides |
| `distal_count` | Nonnegative number of significant genes, excluding the perturbed target |
| `tested_gene_count` | Optional number of genes actually tested; blank if unknown |
| `gene_universe_id` | Optional row-level copy of the metadata universe identifier |

Zero distal response is a measured zero. Missing response, efficacy or covariate values are rejected, not replaced by zero. An unknown tested-gene count remains missing and is flagged. The tested-gene count must not be confused with the number of measured features. Missing states are not added. No rows are silently excluded.

The accompanying JSON declares schema version, dataset and target namespace, units, direction, controls, significance rule and gene universe. `examples/response_scoring/metadata.json` is a complete template. A `columns` object can map canonical names to source columns, for example `{"target": "ensembl_id"}`. All other columns retain their names.

Define `gene_universe_sha256` as the SHA-256 of a UTF-8 text file containing the sorted, unique measured gene identifiers, one per line, with LF line endings and a final newline. Archive that file with the dataset. A matching identifier alone is not sufficient for frozen-model application. The interface checks the declared hash; the researcher remains responsible for the underlying gene list and upstream measurements.

Units are explicit and are not converted automatically. The supported schema uses log2 cis fold changes, mean normalized expression counts and Benjamini-Hochberg adjusted significance. Differing upstream conventions require an explicit, documented adapter. If an experiment changes its tested universe or upstream detection procedure, report that change and reconsider comparability before interpreting residual scores.

An optional `--effects` CSV accepts `target`, `state`, `gene` and signed `effect` columns. Declare `signed_effects` in the metadata with `unit` set to `log2_fold_change`, `normalization` to `none`, `selection` to either `all_tested_genes` or `significant_only`, and `missing` to `unavailable_not_zero`. Blank effects stay missing. Duplicate gene rows and unmatched target-state identifiers are rejected. The validated table is preserved as `signed_effects.csv`; it does not enter the scalar burden model or generate a programme statistic. Significant-only inputs remain labelled as such and are never expanded into unobserved zeros.

## Commands

Install the existing environment from `environments/requirements.txt`. From the repository root:

```text
python -m src.response_cli validate --input examples/response_scoring/training.csv --metadata examples/response_scoring/metadata.json --output outputs/example-validation
python -m src.response_cli score --input examples/response_scoring/training.csv --metadata examples/response_scoring/metadata.json --folds 3 --output outputs/example-scores
python -m src.response_cli fit --input examples/response_scoring/training.csv --metadata examples/response_scoring/metadata.json --method ridge --output outputs/example-model
```

Read `model_sha256` from `outputs/example-model/report.json`, then use that exact value as `--model-sha256`:

```text
python -m src.response_cli apply --input examples/response_scoring/application.csv --metadata examples/response_scoring/metadata.json --model outputs/example-model/model.joblib --model-sha256 MODEL_SHA256 --output outputs/example-application
```

Only load a model created locally or received from a trusted source. A checksum detects changes but does not make an untrusted joblib model safe to load. Use a new output directory for each run. Existing results are not overwritten.

## Interpretation

### Choosing a shortlist for follow-up

Choose the outcome before opening the held condition. Use observed distal counts if the question is how many genes pass the assay's detection rule. Use a prespecified adjustment if the question concerns a smaller response than expected at comparable efficacy and expression. Keep the same target panel, assay definition and follow-up budget when comparing scores.

For three measured conditions, evaluate the saved cross-fitted scores directly. The state names below match the synthetic example.

```text
python -m src.shortlist_report --scores outputs/example-scores/scores.csv --states rest early late --output outputs/example-shortlist
```

`paired_bounds.csv` compares each shortlist with ridge when present. Use `--reference-method` to name another comparator. Without ridge the default is the first method alphabetically. For every held condition the file gives the smallest and largest differences in recovery compatible with the observed counts and the difference expected under a uniform draw of the tied targets. Positive values favour the selected method. Both lists use the same allocation of the available places. The separately reported zero-count difference is observed directly. An attainable range describes ambiguity about tie membership. A sampling interval answers a different question. [Derivation and examples](../analyses/shortlist_identification/README.md).

The command uses two states to select the lowest-ranked tenth of complete targets and evaluates the third. The output contains target eligibility, every selection and a per-condition summary. Read `hit_fraction` as the fraction of the shortlist recovered in the lowest observed decile. If 20 targets share the last five places, each receives 0.25 credit. Under random selection, the expected fraction is the rounded-up budget divided by the eligible target count. The summary gives descriptive yields; the [paired cohort analysis](../analyses/endpoint_sensitivity/README.md) documents target-bootstrap uncertainty, stratified references and sparse-bin fallbacks.

A score suitable for predicting counts can change a shortlist substantially while recovering few additional low-count targets. For a new screen, include raw, efficacy-adjusted and ridge scores as comparators. Evaluate the prespecified decision in held conditions. The [simulation mixture analysis](../analyses/regime_sensitivity/README.md) describes sensitivity to the assumed ranking truth and observation process. It supplies no estimate of those assumptions in a new experiment.

`score` fits six fixed comparators using identical target-held-out folds. All observations belonging to a target remain in one fold. Hyperparameter selection for ridge uses only its outer training data. Here the `historical_hgb` label denotes the original architecture fitted on the supplied dataset, not cached predictions from the CD4 study. This is descriptive within-dataset evaluation, not independent biological validation. Fold membership and calibration targets are saved in `folds.csv`.

`fit` defaults to regularized regression. `--method calibrated_hgb` requests the experimental split-calibrated model. `apply` checks the exact units, control definition, target namespace, significance rule, gene universe, software versions and scoring implementation against the saved model. It does not change parameters, calibration or preprocessing. New dataset identifiers are permitted; incompatible measurements are rejected. Repeated training targets are retained and explicitly marked as descriptive training overlap, never independent validation.

The score is observed log1p distal burden minus the expected burden. Lower scores indicate lower response relative to the supplied covariates. Ridge scores have no prediction interval. The experimental calibrated model divides residuals by calibration-state standard deviations and supplies split-conformal log-burden intervals based on the maximum residual within a target. Those intervals concern response burden, not biological measurement error or latent mechanisms. Their interpretation requires exchangeable target clusters and the intended deployment design. A supported flag does not prove those assumptions. No conditional 95% guarantee is claimed after restricting to supported rows.

Unseen states, covariates outside training support and inadequate calibration are explicit flags. Unsupported numerical predictions remain visible but must not be treated as validated estimates. Model intervals for targets used during fitting or calibration are not eligible for a held-out coverage claim. Unknown tested-gene counts and unavailable measurement uncertainty remain separate flags.

`report.json` records input hashes, versions, denominators, runtime, process memory where available and support counts. Windows reports peak and current working-set memory. Unix reports peak resident memory and leaves current resident memory unavailable. Reported runtime excludes installation and downloads. The synthetic example tests installation and input/output behaviour only.
