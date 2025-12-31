# Regulatory Transfer Functions

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.22804222.svg)](https://doi.org/10.5281/zenodo.22804222)

Code and frozen results for comparing distal transcriptional response scores after CRISPR interference. The workflow adjusts significant-gene burden for cis effect and observability, compares target prioritisation across measured states, and reports programme composition and external prediction limits.

## Score a new dataset

Supply a target-state summary and metadata describing units, controls, significance rules and the gene universe. Start with the [example workflow](examples/response_scoring/README.md) and [input specification](docs/response-scoring-interface.md).

```text
python -m src.response_cli validate --input examples/response_scoring/training.csv --metadata examples/response_scoring/metadata.json --output work/example-validation
```

Ridge is the default scoring model. Calibrated boosting predicted distal burden better in primary CD4 cells, but its selected targets had higher burden in the held state. Across 880 rankable simulated datasets, boosting selected 1.62 percentage points more targets outside the true bottom decile than ridge. It improved recovery in five of six gene-detection settings. In an independent melanoma screen of 201 targets, ridge predicted burden better and the selection contrast remained inconclusive. [Simulation results](analyses/response_simulation/README.md) and [independent screen](analyses/independent_prioritisation/README.md).

See the [score definitions](docs/response-score-definition.md), [comparison protocol](docs/response-scoring-protocol.md), [interpretation limits](docs/response-scoring-interpretation.md), and [retained evidence](analyses/response_evidence/README.md). Historical results are preserved, including negative and unavailable analyses.

## Evaluate a shortlist

The [shortlist report](docs/response-scoring-interface.md#choosing-a-shortlist-for-follow-up) evaluates the same 10% follow-up budget using saved scores. All three CD4 states had more zero-count targets than bottom-decile places. The [endpoint comparison](analyses/endpoint_sensitivity/README.md) retains those ties and compares the same lists under raw, ridge-adjusted and stratified outcomes. The [simulation weights](analyses/regime_sensitivity/README.md) show where the preferred method changes. Eight additional [primary T-cell study designs](analyses/tcell_replication_screen/README.md) were reviewed for three-state replication.

The [attainable recovery limits](analyses/shortlist_identification/README.md) report every bottom-decile contrast compatible with the count ties. A [zero-count prediction model](analyses/direct_decision/README.md) improved probability accuracy in CD4 cells. At 440 places per state, its yield was 62.43%, compared with 62.02% for a rule based on zero counts in the other two states. In the [paired-guide comparison](analyses/paired_guide_validation/README.md), those two source zeros were associated with a 57.83 percentage point higher held-state zero rate using the same guide and a 7.73 point difference using its partner. The [donor-pair test](analyses/donor_validation/README.md) gave a 0.38 percentage point difference between zero-history and random selection across all three partitions in both directions (95% target-bootstrap interval -1.47 to 2.69). The [independent CD4 test](analyses/cross_lab_shortlists/README.md) records its locked target lists and the source data still required for evaluation.

## Contents

- `config` contains frozen model, validation, and sensitivity settings.
- `data_manifest` records source accessions, versions, checksums, and redistribution decisions.
- `workflow` and `src` contain ingestion, quality control, modelling, and statistical utilities.
- `analyses` contains executable analysis blocks and frozen machine readable results.
- `tables` contains compact result tables with complete denominators and exclusions.
- `tests` checks schemas, estimands, resampling, causal gates, and release integrity.
- `docs` contains the protocol, data dictionary, evidence graph, glossary, and reproduction guide.

## Reproduction

Create the environment from `environments/environment.yml` or `environments/requirements.txt`, then run the focused checks from the repository root.

```text
python -m pytest
```

Large upstream datasets are not duplicated. Their acquisition records and integrity checks are listed in `data_manifest/sources.tsv`. Frozen processed results are included where source terms permit redistribution.

Versioned releases are archived at [Zenodo](https://doi.org/10.5281/zenodo.22804222). The response-scoring revision on the main branch extends the archived release; it is not yet a separate archived version.

## Author

Vivaan Patni, Independent Researcher

## License

Code is available under the MIT License. Source datasets remain subject to their original licenses and access terms.
