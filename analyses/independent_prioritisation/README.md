# Independent three-condition benchmark

Frangieh et al. perturbed 248 genes in patient-derived melanoma cells under control, interferon gamma and tumour-infiltrating lymphocyte co-culture conditions. We used this independent knockout experiment to test whether better prediction of detected transcriptional burden translates to better selection of low-response targets in another condition. This is a replication of the scoring procedure in a different assay. It uses locally fitted nuisance models and cannot establish CD4 biology, CRISPRi efficacy or zero-shot transportability.

[Primary study](https://doi.org/10.1038/s41588-021-00779-1) Â· [Original data](https://singlecell.broadinstitute.org/single_cell/study/SCP1064) Â· [Harmonised RNA release](https://zenodo.org/records/13350497) Â· [Harmonisation methods](https://doi.org/10.1038/s41592-023-02144-y).

The protocol was locked before expression values were opened. The CD4-matched panel required 100 complete targets. The independent studyâ€™s native panel had its own prespecified 100-target minimum. The studyâ€™s three measured conditions are biological exposure groups in one melanoma model. Different guides, donors or technical batches do not define additional conditions.

## Inputs

Download the 1,458,928,348-byte RNA H5AD from Zenodo record 13350497. The provider reports MD5 `dc438f53c476a3dd562898654d48ed15`. The local SHA256 is in `results/metadata_lock.json`. Validation reads only observation and feature metadata before the complete target mapping is locked.

`guide_design.tsv` contains the 1,502 identifiers in [Supplementary Table 1 of the primary study](https://media.springernature.com/full/springer-static/esm/art%3A10.1038%2Fs41588-021-00779-1/MediaObjects/41588_2021_779_MOESM3_ESM.xlsx). The workbook SHA256 is `dd7b00043163537c36ec8dd21226ad2cafef8200b310c88355641601eb81e2da`. The table uses 744 targeting guides, 379 no-site guides and 379 intergenic guides. We retained cells with a single design-matched targeting guide or a single no-site guide. The harmonised `control` label alone is insufficient. Counts for unassigned, intergenic and multiple-guide cells remain in the inventory.

The [scPerturb processing notebook](https://github.com/sanderlab/scPerturb/blob/b69f72a070a92bcbaf41e7f9897b11598109ab48/dataset_processing/notebooks/data_processing_JS.ipynb) reconstructs rounded counts from the original studyâ€™s normalised expression and library sizes. We use that released count matrix. Within each cell we divide by the reconstructed library size, scale to 10,000 and apply the natural-log one-plus transformation. Welch tests compare each target with same-condition no-site guide controls. Benjamini-Hochberg correction includes every released feature. A distal hit has adjusted P < 0.05 and absolute mean difference â‰¥ 0.10. The perturbed gene is excluded from the hit count. These cell-level endpoints measure the assay under the stated processing and differ from the original CD4 donor-aware summaries.

## Reproduction

From the repository root, use a clean checkout and the study dependencies.

~~~sh
python -m analyses.independent_prioritisation.prepare /path/FrangiehIzar2021_RNA.h5ad
python -m analyses.independent_prioritisation.reconstruct /path/FrangiehIzar2021_RNA.h5ad
python -m analyses.independent_prioritisation.evaluate
~~~

The reconstruction and evaluation commands will stop if their completed outputs already exist. For a fresh run, use a working copy with the generated outcome and evaluation files omitted. Keep the protocol, original guides and metadata lock. Full matrices and scratch buffers are local. Outputs include every eligible target and condition, model-specific folds and decisions, paired bootstrap draws, matched permutations, interval coverage and all excluded target rows.

The primary prediction contrast subtracts ridge RÂ² from calibrated boosting RÂ². The decision contrast subtracts the candidate-selected held-condition burden from ridge-selected burden. Higher values favour the candidate for both contrasts. A joint replication requires the lower prediction bound to exceed zero and the upper decision bound to lie below the prespecified 0.10 SD practical margin. Bounds use 2,000 paired whole-target resamples and condition on fitted scores. The unadjusted log-burden contrast is also reported in its original units.

The native panel included 201 complete targets. Among 104 CD4-matched targets, 99 met coverage in every condition, below the minimum of 100. The native panel selected 21 targets per held condition. Calibrated boosting had lower target-held-out R² than ridge (difference -0.1714, paired 95% CI -0.2994 to -0.0539). The adjusted selection gain was -0.0231 SD (-0.2413 to 0.1895). The interval includes the 0.10 SD practical margin. Both parts of the joint finding are reported in `results/decision.json`.

An independent check found that floating-point division could separate mathematically tied mean ranks. The shared selector uses integer midranks before applying the target-ID tie rule. The correction changed one co-culture selection. Superseded estimates and changed flags appear in the two tie-correction tables. The existing target-held-out predictions were reused.

To reproduce the decision comparison from archived scores in a separate directory, run `python -m analyses.independent_prioritisation.evaluate --frozen-scores --output work/external_replay`. Run `python -m analyses.independent_prioritisation.verify` to check the archived selections, folds, bootstrap quantiles and permutation tests.
