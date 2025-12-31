# Independent primary CD4 replication

Four searches on 6 December 2026 returned 37 ranked records from GEO, PubMed and Europe PMC, including preprints. Two records appeared in more than one query. The 35 distinct database records represented 24 study or analysis groups. Eight new studies received detailed design review. None met the requirements for testing whether a list selected in two activation states retained low response in a third.

Three datasets illustrate the limiting design features.

| Independent study | Matched experimental information | Limitation |
| --- | --- | --- |
| [Moonen et al.](https://doi.org/10.64898/2026.03.09.710372) | 7,664 gene targets and three donors | RNA sampled three days after restimulation in both screens |
| [Gate et al.](https://doi.org/10.1101/678060) | 140 gene targets and nine donors | One pooled activated RNA harvest for the screen |
| [GSE266618](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE266618) | Five sampling times and three donors, with 30 CD4 RNA libraries | One knockout and a safe-harbour editing control |

The remaining studies used a smaller gene panel, perturbations of regulatory elements, a surface-protein readout, or mouse perturbation assays. The shortlist analysis requires all three measurements in the same study for at least 100 targets matched to the original CD4 panel. Each design had a decisive exclusion before cell-level mapping. The numbers of eligible target triplets are consequently unenumerated. No new expression matrix was opened or model fitted. This bounded search leaves independent primary CD4 validation unresolved.

## Records

`queries.tsv` and `discovery.tsv` preserve the provider hit counts and first ten or fewer records in the order returned. `triage.tsv` links each unique record to its study or analysis group, including preprints and component accessions. `study_designs.tsv` gives the design, first decisive exclusion and primary sources for each detailed review. In that file, gene counts refer to the relevant RNA screen and sampling conditions refer to the human CD4 RNA arm. An unknown entry means the quantity was not verified before the design failed. The 201 proteins in the surface assay and 56 regulatory elements in the variant screen are different units from perturbed genes.

The [screening protocol](protocol.md) and [four database queries](discover.py) preceded discovery. The CD4 and melanoma comparisons were already known. The [previous perturbation screen](../independent_confirmation/metadata/perturbation_screen.md) and [melanoma panel inventory](../independent_prioritisation/candidate_designs.tsv) retain their original roles and denominators. To repeat the metadata searches against current records, run `python analyses/tcell_replication_screen/discover.py --output-dir PATH`. Search indexes can change since the archived retrieval.
