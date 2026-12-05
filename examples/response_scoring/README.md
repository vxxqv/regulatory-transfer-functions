# Synthetic response-scoring example

These generated inputs test installation, schema validation and frozen-model application. They contain no biological observations and provide no validation of regulatory hypotheses. The example is released under the repository MIT license.

`training.csv` contains 120 targets across three states. `application.csv` contains 24 different targets across the same states. `metadata.json` declares units, a synthetic control and the measured gene universe. `gene_universe.txt` defines the 1,000 measured synthetic gene identifiers. The tested-gene count is 999 after excluding the perturbed target. Counts are drawn directly from a Poisson distribution; the declared significance rule exercises the schema and was not used to generate P values.

Use the commands in [the interface guide](../../docs/response-scoring-interface.md). `generate_example.py` recreates the input files with seed 137. `expected.json` records deterministic row counts and selected ridge predictions from the pinned environment. Tests compare numeric predictions within the stated tolerance and do not require byte-identical model serialization.

Use a separate output directory for each command. The example can be run from any working directory when the repository is installed on Python's module search path. No original study data or private project folders are required.
