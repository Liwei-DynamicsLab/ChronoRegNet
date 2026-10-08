# Tempo

**Local review candidate; not a publication-approved run.**

Posterior extraction now follows the native zero-based grid, prefers the optimal result, and rejects null-shuffle output, ambiguous steps and invalid barcode/probability axes. The four input-scale results and selected oriented main comparison retain their final phases to numerical precision. The author confirmed Tempo prior use. The archived adapter uses gene-acrophase locations during fitting and weighted orientation after prediction. The exported concentration column is ignored by the pinned Tempo implementation; its values are used by the project orientation step. Exact numerical provenance remains open; see `../../priors/README.md`.

- `configs/selection.json`: selected experiment and review status.
- `data/manifest.json`: method-specific inputs and shared-data references.
- `environment/`: observed dependencies and import evidence.
- `files.tsv`: file purposes, sizes, hashes and review status.
- `results/`: frozen historical output in the submission archive, not a new validated run.

Comparison figures and source tables are centralized under `../../figures/`. The project execution map still governs execution placement.

The selected 23-file upstream snapshot has now been read in full. File reading is not full runtime acceptance: the pinned optimizer selects a checkpoint after converting losses to strings. All eight archived loss sequences selected the same index under numeric and string comparison, so no historical change from this defect was observed in those sequences. The vendor snapshot remains unchanged.

A standardized CPU-only rerun reproduced all four prediction files and evaluation metrics exactly. Native evidence did not pass for the 60- and 600-cell runs; their phases are retained as exploratory intermediate posterior results and must be disclosed as such. The 6,000- and 10,000-cell runs passed the native gate. The pinned null calculation permutes complete gene columns and uses one shuffle. GPU sampling is disabled for this CPU-only method.

Use the project `run_tempo.py` adapter, not the vendor CLI that evaluates configuration text. The vendor SciPy compatibility function and several unused auxiliary branches have known defects; they are not approved public interfaces. Full clean installation and exact prior provenance remain open.
