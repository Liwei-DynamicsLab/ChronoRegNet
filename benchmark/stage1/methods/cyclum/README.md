# Cyclum

**Author-selected formal refit; public-release gates remain open.**

The selected adapter fits the model returned by CyclumAutoTune for 500 final epochs at a learning rate of 0.0001 and records every final-fit loss. Four input-scale tasks and one main-comparison task completed technical and attended visual checks. The author selected these refitted results after reviewing the old-versus-new comparison. The current comparison figures use the selected refit.

The previous adapter predicted from the newly initialized final model without fitting it. Those predictions are historical evidence, not the selected results. Per-run historical executable hashes were not recorded; the original defect assessment rests on registered launch commands and preserved source snapshots. The selected adapter retains the project gene-acrophase table for orientation after prediction. Exact phase-value and orientation-weight provenance remain unresolved; see `../../priors/README.md`.

- `configs/selection.json`: selected experiment and review status.
- `data/manifest.json`: method-specific inputs and shared-data references.
- `environment/`: observed dependencies and import evidence.
- `files.tsv`: file purposes, sizes, hashes and review status.
- `results/`: author-selected formal refit output in the submission archive; large results are not bundled here.

Comparison figures and source tables are centralized under `../../figures/`. The project execution map still governs execution placement.

The selected 14-file upstream snapshot has been read in full, with its original license and authorship preserved. The supported path is `CyclumAutoTune` followed by an explicit final `train` call. Auxiliary ZIP, label-based postprocessing, binary I/O and demonstration plotting modules are not supported project interfaces. In particular, the unused ZIP module lacks required imports. Full clean installation, the prior publication decision and third-party release checks remain open. The separately prepared official-method experiment has not replaced this selected refit.
