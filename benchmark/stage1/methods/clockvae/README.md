# ClockVAE

**Local review candidate; not a publication-approved run.**

Frozen-checkpoint inference, not a training-time baseline. The adapter now stages the required cell_ids.npy and a CSV with the same identifiers and order. A boundary fixture passes; a complete clean-install inference run against the assembled public package remains open.

For the packaged inference module, the adapter verifies that the installed module resolves to the registered source file and runs it with `python -m`. The legacy script path remains available. The packaged route passed mocked adapter tests but has not been compared against the selected checkpoint and input.

- `configs/selection.json`: selected experiment and review status.
- `data/manifest.json`: method-specific inputs and shared-data references.
- `environment/`: observed dependencies and import evidence.
- `files.tsv`: file purposes, sizes, hashes and review status.
- `results/`: frozen historical output in the submission archive, not a new validated run.

Comparison figures and source tables are centralized under `../../figures/`. The project execution map still governs execution placement.
