# Stage1: ClockVAE

This package provides the reviewed ClockVAE model, synthetic-data training,
deterministic phase inference, and within-group circular KNN pooling. It is a
local release candidate; neither the package nor its historical scientific
results are approved for public release.

The installable source is under `src/chronoregnet_stage1/`. The three entry
points declared in `pyproject.toml` are `clockvae-train`, `clockvae-infer`, and
`clockvae-pool`. Input and output requirements are in `input_contract.md`.
Historical source candidates under `review_candidates/` are excluded from the
distribution and must remain excluded from a public repository.
The [encoder embedding figure](../../docs/gallery/embedding_story/README.md)
is a separate render-only gallery asset, not part of the installable package.

## Execution scope

The registered synthetic array contract is the only supported training route
in this package. The real-data training option is retained in the historical
argument parser but exits before creating a run. Liver preprocessing and the
comparison of the original and target-aligned liver runs belong to
`analyses/liver/`; they are not selected by this package.

Training writes to a new run directory and refuses to overwrite a nonempty
one. It selects the checkpoint using validation total loss after KL warmup.
Exact continuation requires `last_checkpoint.pt` with matching source,
configuration, inputs, split, and execution mode. Older checkpoints are for
inference only. Historical configuration objects are deserialized when a
checkpoint is loaded, so load only locally trusted files whose provenance and
SHA-256 have been checked.

Inference requires registered cell IDs in the same order as the matrices and
metadata. It exports predicted phase, joint posterior mean, and latent
concentration as distinct quantities. Concentration is not a calibrated error
bar for the prediction head, and the two-dimensional circular mean is not a
high-dimensional encoder UMAP. Pooling sums original RNA counts from circular
neighbors within cell type and condition. Its `k` excludes the center cell,
so a pool contains `k + 1` cells. Overlapping pools must not be treated as
independent cells in downstream bootstrap analysis.

## Local package checks

The wheel builds offline, installs into a separate package target without
resolving dependencies, and imports outside the source tree using the existing
Python environment. Nine package and phase-supervision tests pass,
including prediction equality after current and three historical configuration
module names are restored from trusted test checkpoints. All three entry
points pass `--help`. These checks do not constitute a clean dependency
installation, a training rerun, or acceptance of manuscript results.

## Remaining release checks

- Reproduce installation with declared dependencies on a clean supported
  supported environment and run a bounded end-to-end fixture.
- Establish historical identity and redistribution rights for selected
  checkpoints and any external data; do not invent missing cell IDs.
- Complete biological-validation decisions, benchmark review, and required
  visualization evidence before changing authoritative results.
- Confirm rights to selected figure assets and external data, dependency
  constraints, and the public data-access route before publication. First-party
  code is covered by the repository's [MIT license](../../LICENSE).
