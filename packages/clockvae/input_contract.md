# Stage1 inputs and outputs

The public training entry accepts the registered synthetic NPY contract.
It preserves the reviewed scientific defaults, including their phase supervision.
Do not substitute sample collection ZT for unknown single-cell phase in a new
real dataset. The liver H5AD training adapter remains under biological-validation
review and is rejected by the public training entry before creating outputs.

## Training arrays

All cell-level arrays share the same row order. Feature selection and ordering
must match the selected model configuration, including its anchor genes.
Mouse uses 2,000 features; human adds the configured anchor panel to 2,000 HVGs.

| File | Meaning |
|---|---|
| `x_rna.npy` | Finite floating-point RNA reconstruction targets, cells by selected features. |
| `x_atac.npy` | Finite floating-point gene-activity targets on the same cell axis. |
| `theta_true.npy` | Known synthetic phase in radians. |
| `ct_labels.npy` | Integer, zero-based cell-type labels within the model vocabulary. |
| `sample_ids.npy` | Integer indices into `sample_zt.npy`, one per cell. |
| `sample_zt.npy` | Sampling hours for the sample axis, not necessarily one value per cell. |
| `gene_names.txt` | One RNA feature name per line in matrix-column order. |
| `condition_ids.npy` | Optional integer condition labels; the selected training route uses one condition. |
| `x_rna_raw.npy`, `x_atac_raw.npy` | Optional recorded raw arrays; never reconstruct these from normalized targets. |

The selected Softplus decoders output nonnegative values. The registered
synthetic targets are compatible with this range. Centered real-data targets
must not be passed to this training route as if the liver contract had been
resolved. The target-aligned liver comparison is a separate candidate study.

## Inference

`clockvae-infer` requires `x_rna.npy`, `x_atac.npy`, `ct_labels.npy`, a registered
`cell_ids.npy` axis and a CSV metadata table with the same unique cell IDs in
the same order. `condition_ids.npy` is optional. The checkpoint records model
configuration, training modality switches and weights. Only load trusted local
checkpoints whose provenance and checksum have been verified: historical
configuration objects require Python pickle deserialization.

Outputs include `stage1_phases.npy` (predicted radians), `stage1_kappa.npy`
(latent concentration), `stage1_mu.npy` (two-column latent mean on the circle),
`stage1_z_phase.npy`, per-cell CSV data and an input/output manifest.
Latent concentration is not a calibrated prediction error bar, and the circular
mean is not a high-dimensional encoder UMAP.

## Pooling

`clockvae-pool` reads the phase exports, original RNA counts and matching cell,
gene and metadata axes. It groups by cell type and condition, selects circular
neighbors and sums raw counts without expression weights. `k` excludes the
center cell, so a pool contains `k + 1` cells. Posterior first moments are pooled
separately. Count-matrix, neighbor and identity outputs retain their provenance.
Use `clockvae-pool --help` for the MTX and H5AD input alternatives.

Formal Stage2 handoff requires the registered identity and uncertainty contract
and a reviewed stage evidence bundle. File generation alone does not authorize
the next scientific stage. Historical overlapping KNN pools are not automatically
compatible with a bootstrap that requires disjoint source cells.
