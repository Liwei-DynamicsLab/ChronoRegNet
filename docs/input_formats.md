# Input formats

ChronoRegNet uses named cell, gene and TF axes. Match cells by identifiers before arranging arrays; row counts alone do not establish alignment.

## ClockVAE

The registered array route expects aligned RNA and ATAC-derived gene-activity matrices. The ATAC input at this stage is gene activity, not a raw peak matrix. The preprocessing choice and reconstruction target scale must match the selected configuration.

| Input | Meaning |
| --- | --- |
| `x_rna.npy`, `x_atac.npy` | Finite, nonnegative log1p cell-by-feature arrays for the synthetic route |
| `ct_labels.npy` | Integer cell-type labels in the model vocabulary |
| `sample_ids.npy`, `sample_zt.npy` | A cell-length nonnegative integer index into the sample-level ZT-hours vector |
| `condition_ids.npy` | Optional integer condition labels; omission assigns one condition |
| `gene_names.txt` | Ordered feature identifiers |
| `cell_ids.npy` | Unique cell identifiers required for inference and downstream handoff |
| Metadata CSV | Matching cell IDs, cell types and other registered covariates |
| `theta_true.npy` | Cell-length generating phase in radians; required by the synthetic loader for reporting |
| `x_rna_raw.npy`, `x_atac_raw.npy` | Optional original-count arrays retained for raw-count export |

The synthetic loader accepts sample ZTs 0, 4, 8, 12, 16 and 20 h. Cell metadata must preserve exactly the matrix row order; inference checks its `cell_id` column against `cell_ids.npy`. The model configuration fixes feature dimensions and label vocabularies. The example generator supplies that contract; an arbitrary real dataset is not interchangeable with it.

Sampling ZT supplies weak supervision in the manuscript protocol; it is distinct from the unknown true cellular phase. Do not relabel sampling ZT as generating ground truth for evaluation. The generic array entry and the frozen liver preparation route have different preparation contracts; follow the selected [liver workflow](../reproduce/liver/README.md) for the manuscript analysis.

Softplus decoders output nonnegative reconstruction values. Keep encoder normalization separate from reconstruction targets and preserve the fitted training scalers. Centered negative targets are incompatible with that output range.

## Circular pooling

Pooling requires original RNA counts, inferred phase, concentration and the same cell IDs. Pools remain within the configured cell-type and condition groups. `k` counts neighbors excluding the center, giving `k + 1` members. Retain neighbor indices, raw count sums and circular summaries; these are inputs to downstream identity checks.

## Candidate skeleton

A candidate network has an explicit TF axis, target-gene axis and candidate support. Motif construction additionally uses peaks, genome coordinates, motifs and peak–gene links. A precomputed skeleton is valid only with its registered axes and provenance.

## CircaGRN

The runner consumes pooled expression, gene names, phase and concentration, cell type, pre-jitter log library size, cell IDs, the skeleton and the transfer manifest. Optional covariates must be registered on the same cell axis. The manifest records file sizes and SHA-256 identities and links the pooling-neighbor record. Refer to `chronoregnet grn check --help` for the installed flags.

Large datasets and trained models are acquired through the [data records](../reproduce/data/README.md), not inferred from example filenames. Historical checkpoints may contain Python configuration objects; use checkpoints with known provenance and the documented compatibility loader.
