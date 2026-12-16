# Pooling and candidate support

Circular pooling and the candidate skeleton provide different inputs to CircaGRN.

## Circular pooling

Use inferred phase, concentration, original RNA counts and matching metadata. `chronoregnet pool --help` lists the supported count formats and axis arguments. Pool within the configured cell-type and condition groups. A neighborhood with `k = 30` contains 30 neighbors and the center cell.

Keep raw count sums, pooled circular summaries and the neighbor-index record. In the [1,000-cell workflow](../../examples/README.md) we pool within cell type using the inferred circular phase. Cells just before and after midnight can be neighbors.

For a square RNA array, use labeled H5AD or supply the actual orientation (`--rna_orientation cells_by_genes` or `--rna_orientation genes_by_cells`) with an independently recorded per-cell total (`--rna_umi_key rna_target_umi`). Match the IDs and count totals on the same feature set before pooling. Recomputing a total from an ambiguously oriented matrix would repeat the same error. Start with a new output directory and retain the pooling manifest. See the [historical input issue](../../reproduce/benchmarks/grn_inference/README.md).

## Candidate skeleton

`chronoregnet skeleton build --help` describes the registered skeleton inputs. Motif-based construction uses chromatin peaks, TF motifs, a reference genome and peak–gene links. Install the external tools described in [INSTALL.md](../../INSTALL.md) and retain the resource versions and genome build.

For a precomputed candidate skeleton, verify the TF and target axes against the downstream expression data. A toy precomputed skeleton does not test the complete motif-scanning workflow. Paper-specific candidate preparation is recorded in the selected reproduction task.

## Handoff

Use the registered transfer manifest to connect pooling outputs, the candidate skeleton and the network observations. Preserve cell identifiers and source-pool membership; the network input checks compare those identities before fitting.
