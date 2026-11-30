# Pooling and candidate support

Circular pooling and the candidate skeleton provide different inputs to CircaGRN.

## Circular pooling

Use inferred phase, concentration, original RNA counts and matching metadata. `chronoregnet pool --help` lists the supported count formats and axis arguments. Pool within the configured cell-type and condition groups. A neighborhood with `k = 30` contains 30 neighbors and the center cell.

Keep raw count sums, pooled circular summaries and the neighbor-index record. The [eight-cell example](../../examples/README.md) demonstrates neighbors across midnight. It is a local illustration, not an independent biological replicate design.

## Candidate skeleton

`chronoregnet skeleton build --help` describes the registered skeleton inputs. Motif-based construction uses chromatin peaks, TF motifs, a reference genome and peak–gene links. Install the external tools described in [INSTALL.md](../../INSTALL.md) and retain the resource versions and genome build.

For a precomputed candidate skeleton, verify the TF and target axes against the downstream expression data. A toy precomputed skeleton does not test the complete motif-scanning workflow. Paper-specific candidate preparation is recorded in the selected reproduction task.

## Handoff

Use the registered transfer manifest to connect pooling outputs, the candidate skeleton and the network observations. Preserve cell identifiers and source-pool membership; the network input checks compare those identities before fitting.
