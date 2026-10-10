# Candidate skeleton construction

`circagrn-skeleton` constructs result-blind TF-target candidate support for
Stage2. It does not fit network weights or evaluate a benchmark. Install the
[shared execution support](../execution_support/README.md) with this package. Python
dependencies and the `circagrn-skeleton` command are declared in `pyproject.toml`.

The current cohort adapter expects registered multimodal input axes and raw
HDF5 counts. It is not a general reader for arbitrary single-cell file formats.
Formal motif scans require a WSL environment with the external tools installed. The `motif_scan` provider additionally
requires FIMO, bedtools, a genome FASTA/index, a MEME motif library and, where
needed, an explicit motif-to-TF mapping. These resources are not bundled.
`tf_peak_matrix` and `tf_gene_matrix` instead accept nonnegative sparse matrices
with named axes. Their evidence semantics must be documented by the caller.

Configuration is JSON with `schema_version` equal to `1.0`. Relative input paths
resolve against the configuration file. The required sections are:

| Section | Contents |
|---|---|
| `axes` | Peak table, target-gene names and peak-gene map; optional TSS BED |
| `cohort` | AnnData, raw HDF5 and metadata paths for the registered cells |
| `tf_catalog` | TF catalog path |
| `prior` | Provider, evidence files and any scanner settings |
| `candidate` | `support_only` accessibility, no self-loops and the target-wise candidate cap |
| Root fields | `run_id`, new `output_dir` and the project `palette` file |

The `preflight` subcommand checks inputs, axes, required executables and free
space. The `build` subcommand constructs the skeleton; both require `--config`.
Use `--help` to inspect arguments. Preflight may create the output parent but
does not build the skeleton. Existing output directories are rejected unless
an eligible incomplete run is explicitly resumed with `--resume` and passes
the recorded input-identity checks.

The builder writes `skeleton_integrated.npz`, named TF/gene/peak axes, raw and
normalized priors, full and capped candidate masks, validation/audit records,
input and output hashes, and the `visualization` evidence bundle. The historical
output filename `tf_gene_top20.npz` is retained even when the configured cap
differs; consult the configuration and manifest for the actual cap.

Numeric completion is not visual acceptance. Inspect `checkpoint_figure.png`,
its SVG and source data before a formal downstream transition. The prior audit
included a WSL FIMO/bedtools fixture; packaging checks do not repeat that
external-tool validation or validate a new genome/motif resource set.

The `tests` directory contains six provider/core checks plus input-guard and
recovery tests. Dependencies and external resources still need resolved version
records and redistribution review before a public reproducibility release.
