# Biological validation

The real-liver multimodal analysis evaluates the combined ClockVAE and CircaGRN workflow. All liver-specific preparation, inference, network analysis and figures belong to this module, including steps that use the shared Stage1 or Stage2 implementations.

The author selected the target-aligned nonnegative-log1p Stage1 fit and its matched five-cell-type Stage2 results on 2026-10-03. The historical standardized-target fit remains comparison evidence. The selected results and figures are registered in the adjacent manuscript staging directory; the source candidates here have not been promoted to public entry points.

The historical fit used standardized targets with a nonnegative Softplus decoder. Approximately 49.33% of RNA targets and 43.39% of ATAC targets are negative. The selected fit retains the encoder inputs and decoder, and reconstructs nonnegative pre-standardization values instead. Native validation losses use different target scales and must not be ranked directly. Do not mix the historical phase or downstream tables with the selected chain.

## Available records

| File | Purpose |
| --- | --- |
| [Workflow and release boundary](../docs/biology/WORKFLOW.md) | Analysis order, execution placement, figure meaning and remaining release work. |
| [Data contract](data_contract.json) | Frozen cohort, axes, units, expected files and scientific interpretation. This is documentation, not an executable configuration. |
| [Historical reference files](reference_files.tsv) | Recorded sizes and SHA-256 values for the older standardized-target chain and Stage1 comparison inputs. This is not the selected target-aligned download manifest. |
| [Selected reference files](selected_reference_files.tsv) | Device-neutral identities for 126 files in the local author-selected archive. Access and redistribution remain uncleared; the table contains no download links or data files. |
| [Source index](source_index.tsv) | Selected source identities, purposes, direct imports and current publication status. |
| [Stage1 input preflight](preflight.py) | Read-only technical check of the registered selected H5AD, gene axis and scalers. It does not load a checkpoint or train a model. |

The 29 selected source candidates are registered for further portability work. Additional imported helper code is listed separately in the source index. Hash verification identifies files; it does not certify every branch, dependency or scientific interpretation. The preflight is the only executable liver-specific entry point here; no end-to-end real-liver reproduction route is currently available.

## Stage1 input preflight

Run this read-only check on Device A after obtaining the three selected files from an authorized source. It requires Python 3.10 or newer and the packages in [requirements-preflight.txt](requirements-preflight.txt). Supply explicit local paths with `--h5ad`, `--gene-names` and `--scalers`. For `--report`, choose a JSON file that does not yet exist inside an existing directory. The preflight compares all three file sizes and SHA-256 values with `selected_reference_files.tsv` before parsing them. It checks the registered cell and gene axes, WT condition, train/validation split, sample ZT labels, 2,000-feature RNA and ATAC encoder matrices, and the frozen inverse-standardization target bounds. H5AD matrices are inspected in row chunks. The NPZ is opened with `allow_pickle=False`; no checkpoint is deserialized.

The resulting JSON intentionally contains only logical file names, hashes and aggregate checks, not local input paths or cell identifiers. `TECHNICAL_PREFLIGHT_ONLY` is not a formal stage PASS: it does not authorize training, inference, Stage2 or a transition without the required visualization evidence. This check does not establish raw-data provenance, redistribution rights, training parameter equivalence or downstream numerical reproduction. A changed input hash is a hard stop; do not substitute historical `reference_files.tsv` values.

## Data access

Raw multiome inputs, reference databases and trained checkpoints are not embedded in this code repository. Public accession or deposit links and redistribution terms still need to be registered. The external liver preprocessing notebook is not distributed as first-party code. Checkpoints that require Python object deserialization must come from a trusted, hash-verified source.

The selected target-aligned checkpoint, phase, KNN, pooled expression, five cell-type-specific candidate skeletons and Stage2 outputs are identified in `selected_reference_files.tsv`. The indexed local archive was rehashed after consolidation, but it is not a public data-access route or an executable reproduction package. Do not substitute the historical hashes in `reference_files.tsv` for selected inputs.

The frozen input-chain audit passed 55 checks covering cell order, KNN neighborhoods, expression, phase, skeletons, peaks and TSS coordinates. The cohort has no single-cell phase ground truth: sample ZT describes collection time, and posterior concentration describes model uncertainty. Neither is an independent measure of single-cell phase accuracy.
