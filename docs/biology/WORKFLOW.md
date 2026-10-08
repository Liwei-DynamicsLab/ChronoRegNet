# Real-liver validation workflow

This module covers the real-liver application of both model stages. The public generic model packages and the liver-specific adapters have separate release boundaries. A generic array loader does not reproduce the registered liver preprocessing on its own.

## Analysis order

| Step | Recorded input and output | Execution placement | Reproduction requirement |
| --- | --- | --- | --- |
| Prepare the cohort | Registered WT metadata, 10x HDF5 and mm10 TSS reference to H5AD, training scalers and feature axes | Device A | Match cell identities; fit feature selection and scalers on training cells only; retain the original split. |
| Fit and infer ClockVAE | Scaled RNA/ATAC features to checkpoint, circular phase and concentration | Device A | Use the selected target contract and a trusted checkpoint; preserve cell order. |
| Pool observations | Phase posterior and original observations to KNN indices and all-eligible-gene pooled RNA | Device A | Thirty distinct neighbors excluding self, plus the cell itself; recompute pooling when phases change. |
| Construct candidate skeletons | Observed ATAC support, motif references and target genes to CT-specific Top20 candidates | Device A WSL | Preserve reference versions, gene/TF axes and full-cycle CT-specific skeletons. |
| Construct and fit Stage2 | Fixed expression, phase, concentration and skeletons to five CT runs | Device B | Match frozen parameters and input hashes; use epoch-500 `latest.pt` for the primary export. |
| Export network quantities | Checkpoint, parameter archive and candidate skeleton to activity and retained-edge coefficient tables | Device B | Verify checkpoint/archive equality and keep the separate 0.5%, 1% and 2% edge-selection definitions. |
| Interpret and render | Frozen exports to light/dark programs, expression/activity curves, target sets and ORA | Device A | Use the selected continuous-phase methods, database snapshots and plotted source tables. |

Execution placement describes the registered project workflow. It does not impose hardware names on future users. Exact published commands will be provided after the adapters and portable paths pass reproduction checks.

## Data and scientific definitions

The Stage1 cohort contains 20,753 WT cells and seven annotated cell types. The five Stage2 analyses are Hep.PV, Hep.CV, Endothelial, Kupffer cells and Fibroblasts. The Stage1 feature space contains 2,000 RNA and 2,000 ATAC-derived gene-activity features; the pooled Stage2 RNA axis contains 16,437 genes. Preserve the gene-axis files rather than sorting names during loading.

The observed sampling labels are ZT2, ZT6, ZT10, ZT14, ZT18 and ZT22. Predicted phase is continuous and periodic over 24 hours. A phase label joined after inference is distinct from temporal labels used by the training objective. This cohort does not provide independent single-cell phase truth; sample-ZT agreement is a consistency description.

The network is fitted continuously in phase. Light/dark summaries use the recorded boundaries at 8 and 20 hours; they do not create separate phase-window networks. In the selected weighted-mode helper, each first-harmonic edge is assigned by the analytic phase of its maximum absolute weight. Its cycle-RMS weight contributes to light or dark program strength. The TF's larger aggregate strength determines its dominant program. The plotted regulatory-activity curve is the phase-wise retained-target count on a `log2(count + 1)` scale, which is distinct from the weighted program score. Keep these definitions separate during any refactor.

The frozen expression construction includes declared, unclipped Gaussian jitter after transformation. Small negative Stage2 values from that operation are distinct from the historical Stage1 target/Softplus mismatch. Do not silently clip either input during source cleanup.

## Figures and source dependencies

The current Fig. 5a renderer is source `A01015`. The final Fig. 5b circle-and-petal display is `A01227`, which depends on `A00922`, `A00921` and `weighted_mode_selection_v9.py`. In the phase circle, coordinates are explicitly mapped to the unit circle; this inset is not a UMAP and does not demonstrate recovery of a ring-shaped manifold. The petals summarize the predicted-phase distribution by sampling ZT.

The accepted paired-effect target-only ORA display is `A00914`; its analysis is `A00920`, which imports the frozen local database parser represented by `A01239`. Its target universe is derived from eligible candidates for each cell type. Database snapshots, gene identifiers, filtering, multiple-testing rules and selected target sets must remain linked to each output. Preranked GSEA is retained as a separate analysis result and is not part of the selected manuscript figure set.

Each formal transition requires `visualization/checkpoint_figure.svg`, `checkpoint_figure.pdf`, `checkpoint_figure.png`, `source_data.csv`, `figure_manifest.json`, `visual_qa_report.json` and `decision.md`. Input hashes, parameters, seeds, plotting source and palette identity accompany the bundle. Numerical checks and actual figure inspection are both required.

## What remains before a public liver workflow

1. Preserve the author's 2026-10-03 selection of the target-aligned Stage1 and matched Stage2 results. Keep the historical standardized-target run as comparison evidence, without mixing its phase or downstream tables into the selected chain.
2. Port the 29 selected sources and their imported helpers in dependency order. Replace dated path arithmetic with explicit input/output arguments, update imports together, and preserve frozen scientific definitions.
3. Complete full-input preprocessing checks, trusted-checkpoint handling, portable data-axis validation and clean-environment reproduction. Tests that passed on small fixtures do not establish full-input equivalence.
4. Regenerate frozen tables and figures with the portable entry points. Compare numeric values and selected identities, inspect the figures, and register the new code hashes separately from historical execution sources.
5. Register source-data accessions, database versions, redistribution terms, download manifests and a permitted example. External notebook authorship and license remain unresolved.

Source dispositions and SHA-256 identities are in [source_index.tsv](../../biological_validation/source_index.tsv); the machine-readable data contract is [data_contract.json](../../biological_validation/data_contract.json). [reference_files.tsv](../../biological_validation/reference_files.tsv) documents the historical standardized-target chain only. [selected_reference_files.tsv](../../biological_validation/selected_reference_files.tsv) identifies the 126 local files of the author-selected chain without redistributing them or providing a download route. These records do not claim that the withheld adapters are ready to run.
