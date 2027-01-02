# Liver biological validation

We provide [source tables, numerical checks and panel redraws](../figures/liver/README.md) for Figure 4 and Figures S8–S10. Use these tables to inspect the manuscript quantities without retraining. The paired mouse-liver study is available from [GEO GSE288579](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE288579). We do not redistribute raw matrices or checkpoints.

## Manuscript analysis

We classify inferred peak hours in [0, 12) as Light dominant and [12, 24) as Dark dominant. Both windows use the same unshifted ZT-anchored axis. Before this revision the repository used [8, 20) and its complement. Do not mix older membership tables, cached summaries or ORA results with the current panels.

- In [programs.py](analysis/programs.py), we classify edges retained at least once at 1% by their continuous, analytic maximum absolute weight. We rank TFs by the RMS strength of outgoing edges and display six per program.
- In [enrichment.py](analysis/enrichment.py), we use the recorded maximum absolute weight on the 96-point grid (column `abs_peak_zt_h`). This distinction can change the classification of peaks close to a boundary. We use target-only enrichment for Figure S10A–C. Endpoint sets that also contain regulators are a separate diagnostic.
- In [klf10.py](analysis/klf10.py), we distinguish atlas membership before selection from conditional binding evidence after 1% selection. Of 1,154 distinct atlas targets, 850 occur in the union of the two fitted hepatocyte networks. Figure 4H uses the 832 targets fitted in Hep.PV. We assess independent binding evidence only for the 11 of 531 retained Hep.PV targets listed in the functional table.

## Model and data requirements

We use the selected 99-seed-gene ClockVAE input (99 seed genes plus 1,901 background genes), random seed 42, lambda_reg 0.1 and epoch 133 checkpoint. This is distinct from the historical target-aligned fit. Phase follows the selected original theta_hat path. Pooling uses 30 neighbours plus each cell itself. The five fitted cell types are Endothelial, Fibroblasts, Hep.CV, Hep.PV and Kupffer; their primary GRN checkpoints are epoch-500 latest checkpoints.

We estimated phase for 20,753 wild-type nuclei from seven cell types. Each of the five cell types used for network fitting had at least 31 nuclei at every sampling ZT, giving 20,336 nuclei in total. Stage2 uses a 16,437-gene axis and a 451-TF axis. `workflows/train.py` applies the accepted nonnegative reconstruction-target adapter to the hash-checked training source. `analysis/export_tf_activity.py` exports the selected GRN coefficients and TF activities. The former release attachment `liver-training-source.zip` has been withdrawn. We keep its size and hash in `configs/selection.json` for local verification. `configs/runtime_derivation.json` retains the historical and portable identity of every source file. Supply the extracted root as `--snapshot-root` and the separately registered `--input` directory to the training adapter.

`configs/selection.json` records the current scientific selection. The paired raw data, trained weights and external motif/reference resources need stable access locations before this workflow can be reproduced from a clean download. The actual selected application also requires its liver-specific preprocessing and training adapter; the generic ClockVAE synthetic-array route is not a substitute.

```bash
python reproduce/liver/workflows/train.py --snapshot-root /path/to/extracted/runtime --input /path/to/selected/liver/input --output /path/to/new/run
```

The default command checks source identities, input acceptance and frozen settings. Add `--run` only after checking available compute resources. The runner rejects changed inputs and an existing output directory. We have not rerun this frozen fit as part of the repository migration.

For an existing copy of the source archive, consult the [data asset index](../data/README.md) for local verification. There is no active release download for this input. Without the archived source and prepared inputs, the selected training workflow cannot be reproduced from this repository alone.

The archive includes the registered candidate-gene table and English source notes. Historical source bytes remain identified in the derivation record; portable source bytes have their own hashes. The adapter accepts the reviewed portable identities. Original raw matrices, accepted input metadata and trained weights remain separate assets. Do not rename an old archive or edit a source hash to bypass this distinction.

## Execution order and contents

| Entry point | Purpose | Review boundary |
|---|---|---|
| `workflows/prepare_inputs.py` | Rebuild the training-only 1% RNA-detection seed selection and 2,000 matched features from raw 10x HDF5, mm10 TSS, frozen cohort/split, 104 candidate genes and verified first-party source snapshot. | A rebuilt H5AD, gene axes and scalers require numeric and visual review; they are not automatically substituted for the registered input. |
| `workflows/train.py` | Apply nonnegative targets while retaining standardized encoder inputs and the exact selected training source. | New training output; no old-checkpoint resume or replacement. |
| `workflows/infer.py` | Stream the selected checkpoint in 128-cell CPU batches using the original `theta_hat`. | Cell IDs, phases, concentration and numeric comparison. CPU replay is diagnostic, not an automatic new authoritative input. |
| `workflows/pool.py` | Use installed `chronoregnet.pooling` for within-cell-type/condition K=30 pooling. | Compare exact neighbours and pooled latents, or execute raw-count sum pooling explicitly. |
| `workflows/prepare_all_gene_rna.py` | Reuse accepted KNN, registered raw RNA, peaks, TSS and TF catalog; use the installed skeleton mapper. | All-gene RNA, gene axis, blockwise pooled counts and visual bundle; no HVG cap. |
| `workflows/prepare_stage2.py` | Prepare observations and metadata with the selected jitter, random seed and row order. | Log-count observations, explicit identities, phase/kappa and technical covariates; no GRN fit. |
| `workflows/run_stage2.py` | Check exact shared observations, KNN, five registered skeletons and one cell type's effective seed. | One new epoch-500 fit through installed CircaGRN, only with `--run`. |
| `analysis/export_tf_activity.py` | Export accepted epoch-500 parameter archives. | All-TF activity and retained-edge coefficients for three sparsities. |
| `analysis/enrichment.py` | Run selected target/endpoint ORA from Q2-ever coefficients, CT skeletons and frozen mouse pathways. | All tests, all 240 queries, within-query BH correction and database coverage. |
| `analysis/target_sets.py`, `analysis/pathway_databases.py` | Source-traced target/background, database-parser and ORA numerical routines. | No network downloads or implicit database updates. |
| `configs/`, `tests/` | Scientific choices, size/SHA-256 registries and small deterministic identity/phase/ORA tests. | Software checks do not establish biological validation. |

## Input acquisition and commands

Install the root package using our installation guide. Its declared dependencies include PyTorch, NumPy, pandas, SciPy, scikit-learn, AnnData, h5py and Matplotlib. The [data registry](../data/README.md) records historical identities and current availability. A source checkout does not supply raw matrices, weights, motif/reference resources or the training snapshot. Pathway resources retain their own licenses.

The following paths are placeholders for locally available, verified assets. Preparation, training, inference, pooling, Stage2 and ORA default to checking inputs. Add `--run` and a new output directory only to execute a stage; inspect each command's `--help`. The existing `export_tf_activity.py` is an explicit export command and does not have a check-only default.

```bash
python reproduce/liver/workflows/prepare_inputs.py --snapshot-root /data/runtime --raw-h5 /data/raw/filtered_feature_bc_matrix.h5 --tss-bed /data/references/mm10_tss_info.bed --cohort /data/liver/input/cell_metadata.csv --candidates /data/runtime/stage1/resources/mouse_liver_rhythmic_genes.tsv
python reproduce/liver/workflows/infer.py --snapshot-root /data/runtime --input /data/liver/input --checkpoint /data/liver/checkpoints/best_model.pt
python reproduce/liver/workflows/pool.py --input /data/liver/input --inference /data/liver/inference --reference /data/liver/knn_k30
python reproduce/liver/workflows/prepare_stage2.py --knn_dir /data/liver/all_gene_rna --skeleton /data/liver/shared_skeleton/skeleton_integrated.npz --output_dir /results/new_stage2_input
python reproduce/liver/workflows/run_stage2.py --input /data/liver/shared --knn /data/liver/knn_k30 --skeletons /data/liver/skeletons --cell-type Hep.PV
python reproduce/liver/analysis/enrichment.py --edges /data/liver/q2_ever_retained_edge_coefficients.csv --skeletons /data/liver/skeletons --databases /data/pathway_databases
```

The all-gene command requires raw RNA, metadata, peaks, TSS, TF catalog and palette explicitly; expected identities are in `configs/all_gene_raw_inputs.json`. The Stage2 wrapper retains the full seven-cell-type observation axis so filtering one primary cell type preserves accepted effective seeds 2027–2031. It requires forward support for every retained source, preserving the domain of the selected historical OT implementation.

## Validation and limits

During migration we replayed CPU inference for all 20,753 cells, reproduced all accepted neighbour/pooled-latent arrays exactly from their selected inputs, and reconstructed the historical [8, 20) membership and ORA tables. Those earlier checks do not validate the revised windows. For the current release, [verify.py](../figures/liver/verify.py) recomputes the 73,270 primary target-only tests from counts and compares the displayed statistics. It does not rebuild pathway annotations or all sensitivity analyses.

CPU inference is numerically close to the selected GPU export, but is not bitwise identical. Its maximum phase difference is about `2.86e-6` radians; 44 cells change one of their 30 neighbours. We retain the registered original phases, KNN arrays and Stage2 inputs. A numerical tolerance is not permission to replace them. The CPU bound (`1e-4` radians for angles and `1e-4` for concentration) is a software-migration diagnostic, not a prespecified biological acceptance threshold.

The complete raw-input rebuild, full pooled-expression replay, five long Stage2 fits and full database-to-ORA execution have not been rerun through these migrated entries. We checked source/input identities and compared numerical kernels on small deterministic fixtures. Formal stage transitions still require numeric and actual visual review. New fits need separate directories and author review before selected results can change.

All listed stages have execution paths when their registered assets are available. Our checks exercise preparation and Stage2 as check-only; they do not claim a new end-to-end fit. `prepare_inputs.py`, `train.py` and `infer.py` still require the reviewed external first-party Stage1 source because the selected liver loader and target contract are not interchangeable with the generic synthetic-array interface. We compared its calculations with the historical source on the same CPU, including strict loading of the selected checkpoint and a bounded inference replay. Other stages reuse the installed package or the source-traced analysis functions here. The source snapshot is required for reproduction, not a third-party algorithm copy.

The selected pooling entry checks the original phase/kappa/ID hashes even when no comparison directory is supplied. The 44 changed neighbour sets in the CPU diagnostic do not imply that the selected result failed. They explain why a close CPU prediction cannot silently replace the accepted GRN inputs. Rebuilt raw inputs also need their acceptance records and identities registered before use by the selected training wrapper; we do not manufacture acceptance records automatically.

```bash
python -m unittest discover -s reproduce/liver/tests -v
```
