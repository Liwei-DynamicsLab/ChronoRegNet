# Stage1 v31 phase-recovery benchmark specification

## Author-selected Figure S2g input-scale analysis

The selected three-panel Figure S2g supersedes the former four-panel
input-scale figure. It uses the same nested 60, 600, 6,000 and 10,000-cell
development cohorts. The Tempo, Cyclum and CYCLOPS results remain the
registered historical results; only the four ClockVAE rows were replaced.
The source table, selected graphics and plotting-only reproduction route are
registered in [`figures/selected_input_scale/`](figures/selected_input_scale/README.md).

ClockVAE was initialized and fitted independently at each size with training
seed 42. Its adapter read the row-aligned sampled-ZT labels from the truth
archive for per-cell phase supervision (`phase_supervision_mode=per_cell_direct`,
`lambda_reg=0.3`). It did not use continuous true phase for training or
checkpoint selection; the separate evaluator used that truth after inference.
Reading sampled ZT is an explicit ClockVAE exception to the historical method
input boundary below. The other three methods did not receive sampled ZT.
The selected figure is therefore not an equal-supervision or unsupervised
comparison.

The ClockVAE time measurements include fitting and inference, unlike the
historical frozen-checkpoint inference times. The selected panels show circular
MAE with a 95% cell-type-by-ZT-stratified cell-bootstrap interval, wall time
on a logarithmic axis and peak process-tree host RSS. Phase concordance stays
in the source table but was omitted from the figure by author choice. The
cell-bootstrap interval does not measure variability across model refits.
All sizes come from one nested development-cohort family and one ClockVAE
training seed; the ClockVAE evaluation is transductive, not an independent
external-generalization test. Method inputs and CPU/GPU execution differ, so
the time panel is descriptive rather than a matched speed ranking. The
historical specification below remains provenance for the earlier experiment
and must not be applied to the selected Figure S2g ClockVAE rows.

## Scope and status

This is a single-split **development** benchmark on the 10,000-cell validation
cohort from `synthetic_stage1_v31_edge010_rna080_atac060_seed42`.  It is not
an independent external generalization experiment.  The existing ClockVAE
checkpoint was selected by validation reconstruction loss, without use of
`theta_true`; that does not make this cohort a new held-out test set.

The only permitted final display names are ClockVAE, Tempo, Cyclum, and
CYCLOPS. Cyclum is a *generic cyclic baseline*, not a circadian-prior method.
The current CYCLOPS adapter is the user-authored PyTorch conditional fallback;
its non-official provenance remains in its method manifest and the project
handoff, not in final tables or figures. The official Julia 0.6 runner remains
the preferred provenance-preserving implementation but is unavailable.

## Data boundary

`prepare_v31_cohort.py` creates two row-aligned archives:

| Archive | Permitted readers | Fields |
|---|---|---|
| `method_input.npz` | ClockVAE/Tempo/Cyclum/CYCLOPS adapter runners | row ID, log RNA, raw RNA counts, log ATAC, cell-type ID, condition ID |
| `evaluation_truth.npz` | `evaluate_predictions.py` only | row ID, continuous true phase, true hour, cell-type ID, sampled ZT |

Method input must never include true phase, true hour, sampled ZT, or sample
ID.  The evaluator requires an exact one-to-one `row_id` match before it
computes any metric.

## Frozen method recipes

| Method | Input | Frozen recipe | Orientation |
|---|---|---|---|
| ClockVAE | log RNA + log ATAC + CT/condition IDs | existing frozen v31 checkpoint; batch 512 | native model coordinate; no post-hoc fitting |
| Tempo | raw integer RNA counts and actual gene names | official `unsupervised_alg`; 300 epochs; 24 phase-grid points; clock-output-only; seed 2026 | after its native posterior, fixed external acrophase-prior cosinor rotation/reflection |
| CYCLOPS† | log RNA and actual gene names | user-authored PyTorch conditional fallback: robust gene-wise clipping/normalization; SVD ≤5 dimensions; 20 two-dimensional circular-bottleneck AEs; 2,000 steps each; learning rate `1e-3`; CPU; deterministic key 2026 | frozen-prior cosinor rotation/reflection by actual gene names |
| Cyclum | log RNA | original `CyclumAutoTune`; PCA 50; 500 epochs; seed 2026 | frozen-prior cosinor rotation/reflection |

The frozen prior is `priors/mouse_core_clock_acrophase.tsv`.  Tempo's native
gene-acrophase prior is passed to `unsupervised_alg`; its final circular
coordinate is then rotation/reflection-aligned with this same frozen table by
cosinor.  The alignment reads only method input RNA and actual gene names, and
records its selected direction/shift in `orientation.json`; it never reads
evaluation truth, true hour, sampled ZT, or sample ID.  It is carried
forward from the prior table already present in the legacy benchmark.  It is
used only to resolve an otherwise arbitrary circular origin/direction for
CYCLOPS and Cyclum. No synthetic true phase, true hour, sample ZT, or metric
is inspected during orientation.

† The fallback retains the original rewrite's mechanism but replaces its old
"first 27 columns are clock genes" assumption with a required match between
`gene_names.txt` and the frozen prior.  It reads only `method_input.npz` and
the external prior, records `official_cyclops=false`, and must not be confused
with official Julia CYCLOPS in provenance reporting.

## Outcomes

Primary outcome: circular MAE in hours, with a 95% percentile bootstrap CI
stratified by cell type × sampled ZT (1,000 draws, seed 2026).

Secondary outcomes: circular RMSE, circular median absolute error,
Jammalamadaka-Sarma circular correlation, 24-bin phase coverage entropy, and
the same errors by cell type, sampled ZT, and cell type × sampled ZT.  ClockVAE
concentration `kappa` is preserved as a method-specific supplemental output,
not compared to methods that do not estimate it.

## Resource measurement and result layout

Run each method through `profile_command.py`. It records wall time, process
tree peak RSS, process tree CPU percent, and process-tree-attributable peak
GPU memory. Device-wide GPU utilization is retained only as an explicitly
labelled auxiliary value because it can include unrelated GPU activity.
ClockVAE is reported as **frozen-checkpoint inference**; other methods are
reported as **fit plus inference**. These labels must stay visible in every
resource comparison.

## Prespecified input-scale benchmark

The current resource-and-accuracy benchmark is one four-method, one-run-per-
cell-count protocol, not a ClockVAE learning curve. It uses exactly
`N = 60, 600, 6,000, 10,000` cells. `efficiency/run_scalability.py prepare`
materializes one deterministic nested CT-by-ZT-stratified cohort family from
the 10,000-cell v31 development cohort. The N=60 cohort retains at least two
cells in every CT-by-ZT stratum; each larger cohort contains every cell of the
preceding cohort. The fixed selection key `2026` specifies this single cohort
family and is not a repeated experiment seed.

At each N, all four methods receive the identical method-input cell axis; only
the evaluator reads the matching truth archive. Accuracy is circular MAE with
its existing 95% CT-by-ZT stratified bootstrap CI, plus circular RMSE, circular
MedAE, circular correlation, coverage entropy, and CT/ZT/CT-by-ZT strata. The
resource table contains end-to-end wall time, process-tree GPU memory, CPU,
and host RSS. This comparison does not retrain ClockVAE and therefore does not
estimate its labelled-data learning curve.

Every `--output` is a new directory; scripts refuse overwrite.  A formal
completed comparison must additionally create the project visualization bundle
under its run directory before a scientific decision is made.

The completed input-scale bundle contains one double-column six-panel composite
and one standalone export for each panel: circular MAE with 95% CT-by-ZT
stratified bootstrap intervals, circular correlation, wall time, peak
process-tree CPU, peak process RSS, and peak process-tree GPU memory. Every
panel uses the registered palette plus a distinct marker; no plot contains an
in-panel legend or a footer annotation.
