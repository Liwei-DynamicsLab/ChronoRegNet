# Gallery

These are previews of recorded figures, linked to the source tables and
renderers bundled with this repository. Figure rendering is distinct from
repeating model fits or reproducing the complete manuscript analysis. The
[tutorial index](../tutorials/README.md) distinguishes those routes.

## ClockVAE encoder states

[<img src="embedding_story/checkpoint_figure.png" alt="RNA, ATAC and joint encoder embeddings and diagnostics" width="900">](embedding_story/README.md)

Paired synthetic RNA and ATAC encoder views show how the recorded cell
representation relates to phase. The eight panels use precomputed UMAP
coordinates; the figure is descriptive, not a newly inferred phase from the
gallery table. See the [source table, renderer, and provenance](embedding_story/README.md).

## Phase inference across input sizes

[<img src="../../benchmarks/phase_inference/figures/selected_input_scale/visualization/checkpoint_figure.png" alt="Circular phase error, elapsed time and host memory" width="850">](../../benchmarks/phase_inference/figures/selected_input_scale/README.md)

The author-selected three-panel figure uses a
[16-row plotted table](../../benchmarks/phase_inference/figures/selected_input_scale/visualization/source_data.csv)
and a [standalone renderer](../../benchmarks/phase_inference/figures/selected_input_scale/render_figure.py).
The ClockVAE entries were fitted with sampled-ZT supervision on the same
development cohort used for evaluation. Hardware and inputs differ between
methods; the linked guide explains the comparison boundary.

## Global GRN performance

[<img src="../../benchmarks/grn_inference/figures/global/performance_matrix.png" alt="Global GRN performance matrix at three sparsities" width="500">](../../benchmarks/grn_inference/figures/README.md)

The matrix compares edge recovery, weight fidelity and ranking at three
sparsities without ZT stratification. Its
[plotted table](../../benchmarks/grn_inference/figures/source_data/global_performance_matrix.csv)
and [rendering guide](../../benchmarks/grn_inference/plotting/README.md) are
included. Circle size and color encode relative scores and ranks as indicated
in the figure; they are not absolute effect sizes.

## ZT-resolved GRN profiles

[<img src="../../benchmarks/grn_inference/figures/zt_resolved/performance_radar.png" alt="ZT-resolved performance profiles at three sparsities" width="850">](../../benchmarks/grn_inference/figures/README.md)

The radar panels display per-metric normalized benefit. Lower raw MAE,
MedAE and RMSE correspond to larger benefit radii. The
[plotted table](../../benchmarks/grn_inference/figures/source_data/zt_resolved_performance_radar.csv)
and [rendering guide](../../benchmarks/grn_inference/plotting/README.md) are
available; radar area is not used as a composite score.

The complete benchmark image sets are under
[phase-inference figures](../../benchmarks/phase_inference/figures/README.md)
and [GRN-inference figures](../../benchmarks/grn_inference/figures/README.md).
Real-liver figures are not in this gallery while a portable route to their
underlying input and selected analysis remains incomplete.
