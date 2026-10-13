# Tutorials and example figures

The tutorials have different scopes. Start with the small executable example,
then inspect or redraw recorded figures. Rendering a figure from its source
table does not repeat model fitting, inference, or benchmark evaluation.

| Route | Inputs | Output | Full method rerun? |
| --- | --- | --- | --- |
| [Eight-cell circular pooling](../../examples/README.md) | Invented counts and phases; no download | Eight pooled rows in the terminal | No |
| [ClockVAE encoder-state figure](../gallery/embedding_story/README.md) | Bundled 20,000-cell figure table | PNG, SVG, PDF and evidence bundle | No |
| [Phase input-scale figure](../../benchmarks/phase_inference/figures/selected_input_scale/README.md) | Bundled 16-row summary table | Three-panel comparison and evidence bundle | No |
| [GRN comparison figures](../../benchmarks/grn_inference/plotting/README.md) | Bundled frozen comparison tables | Global and ZT-resolved figures | No |

## 1. Run the installed ClockVAE pooling component

Follow the [installation guide](../INSTALLATION.md), then from the repository
root run `python examples/circular_pooling.py`. The first two cells lie on
opposite sides of midnight. The example verifies the neighbor choice and
count sum; it does not estimate their phases. The
[example source](../../examples/circular_pooling.py) contains the complete
eight-cell input.

## 2. Inspect ClockVAE's recorded encoder states

[![ClockVAE RNA, ATAC and joint encoder panels](../gallery/embedding_story/checkpoint_figure.png)](../gallery/embedding_story/README.md)

The linked page records the source table, plotting dependencies, output
command and limits. The UMAP coordinates are precomputed; the renderer
redraws them without retraining ClockVAE or recomputing UMAP.

## 3. Redraw the phase-inference comparison

[![Phase error, time and memory across input sizes](../../benchmarks/phase_inference/figures/selected_input_scale/visualization/checkpoint_figure.png)](../../benchmarks/phase_inference/figures/selected_input_scale/README.md)

The [figure guide](../../benchmarks/phase_inference/figures/selected_input_scale/README.md)
provides the command and identifies the 16-row source table. Its methods do
not have identical inputs or hardware conditions. The plotted ClockVAE fits
used sampled-ZT supervision and are not a test of external generalization.

## 4. Redraw the GRN comparison figures

[![Global GRN performance across sparsities](../../benchmarks/grn_inference/figures/global/performance_matrix.png)](../../benchmarks/grn_inference/plotting/README.md)

The [plotting guide](../../benchmarks/grn_inference/plotting/README.md) gives
the exact environment, test, and rendering commands. It uses bundled frozen
tables and generates Global and ZT-resolved plots. It does not rerun the six
inference methods. The [gallery](../gallery/README.md) links additional views
to their source and interpretation.

## Full pipeline boundary

No public training-ready liver input, fitted checkpoint, complete benchmark
input archive, or small end-to-end ClockVAE-to-GRN fixture is distributed here.
The [input contracts](../../packages/clockvae/input_contract.md),
[data availability](../DATA_AVAILABILITY.md), and
[reproducibility plan](../REPRODUCIBILITY_PLAN.md) describe what remains to
be closed before a complete clean-clone workflow can be claimed.
