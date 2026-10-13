# Tutorials and example figures

We offer a small executable example and separate figure-redraw guides. We
recommend starting with the example, then inspecting the recorded figures.
Rendering a figure from its source table does not repeat model fitting,
inference, or benchmark evaluation.

| Route | Inputs | Output | Full method rerun? |
| --- | --- | --- | --- |
| [Eight-cell circular pooling](../../examples/README.md) | Invented counts and phases; no download | Eight pooled rows in the terminal | No |
| [ClockVAE encoder-state figure](../gallery/embedding_story/README.md) | Bundled 20,000-cell figure table | PNG, SVG, PDF and evidence bundle | No |
| [Phase input-scale figure](../../benchmarks/phase_inference/figures/selected_input_scale/README.md) | Bundled 16-row summary table | Three-panel comparison and evidence bundle | No |
| [GRN comparison figures](../../benchmarks/grn_inference/plotting/README.md) | Bundled frozen comparison tables | Global and ZT-resolved figures | No |

## 1. Run the installed ClockVAE pooling component

Follow our [installation guide](../INSTALLATION.md), then from the repository
root run `python examples/circular_pooling.py`. The first two cells lie on
opposite sides of midnight. We use this example to check neighbor selection
and count summation; it does not estimate their phases. The
[example source](../../examples/circular_pooling.py) contains the complete
eight-cell input.

## 2. Inspect ClockVAE's recorded encoder states

[![ClockVAE RNA, ATAC and joint encoder panels](../gallery/embedding_story/checkpoint_figure.png)](../gallery/embedding_story/README.md)

We provide the source table, plotting dependencies, output command, and limits
on the [figure page](../gallery/embedding_story/README.md). The UMAP
coordinates are precomputed; our renderer redraws them without retraining
ClockVAE or recomputing UMAP.

## 3. Redraw the phase-inference comparison

We provide the command and 16-row source table in the
[phase figure guide](../../benchmarks/phase_inference/figures/selected_input_scale/README.md).
The methods do not have identical inputs or hardware conditions. We trained
the plotted ClockVAE fits with sampled-ZT supervision; this figure is not a
test of external generalization.

## 4. Redraw the GRN comparison figures

Our [GRN plotting guide](../../benchmarks/grn_inference/plotting/README.md)
provides the environment, test, and rendering commands. We use bundled frozen
tables to generate Global and ZT-resolved plots; this step does not rerun the
six inference methods. We keep those comparisons in the benchmark archive,
outside the [main gallery](../gallery/README.md).

## Full pipeline boundary

We do not yet distribute a public training-ready liver input, fitted
checkpoint, complete benchmark input archive, or small end-to-end
ClockVAE-to-GRN fixture.
The [input contracts](../../packages/clockvae/input_contract.md),
[data availability](../DATA_AVAILABILITY.md), and
[reproducibility plan](../REPRODUCIBILITY_PLAN.md) describe what remains to
be closed before a complete clean-clone workflow can be claimed.
