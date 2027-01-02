# Network inference in Simulation 1

[Figure 3](figure_3.png) · [Figure S4](figure_s4.png) · [Source tables](source_data/README.md) · [Replot](../../../benchmarks/grn_inference/plotting/README.md)

## Which values changed?

For Figures 3C–F and S4A, B, D and E we updated CircaGRN performance from four fits with verified cells-by-genes RNA counts. We kept CellOracle, Dictys, GENIE3, LINGER and SCODE estimates fixed. We recomputed ranks and relative scores within each comparison. The [paired table](source_data/score_changes.csv) compares 42 CircaGRN estimates with the [earlier repository version](https://github.com/Liwei-DynamicsLab/ChronoRegNet/tree/c69aff42c61d687597ec9852c409a244435756a2/reproduce/figures/benchmarks/grn_inference).

We rank six methods independently for each metric, density and scope. All four cell types (CTs) come from one simulation. We average CTs equally. ZT-resolved ranking metrics first average six ZTs within each CT. Errors refer only to true edges a method recovered.

| Global selection | Mean precision | Mean recall | CircaGRN rank for both |
| --- | --- | --- | --- |
| 0.5% | 0.551% | 0.566% | 1 |
| 1% | 0.524% | 1.076% | 1 |
| 2% | 0.456% | 1.870% | 3 |

At 0.5%, conditional MAE is 0.134 for Global and 0.137 for ZT-resolved selection. The Global recovery ranks above do not generalize to all ZT-resolved or full-ranking metrics.

## What stayed fixed?

- Figures 3A–B describe the design. Figure 3G and [Figure S4C](../../source_data/manuscript_resources/README.md) retain the original resource measurements. They do not measure the revised fits. [Figure S4F](../../../experiments/resource_scaling/README.md) uses the separate scaling experiment.
- [Figure S7](../../../experiments/phase_input_ablation/README.md) compares three phase inputs on 1,000 matched centers per CT. It does not enter the six-method rankings.
- [Simulation 2](simulation2/README.md) and [Simulation 3](simulation3/README.md) have separate results in Figures S5 and S6.

## Additional plots

Browse [Global](global/) and [ZT-resolved](zt_resolved/) views. The renderer also shows GT hits, extra densities and weight-error panels. The [figure index](PUBLIC_FIGURE_INDEX.tsv) records file identities and the [rendering manifest](evidence/figure_manifest.public.json) identifies inputs and code. The single-method Dictys files and historical resource profiles remain separate from the 20 redraws.
