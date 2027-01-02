# Figure sources and replay guide

We map the main figures and supporting figures to public numerical sources below. Use the links for field definitions, selection rules and commands. Run commands from the repository root after [installation](../../INSTALL.md). The [plotting recipes](../../visualization/README.md) illustrate individual chart types. They do not assemble the submitted pages.

## Versions

This index follows the revised manuscript. The [bioRxiv preprint](https://doi.org/10.64898/2026.12.07.771900) is an earlier version. Use the [previous repository snapshot](https://github.com/Liwei-DynamicsLab/ChronoRegNet/tree/c69aff42c61d687597ec9852c409a244435756a2) to inspect the earlier tables. The snapshot records repository history and does not certify an exact preprint build.

| Earlier numbering | Current numbering | Analysis |
| --- | --- | --- |
| 1–4, S1–S4 | 1–4, S1–S4 | Same figure numbers. See the [Simulation 1 score comparison](benchmarks/grn_inference/source_data/score_changes.csv) for the revised CircaGRN results. |
| S8, S9 | S5, S6 | Simulations 2 and 3 |
| S10 | S7 | Phase inputs in a matched subset |
| S5, S6, S7 | S8, S9, S10 | Liver regulatory programs, enrichment and core clock factors |

[Figure 3](benchmarks/grn_inference/figure_3.png) and [Figure S4](benchmarks/grn_inference/figure_s4.png) use the revised four-CT CircaGRN estimates. For how the original resource records and the five comparators enter the figures, see the [benchmark guide](benchmarks/grn_inference/README.md).

## Main figures

| Panel | Available source | Scope and replay |
| --- | --- | --- |
| 1A–D | [Workflow artwork](../../docs/images/figure_1_workflow.png) | Input, phase, chromatin candidates and network schematics. Curves are illustrative. |
| 2A | [Embedding coordinates](embedding_story/source_data.csv) and [renderer](embedding_story/README.md) | 20,000 simulated cells. Redraw the eight views from precomputed UMAP coordinates. Layout differs from the manuscript. |
| 2B–C | [Phase summaries and joint bin counts](source_data/phase_panels/README.md) | Sampling ZT, true phase and predictions for the 10,000-cell comparison. Aggregates omit individual scatter coordinates. |
| 2D–F | [Metrics, error densities and cumulative curves](source_data/phase_panels/README.md) | Four methods and fixed training-ZT calibration. See the [evaluation protocol](../benchmarks/phase_inference/README.md) for scoring requirements. |
| 2G–H | [Four of ten concentrations](source_data/sample_zt_comparison/figure2gh.csv) and [plot](../experiments/sample_zt_comparison/figure2gh.py) | Panel G reports 12 MAEs and H reports eight differences from the background-only model. Direct sampling ZT is a separate comparator. [Full sweep](../experiments/sample_zt_comparison/README.md). |
| 3A–B | [Method capabilities](benchmarks/grn_inference/source_data/method_capabilities.public.csv) and [design](../benchmarks/grn_inference/REPRODUCE.md) | Capability table and workflow schematic. |
| 3C–E | [Global matrix](benchmarks/grn_inference/source_data/global_performance_matrix.csv), [profiles](benchmarks/grn_inference/source_data/global_performance_radar.csv), [sensitivity](benchmarks/grn_inference/source_data/global_sparsity_sensitivity.csv) | [Rendering instructions](../benchmarks/grn_inference/plotting/README.md). We show [252 entries across both scopes](benchmarks/grn_inference/source_data/plot_matrix.csv). Lower errors score higher. |
| 3F | [Per-CT values](benchmarks/grn_inference/source_data/fixed_density_per_ct.csv) and [PR and bar coordinates](benchmarks/grn_inference/source_data/global_panel_coordinates.csv) | Global top 1%. Bars average four cell types with equal weights. |
| 3G | [Recorded resources](benchmarks/grn_inference/source_data/recorded_resources_by_scope.csv) | Select Global. Original run times and memory are unchanged. CPU-only GPU entries remain unavailable. |
| 4A–E | [Figure 4](../../docs/images/liver_dynamics.png) and [liver panel map](liver/README.md) | Workflow schematic, Hep.PV phases and TF programs, expression, retained targets, signed weights and a fixed network at 6 and 18 h. The redraw omits individual nuclear positions. |
| 4F–H | [Clock and KLF10 sources](liver/source/) and [verification](liver/verify.py) | Six core factors, nine retained relationships and 832 fitted Hep.PV relationships before thresholding. The union across Hep.PV and Hep.CV contains 850. The [separate functional check](liver/README.md#two-klf10-questions) matches 11 of 531 targets to the functional table. Seven have both ChIP fields. This comparison cannot estimate overall precision. |

The text-only [modality comparison](../experiments/modality_ablation/README.md) uses [calibrated scores](source_data/modality_ablation/calibrated_27.csv) for 27 seed genes plus 1,973 background genes and three initialization seeds. Across these initializations, validation MAE (mean ± sample SD) is 1.119 ± 0.009 h for RNA, 1.047 ± 0.639 h for late concatenation and 0.833 ± 0.017 h for gated PoE. The older 79-gene configuration and uncalibrated scores have separate roles.

## Supporting figures

| Panel | Available source | Scope and replay |
| --- | --- | --- |
| S1A–G | [Simulation quality control](source_data/simulation_qc/README.md) | Library and baseline summaries, dynamic-edge distributions, selected clock and generating curves. Individual cell scatter and violin layers are omitted. |
| S2A | [Embedding table](embedding_story/source_data.csv) | The plotted coordinates are `encoder_joint_umap1` and `encoder_joint_umap2` colored by cell type, batch and sampling ZT. The current caption refers to the RNA encoder, whose coordinates differ from the joint embedding shown here. |
| S2B–D | [Phase summaries](source_data/phase_panels/README.md) | True phase by ZT, percentage within 2 h and circular correlation by cell type. |
| S3A–E | [Stratified phase profiles](source_data/phase_panels/README.md) | Phase and error distributions for 2,500 cells per type. Binned data cannot reconstruct individual points or every empirical step. |
| S3F | [Sample-size summary](source_data/phase_panels/sample_size.csv) and [bootstrap records](source_data/phase_benchmark/) | Four cohort sizes. Fixed predictions and calibration across 1,000 stratified draws. |
| S4A–B | [ZT matrix](benchmarks/grn_inference/source_data/zt_resolved_performance_matrix.csv) and [profiles](benchmarks/grn_inference/source_data/zt_resolved_performance_radar.csv) | Simulation 1, ZT-resolved. |
| S4C | [Resource measurements](source_data/manuscript_resources/README.md) | Simulation 1, ZT-resolved. Use the manuscript summary including measured supplements. |
| S4D–E | [Fixed-density sources](benchmarks/grn_inference/source_data/fixed_density_per_ct.csv) and [PR renderer](../benchmarks/grn_inference/plotting/README.md) | Global comparison at 0.5% and 2%. |
| S4F | [Scaling tasks](../experiments/resource_scaling/README.md) and [measurements](../experiments/resource_scaling/source_data.csv) | Four cell counts and four gene counts. One seed per task. |
| S5A–B, S6A–B | [Simulation 2](benchmarks/grn_inference/simulation2/README.md) and [Simulation 3](benchmarks/grn_inference/simulation3/README.md) | Random-offset harmonic and periodic spline simulations. Five available Global methods and six ZT-resolved methods. Dictys Global is unavailable for both. |
| S5C–D, S6C–D | [Final resource summaries](source_data/manuscript_resources/README.md) | Global and ZT-resolved measurements. The earlier profiling artwork predates the supplements. See the measurement map for trace availability. |
| S7A–F | [108 plotted values and CT contributions](../experiments/phase_input_ablation/source_data.csv) and [protocol](../experiments/phase_input_ablation/README.md) | Direct ZT, ClockVAE and true phase. Twelve fits with 1,000 matched centers per CT, a common source mask and point phase. Three fixed densities in two scopes. No full-ranking analysis. |
| S8A–F, S9A–F | [Liver sources and commands](liver/README.md#panel-map) | Endothelial cells and fibroblasts in S8, Hep.CV and Kupffer cells in S9. Panels A/D show TF programs, B/E profiles and weights, C/F networks. |
| S10A–C | [Enrichment counts and terms](liver/source/) and [checks](liver/verify.py) | Recalculate 1% target-set statistics from counts. Sensitivity flags at 0.5% and 2% are archived values. |
| S10D–G | [Core factors](liver/README.md#panel-map) | Hep.CV, endothelial cells, Kupffer cells and fibroblasts in order. |

## Replot from tables

Use fresh output directories. Each command reads tables without model training.

```sh
python reproduce/experiments/sample_zt_comparison/figure2gh.py --output results/figure2gh
python reproduce/figures/liver/verify.py
python reproduce/figures/liver/plot.py --output results/liver/pv
python reproduce/experiments/phase_input_ablation/plot.py --output results/figure_s7
```

For the GRN comparisons follow the [separate plotting environment](../benchmarks/grn_inference/plotting/README.md). For input requirements and file hashes, see the [data index](../data/README.md) and [source registry](../source_registry.json).
