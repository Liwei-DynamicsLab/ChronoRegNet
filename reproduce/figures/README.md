# Figure sources and replay guide

We map the main figures and supporting figures to public numerical sources below. Use the links for field definitions, selection rules and commands. Run commands from the repository root after [installation](../../INSTALL.md). The [plotting recipes](../../visualization/README.md) illustrate individual chart types. They do not assemble the submitted pages.

> [!WARNING]
> **Figures 3 and S4.** An earlier import transposed the square Simulation 1 RNA matrix used by CircaGRN. All 144 checked fixed-density entries match the historical run and none matches the corrected full-cohort evaluation at absolute tolerance `1e-9`. We retain the values, plots and input snapshots for provenance. Do not infer corrected performance or rankings from them. The check did not cover GT hit counts or full rankings. See the [audit](../benchmarks/grn_inference/README.md). Figure S10 uses different, matched inputs and a separate protocol.

## Main figures

| Panel | Available source | Scope and replay |
| --- | --- | --- |
| 1a–d | [Workflow artwork](../../docs/images/figure_1_workflow.png) | Input, phase, chromatin candidates and network schematics. Curves are illustrative. |
| 2a | [Embedding coordinates](embedding_story/source_data.csv) and [renderer](embedding_story/README.md) | 20,000 simulated cells. Redraw the eight views from precomputed UMAP coordinates. Layout differs from the manuscript. |
| 2b–c | [Phase summaries and joint bin counts](source_data/phase_panels/README.md) | Sampling ZT, true phase and predictions for the 10,000-cell comparison. Aggregates omit individual scatter coordinates. |
| 2d–f | [Metrics, error densities and cumulative curves](source_data/phase_panels/README.md) | Four methods and fixed training-ZT calibration. See the [evaluation protocol](../benchmarks/phase_inference/README.md) for scoring requirements. |
| 2g–h | [Four concentrations](source_data/sample_zt_comparison/figure2gh.csv) and [plot](../experiments/sample_zt_comparison/figure2gh.py) | All 12 MAEs in g. Eight differences from the background-only model in h. Direct sampling ZT is a separate comparator. [Full sweep](../experiments/sample_zt_comparison/README.md). |
| 3a–b | [Method capabilities](benchmarks/grn_inference/source_data/method_capabilities.public.csv) and [design](../benchmarks/grn_inference/REPRODUCE.md) | Capability table and workflow schematic. |
| 3c–e | [Global matrix](benchmarks/grn_inference/source_data/global_performance_matrix.csv), [profiles](benchmarks/grn_inference/source_data/global_performance_radar.csv), [sensitivity](benchmarks/grn_inference/source_data/global_sparsity_sensitivity.csv) | Historical inputs. [Rendering instructions](../benchmarks/grn_inference/plotting/README.md). Error scores use reversed direction for relative performance. |
| 3f | [Per-CT values](benchmarks/grn_inference/source_data/fixed_density_per_ct.csv) and [PR inputs](../benchmarks/grn_inference/plotting/input_snapshot/) | Global top 1%. Bars average four cell types with equal weights. Historical inputs. |
| 3g | [Recorded resources](benchmarks/grn_inference/source_data/recorded_resources_by_scope.csv) | Select Global. Keep CPU-only GPU measurements missing. |
| 4a–e | [Figure 4](../../docs/images/liver_dynamics.png) and [liver panel map](liver/README.md) | Workflow schematic, Hep.PV phases and TF programs, expression, retained targets, signed weights and a fixed network at 6 and 18 h. The redraw omits individual nuclear positions. |
| 4f–h | [Clock and KLF10 sources](liver/source/) and [verification](liver/verify.py) | Six core factors, nine retained relationships and 832 fitted Hep.PV atlas targets before thresholding. The [separate functional check](liver/README.md#two-klf10-questions) matches 11 of 531 targets to the functional table. Seven have both ChIP fields. This comparison cannot estimate overall precision. |

The text-only [modality comparison](../experiments/modality_ablation/README.md) uses [calibrated scores](source_data/modality_ablation/calibrated_27.csv) for 27 seed genes plus 1,973 background genes and three initialization seeds. The older 79-gene configuration and uncalibrated scores have separate roles.

## Supporting figures

| Panel | Available source | Scope and replay |
| --- | --- | --- |
| S1a–g | [Simulation quality control](source_data/simulation_qc/README.md) | Library and baseline summaries, dynamic-edge distributions, selected clock and generating curves. Individual cell scatter and violin layers are omitted. |
| S2a | [Embedding table](embedding_story/source_data.csv) | **Caption discrepancy.** The artwork uses `encoder_joint_umap1` and `encoder_joint_umap2` colored by cell type, batch and sampling ZT. The caption says RNA encoder. The RNA coordinates differ. We identify the plotted source here and have not altered the manuscript. |
| S2b–d | [Phase summaries](source_data/phase_panels/README.md) | True phase by ZT, percentage within 2 h and circular correlation by cell type. |
| S3a–e | [Stratified phase profiles](source_data/phase_panels/README.md) | Phase and error distributions for 2,500 cells per type. Binned data cannot reconstruct individual points or every empirical step. |
| S3f | [Sample-size summary](source_data/phase_panels/sample_size.csv) and [bootstrap records](source_data/phase_benchmark/) | Four cohort sizes. Fixed predictions and calibration across 1,000 stratified draws. |
| S4a–b | [ZT matrix](benchmarks/grn_inference/source_data/zt_resolved_performance_matrix.csv) and [profiles](benchmarks/grn_inference/source_data/zt_resolved_performance_radar.csv) | Historical comparison, subject to the warning above. |
| S4c | [Resource measurements](source_data/manuscript_resources/README.md) | Simulation 1, ZT-resolved. Use the manuscript summary including measured supplements. |
| S4d–e | [Fixed-density sources](benchmarks/grn_inference/source_data/fixed_density_per_ct.csv) and [PR renderer](../benchmarks/grn_inference/plotting/README.md) | Historical Global comparison at 0.5% and 2%. |
| S4f | [Scaling tasks](../experiments/resource_scaling/README.md) and [measurements](../experiments/resource_scaling/source_data.csv) | Four cell counts and four gene counts. One seed per task. |
| S5a–f, S6a–f | [Liver sources and commands](liver/README.md#panel-map) | Endothelial cells and fibroblasts in S5, Hep.CV and Kupffer cells in S6. Panels a/d show TF programs, b/e profiles and weights, c/f networks. |
| S7a–c | [Enrichment counts and terms](liver/source/) and [checks](liver/verify.py) | Recalculate 1% target-set statistics from counts. Sensitivity flags at 0.5% and 2% are archived values. |
| S7d–g | [Core factors](liver/README.md#panel-map) | Hep.CV, endothelial cells, Kupffer cells and fibroblasts in order. |
| S8a–b, S9a–b | [Simulation 2](benchmarks/grn_inference/simulation2/README.md) and [Simulation 3](benchmarks/grn_inference/simulation3/README.md) | Random-offset harmonic and periodic spline simulations. Five available Global methods and six ZT-resolved methods. Dictys Global is unavailable for both. |
| S8c–d, S9c–d | [Final resource summaries](source_data/manuscript_resources/README.md) | Global and ZT-resolved measurements. The earlier profiling artwork predates the supplements. See the measurement map for trace availability. |
| S10a–f | [108 plotted values and CT contributions](../experiments/phase_input_ablation/source_data.csv) and [protocol](../experiments/phase_input_ablation/README.md) | Corrected observations, matched centers, a common source mask and point phase. Three fixed densities in two scopes. No full-ranking analysis. |

## Replot from tables

Use fresh output directories. Each command reads tables without model training.

```sh
python reproduce/experiments/sample_zt_comparison/figure2gh.py --output results/figure2gh
python reproduce/figures/liver/verify.py
python reproduce/figures/liver/plot.py --output results/liver/pv
python reproduce/experiments/phase_input_ablation/plot.py --output results/figure_s10
```

For the archived comparisons follow the [separate plotting environment](../benchmarks/grn_inference/plotting/README.md). For input requirements and file hashes, see the [data index](../data/README.md) and [source registry](../source_registry.json).
