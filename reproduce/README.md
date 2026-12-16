# Reproduce the study

Start with the [panel index for Figures 1–4 and S1–S10](figures/README.md). It separates source tables, available rendering commands and material needed to repeat the original analyses. For an installation check, use the [single 1,000-cell example](../examples/tiny_multiome/README.md).

> [!WARNING]
> A shape-based transpose exchanged cells and genes in the original square Simulation 1 RNA matrix. We retain the [historical CircaGRN benchmark](benchmarks/grn_inference/README.md) for traceability only. The corrected [phase-input experiment](experiments/phase_input_ablation/README.md) has its own design. It cannot replace the main comparison.

## Find an analysis

| Question | Protocol and inputs |
| --- | --- |
| How did we generate the simulations? | [scMultiSim baseline](simulation/baseline/README.md), [harmonic and spline generators](simulation/README.md), [individual input identities](data/manifest.tsv) |
| How did we estimate and evaluate cellular phase? | [ClockVAE, Tempo, Cyclum and CYCLOPS](benchmarks/phase_inference/README.md), [phase summaries](figures/source_data/phase_panels/README.md) |
| What does sampling time contribute? | [Direct ZT, background features and seed features](experiments/sample_zt_comparison/README.md). Four concentrations in Figure 2g–h, ten in the wider scan. |
| What does the second modality contribute? | [Modality ablation](experiments/modality_ablation/README.md). The calibrated comparison uses 27 seed genes, 1,973 background genes and three initializations. |
| How were GRNs compared? | [Six methods](benchmarks/grn_inference/README.md), [archived figures](figures/benchmarks/grn_inference/README.md) and the separate [S10 experiment](experiments/phase_input_ablation/README.md) |
| What did the computations cost? | [Scaling by cells and genes](experiments/resource_scaling/README.md) and [measured resource tables](figures/source_data/manuscript_resources/README.md) |
| How did we study mouse liver? | [Liver analysis](liver/README.md) and [panel replay](figures/liver/README.md) for regulatory programs, clock factors, KLF10 and enrichment |

## What we distribute

Install the core package using [INSTALL.md](../INSTALL.md). R simulations, motif tools and native comparator workflows require their own environments. Table-based plots can be run independently of training where the panel index lists a renderer.

We provide code, numerical sources and environment definitions. For original liver data see [GEO GSE288579](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE288579). [Archive hashes](data/README.md) support checking existing copies. We do not provide downloads for the historical archives. Some fits require unavailable predictions, prepared matrices or fitted weights.

[File identities](source_registry.json) cover the reproduction tree. The [manifest](manifest.json) distinguishes historical checks from current limitations. We have not rerun all research experiments from these files.
