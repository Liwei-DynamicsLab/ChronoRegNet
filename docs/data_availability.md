# Data availability

We share the ChronoRegNet source code, analysis scripts, numerical figure tables and environment specifications. The [panel index](../reproduce/figures/README.md) identifies what we provide for each analysis and which steps still need additional inputs.

| Goal | Where to start | What you need |
| --- | --- | --- |
| Try the software | [1,000-cell example](../examples/tiny_multiome/README.md) | Generate one synthetic dataset locally. The example includes a small artificial candidate network. |
| Inspect a figure or replot estimates | [Figure sources](../reproduce/figures/README.md) and [CSV plotting recipes](../visualization/README.md) | Use the listed numerical tables and compatible scripts. Some panels have summary statistics only. |
| Work with the mouse liver data | [GEO GSE288579](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE288579) and [liver analysis](../reproduce/liver/README.md) | Retrieve the original RNA and ATAC files and sample metadata from GEO. Match nuclei, cell annotations and sampling ZT before analysis. |
| Generate simulations | [Baseline preparation](../reproduce/simulation/baseline/README.md) and [simulation protocols](../reproduce/simulation/README.md) | Prepare the scMultiSim background and matching design, reference and candidate files. A new background requires new downstream identities. |
| Repeat the historical fits | [Reproduction guide](../reproduce/README.md) | Exact inputs, splits, native implementations and compatible environments. Reusing a fitted model also requires its weights. |

We do not mirror raw sequencing files, complete training matrices or the study checkpoints. The code and summary tables alone cannot reproduce every historical fit. Check the [Simulation 1 input provenance](../reproduce/benchmarks/grn_inference/README.md#simulation-1-inputs) before using archived GRN performance tables.

## Historical archives

We removed the five attachments from [submission-data-v1](https://github.com/Liwei-DynamicsLab/ChronoRegNet/releases/tag/submission-data-v1). GitHub generates ZIP and tar.gz **source snapshots** for that tag at [eac59cf](https://github.com/Liwei-DynamicsLab/ChronoRegNet/commit/eac59cf65801a273cf1ea3f23fc1701df9f40f49). They contain the older code tree. Use the default branch for current instructions.

Our [file and archive index](../reproduce/data/README.md) preserves hashes for checking existing copies. Four additional bundles were prepared locally only. None of the nine bundles has a current download URL.

Genomes, annotations, motif resources, algorithms and upstream datasets have their own terms. See [third-party notices](third_party_notices.md).
