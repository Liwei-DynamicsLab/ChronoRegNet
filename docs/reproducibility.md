# What can I reproduce?

| Check | Evidence | Limits |
| --- | --- | --- |
| Installation | [Install guide](../INSTALL.md), [CPU dependencies](../envs/constraints-cpu.txt), CLI help and tests | Separate tools and reference files are needed for motif analysis and comparator methods. |
| Software workflow | [One synthetic dataset](../examples/tiny_multiome/README.md), generated on demand | Short training and a toy skeleton exercise the interfaces. Use the paper protocols for scientific evaluation. |
| Figure rendering | [Panel index](../reproduce/figures/README.md) and [plotting recipes](../visualization/README.md) | A table can support a plot without providing the observations or models behind it. The reusable recipes illustrate chart types. |
| Recalculation | [Experiment protocols](../reproduce/README.md) and [input identities](../reproduce/data/README.md) | Some checks require frozen predictions, individual input objects or fitted weights outside this repository. |
| New fits | [Simulation](../reproduce/simulation/README.md) and [liver workflow](../reproduce/liver/README.md) | We have not certified a complete rerun of all scientific experiments from a clean checkout. |

## Run the software and reproduction tests

After installing the CPU version of PyTorch as described in the [environment guide](../envs/README.md), run the commands below from the repository root. The test extra includes `psutil` for the process profiler. The extended suite uses `prepend` so standalone benchmark scripts can import their neighboring modules.

```sh
python -m pip install -c envs/constraints-cpu.txt ".[test]"
python -m pytest --import-mode=prepend tests reproduce
```

## Before comparing results

- Record the Git commit, input checksums, ordered cell and feature IDs, random seeds and environment. Start with an empty output directory when changing the input orientation or model settings.
- For Figures 3 and S4, use the [current Simulation 1 scores](../reproduce/figures/benchmarks/grn_inference/source_data/README.md) and distinguish them from the original resource measurements. [Figure S7](../reproduce/experiments/phase_input_ablation/README.md) tests phase inputs on a matched subset.
- Distinguish the [calibrated modality comparison](../reproduce/experiments/modality_ablation/README.md) from the uncalibrated records. For [sampling ZT](../reproduce/experiments/sample_zt_comparison/README.md) distinguish the four manuscript points from the wider scan.
- Read the [resource notes](../reproduce/figures/source_data/manuscript_resources/README.md) before interpreting runtime or memory. CPU-only GPU entries are unavailable. We exclude missing values from numerical comparisons.
- The [manifest](../reproduce/manifest.json) preserves earlier verification results with their original scope, including checks of archives that have since been withdrawn. See [current data availability](data_availability.md).
