# Gene regulatory network benchmark

We compare CircaGRN, CellOracle, Dictys, GENIE3, LINGER and SCODE on shared candidate universes. `methods/` contains method-specific adapters and environments; `evaluation/` contains the common ranking and fixed-density metrics, with supporting utilities under `evaluation/support/`. `profiling/` measures process resource use. `plotting/` renders the recorded multi-method comparison tables.

The selected plots and source tables are centralized in [the figure collection](../../figures/benchmarks/grn_inference/README.md), separated into `global/` and `zt_resolved/`. Missing values retain their documented reasons and do not enter ranks or averages. We do not generate a separate Dictys-only PR PNG.

See [REPRODUCE.md](REPRODUCE.md) for frozen-table rendering and evaluation checks. A complete refit additionally requires registered input matrices, native method environments and third-party resources. Simulations 2 and 3 must retain their dataset identity; the Simulation 1 comparison tables must not be relabeled as their results.
