# Gene regulatory network benchmark

## Simulation 1 inputs

**Figures 3 and S4.** In the original CircaGRN run for Simulation 1, we
swapped the cell and gene axes of the RNA count matrix. With 20,000 cells
and 20,000 genes, the matrix shape stayed the same. The archived CircaGRN
scores and any rankings that depend on them describe that run only.
They cannot establish performance for the corrected pipeline.

We compared the CircaGRN entries in the [fixed-density table](../../figures/benchmarks/grn_inference/source_data/fixed_density_per_ct.csv)
with both full-cohort runs. At an absolute tolerance of `1e-9`, **144 of 144**
values matched the original run and **0 of 144** matched the corrected run.
That check covers four cell types, two selection scopes (Global and
ZT-resolved), three densities and six metrics (precision, recall, F0.1,
MAE, MedAE and RMSE). It excludes GT hits and full-ranking metrics.

We retain the original tables. [Figure S10](../../experiments/phase_input_ablation/README.md)
compares three phase inputs using corrected counts on a separate matched
subset of 1,000 centers per cell type. Its values cannot replace any method's
results in the six-method benchmark.

## RNA axes and cached observations

For a square Matrix Market file, `chronoregnet pool` requires a declared
`--rna_orientation` (`cells_by_genes` or `genes_by_cells`) and an independent
per-cell total in `--cell_meta`. Simulation 1 uses
`--rna_orientation cells_by_genes --rna_umi_key rna_target_umi`. Derive these
totals at the source, over the same gene set. Recomputing totals from the
matrix being checked cannot validate its orientation. We check cell IDs
in order and verify both raw totals and the sums across each neighbor pool.
Labeled H5AD inputs already identify their observation and feature axes.

Keep `pooling_manifest.json` beside `rna_counts_pooled.npy`. Both observation
preparation routes reject square counts without a matching, axis-verified
manifest. If the axes change, start with fresh counts and rebuild depth,
observations, technical correction, PCA and transport in new output folders.
Start a new fit without reusing checkpoints from the previous axes.

## Comparison files

We compare CircaGRN, CellOracle, Dictys, GENIE3, LINGER and SCODE on shared candidate universes. `methods/` contains method-specific adapters and environments; `evaluation/` contains the common ranking and fixed-density metrics, with supporting utilities under `evaluation/support/`. `profiling/` measures process resource use. `plotting/` renders the recorded multi-method comparison tables.

Browse the [Global and ZT-resolved figures](../../figures/benchmarks/grn_inference/README.md) and their [source tables](../../figures/benchmarks/grn_inference/source_data/README.md). Missing values retain their documented reasons and do not enter ranks or averages.

See [REPRODUCE.md](REPRODUCE.md) for frozen-table rendering and evaluation checks. A complete refit additionally requires registered input matrices, native method environments and third-party resources. Simulations 2 and 3 must retain their dataset identity; the Simulation 1 comparison tables must not be relabeled as their results.
