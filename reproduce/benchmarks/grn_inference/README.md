# Gene regulatory network benchmark

## Simulation 1 inputs

The historical CircaGRN analysis in Figures 3 and S4 used a transposed RNA matrix. Both axes had 20,000 entries, so the shape remained unchanged when cells and genes were exchanged. The archived values and rankings describe that run only. They cannot establish performance for the corrected pipeline.

We checked the CircaGRN rows of the [fixed-density table](../../figures/benchmarks/grn_inference/source_data/fixed_density_per_ct.csv)
against the two sets of full-cohort records. All 144 values matched the
historical run and none matched the corrected run at absolute tolerance
`1e-9`. The check covers four cell types, Global and ZT-resolved selection,
three densities and six metrics (precision, recall, F0.1, MAE, MedAE, RMSE).
The count excludes GT hits and full-ranking metrics. We keep the source table
unchanged. The [Figure S10 phase-input comparison](../../experiments/phase_input_ablation/README.md)
uses a separate matched subset and corrected inputs. Its values cannot be
substituted for any of the six methods in the main benchmark.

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
Never resume a pre-correction checkpoint.

## Comparison files

We compare CircaGRN, CellOracle, Dictys, GENIE3, LINGER and SCODE on shared candidate universes. `methods/` contains method-specific adapters and environments; `evaluation/` contains the common ranking and fixed-density metrics, with supporting utilities under `evaluation/support/`. `profiling/` measures process resource use. `plotting/` renders the recorded multi-method comparison tables.

The selected plots and source tables are centralized in [the figure collection](../../figures/benchmarks/grn_inference/README.md), separated into `global/` and `zt_resolved/`. Missing values retain their documented reasons and do not enter ranks or averages. We do not generate a separate Dictys-only PR PNG.

See [REPRODUCE.md](REPRODUCE.md) for frozen-table rendering and evaluation checks. A complete refit additionally requires registered input matrices, native method environments and third-party resources. Simulations 2 and 3 must retain their dataset identity; the Simulation 1 comparison tables must not be relabeled as their results.
