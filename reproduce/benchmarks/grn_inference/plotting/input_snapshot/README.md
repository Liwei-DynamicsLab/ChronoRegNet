# Simulation 1 plotting inputs

We use the following tables to redraw the [network comparisons](../../../../figures/benchmarks/grn_inference/README.md).

- `global_per_ct.csv` and `zt_per_ct.csv` contain the six methods at three fixed densities. The latter also gives ZT-averaged ranking metrics for each cell type.
- `global_ranking_per_ct.csv` gives full-ranking metrics. `global_high_confidence_macro.csv` contains six PR curves, each with 7,628 cutoffs.
- `circagrn_full_ranking_per_ct.csv` and `circagrn_pr_per_ct.csv` let us check the individual ZT and CT contributions before plotting.
- `method_colors.json` sets the method colors.

The `previous_*` files are historical references. The renderer uses the old aggregate and radar tables only to check and preserve unchanged comparator values. It never takes current CircaGRN performance from them. `previous_per_ct.csv` is retained for provenance and is not an input.
