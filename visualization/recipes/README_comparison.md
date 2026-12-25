# Comparison recipes

These plotting commands read summary tables. They do not load raw observations, run inference, or score a network. Open the `visualization/` directory and substitute paths to your own CSV files. Choose unused output prefixes.

```powershell
python recipes/comparison.py phase inputs/phase_inputs.csv plots/phase_inputs
python recipes/comparison.py matrix inputs/global_performance_matrix.csv plots/global_matrix
python recipes/comparison.py resources inputs/resource_summary.csv plots/resources_1 --simulation 1 --scope zt_resolved
```

## Phase inputs

Use the [Figure S10 table](../../reproduce/experiments/phase_input_ablation/source_data.csv) or a CSV with the same header. Each combination of `scope`, `density`, `metric`, and `arm` needs exactly one row. The two scopes are `Global` and `ZT-resolved`. Supply three selection fractions such as 0.005, 0.01 and 0.02. The arm order is Direct ZT, ClockVAE, True phase. The reader checks that `display` is `macro` times `multiplier`. Recovery metrics use 100 to convert fractions to percentages. Weight errors use 1. A shared scale within each metric allows comparison across scopes. Full ranking metrics are excluded.

## Performance matrix

Use a matrix for one scope. For the [archived Global matrix](../../reproduce/figures/benchmarks/grn_inference/source_data/global_performance_matrix.csv), read the [Simulation 1 comparison limits](../../reproduce/benchmarks/grn_inference/README.md#simulation-1-inputs) before interpreting ranks. Required columns are `display_group`, `public_method`, `metric`, `display_normalized_performance` and `endpoint_rank`. Keep the three selection densities separate from the Ranking & PR group. Keep the same method rows in each group.

- Fixed-density metrics are `prediction_precision`, `gt_recall`, `f0_1`, `mean_edge_mae`, `mean_edge_medae`, `mean_edge_rmse`.
- The three full ranking metrics are `average_precision_selection_score`, `partial_aupr_recall_0_0p3_normalized`, `max_f0_1`.
- Circle area increases with the supplied direction-adjusted score from zero to one. The darkest circle marks rank 1. Use the same method set when computing ranks and scores. For an unavailable entry, leave both values blank and include a documented `missing_reason` for that row. Unavailable entries do not receive a numeric score.

## Computing resources

Use `reproduce/figures/source_data/manuscript_resources/resource_summary.csv` or the same layout. Select one `simulation` and one `scope` present in the table. The default is Simulation 1, `zt_resolved`. The resource table also includes `global` for Simulations 2 and 3. Use one row per `method` and `metric`. Supply elapsed hours, peak RAM in GiB, and peak GPU memory in MiB under `wall_time_h`, `peak_ram_gib`, and `gpu_memory_mib`. The plotted column is `plotted_value`.

For an unavailable measurement, leave the value blank and preserve its source status. Only the explicit `original_record_state` code `NA_CPU_ONLY` yields the CPU-only label. Other missing observations retain a separate label based on `missing_reason` or `source_status`. Hatched bars are categorical placeholders. Their lengths are not measurements.
