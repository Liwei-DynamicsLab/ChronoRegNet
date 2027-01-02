# Simulation 1 numerical sources

Use the [paper figures](../README.md) for layout and the [rendering guide](../../../../benchmarks/grn_inference/plotting/README.md) for replay.

| File | How to read it |
| --- | --- |
| [Per-CT results](fixed_density_per_ct.csv) | Four CTs × six methods × two scopes × three densities. Precision, recall and F0.1 are fractions. Errors apply to recovered true edges. |
| [Aggregate metrics](aggregate_metrics.csv) | Equally weighted CT means. Full ranking is separate from fixed densities. GT hits are sums across CTs. |
| [Paper matrix](plot_matrix.csv) | Figures 3C–D and S4A–B. Each scope has six fixed-density metrics at three densities and three full-ranking metrics per method. The radar uses only fixed densities. |
| [Panel coordinates](global_panel_coordinates.csv) | Figures 3E–F and S4D–E. Precision, recall and F0.1 display as percentages. MAE stays in weight units. Each PR curve starts at one selected edge. Recall coordinates are fractions. |
| [CircaGRN comparison](score_changes.csv) | Previous and current CT means and dense ranks. See [versions](../../../README.md#versions). |
| [Full rankings](../../../../benchmarks/grn_inference/plotting/input_snapshot/circagrn_full_ranking_per_ct.csv) | Four Global records and 24 CT-by-ZT records for CircaGRN. The normalized partial area uses recall 0–0.3. |
| [PR counts](../../../../benchmarks/grn_inference/plotting/input_snapshot/circagrn_pr_per_ct.csv) | CircaGRN true positives, eligible edges, precision and recall at every Global cutoff through 7,628 edges per CT. |

Within each metric we assign rank 1 to the best value and give ties the same rank. We scale values between the six-method minimum and maximum and reverse the scale for MAE, MedAE and RMSE. Larger relative scores therefore indicate better performance. Individual matrix and radar files also include an auxiliary GT-hit channel.

The [aggregate checks](unchanged_method_checks.csv) and [radar comparison](radar_previous_current_comparison.csv) use an earlier export that lacked Dictys Global. For the complete prior comparison use the [previous six-method snapshot](https://github.com/Liwei-DynamicsLab/ChronoRegNet/tree/c69aff42c61d687597ec9852c409a244435756a2/reproduce/figures/benchmarks/grn_inference/source_data). Resource tables in this folder predate some supplemental measurements. For S4C, S5C–D and S6C–D use the [manuscript resource tables](../../../source_data/manuscript_resources/README.md).
