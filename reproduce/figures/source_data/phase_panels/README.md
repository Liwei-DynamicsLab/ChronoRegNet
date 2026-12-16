# Phase recovery in Figures 2, S2 and S3

We evaluated ClockVAE, CYCLOPS, Cyclum and Tempo on the same 10,000 simulated cells after calibration with training-cell sampling ZT. For each method, `ALL` includes 5,000 training and 5,000 validation cells. Each of CT1–CT4 contains 2,500 cells. The sample-size analysis in S3f also includes three smaller cohorts. The [four-concentration study](../../../experiments/sample_zt_comparison/README.md) and [modality comparison](../../../experiments/modality_ablation/README.md) have separate cohorts and protocols.

## Panel guide

| Panel | Source | How to read the table |
|---|---|---|
| 2b, S2b | [Phase quartiles](phase_quartiles.csv) and [phase counts](phase_bins.csv) | Group by CT, sampling ZT and method. Use only `true` for S2b. Quartiles are in hours on the original 0–24 h axis. Each whisker ends at 1.5 IQRs beyond its quartile or the observed limit, whichever is closer. |
| 2c, S3b | [Joint phase counts](joint_phase_bins.csv) | Each row counts cells in a 4 h × 4 h true-versus-predicted phase bin. For 2c, sum counts across CTs. Retain CTs for S3b. Sampling ZT is available for both views. |
| 2d, S2c–d | [Summary metrics](summary_metrics.csv) | Select `ALL` for 2d. For S2c and S2d, select CT1–CT4 and use `accuracy_within_2h_percent` and `trigonometric_circular_association`, respectively. |
| 2e, S3e | [Error densities](error_density.csv) | Use `ALL` for 2e and individual CTs for S3e. Gaussian kernel density uses bandwidth factor 0.15 at 400 equally spaced points from 0 to 12 h. The density unit is inverse hours. |
| 2f, S3c | [Cumulative errors](error_cdf.csv) and [curve labels](cdf_labels.csv) | Use `ALL` for 2f and individual CTs for S3c. Each threshold gives the number and percentage of cells at or below that error. Use the full-resolution AUC and median from the labels table. |
| S3a, S3d | [Phase counts](phase_bins.csv) | Group by method and sampling ZT. Sum across CTs for S3a, retain each CT for S3d. Each bin spans one hour. |
| S3f | [Measurements by cohort size](sample_size.csv) | Plot circular MAE in hours with 95% confidence intervals, wall time in seconds on a log axis and peak process-tree RSS in GiB. Each time and memory value comes from one workflow run. |

## Interpretation and checks

All bins include the lower bound and exclude the upper bound. In the binned tables, `n_cells` repeats the size of the CT × sampling ZT group for that method. Sum `count` across the bins of that group to recover its size. The reference phases (`true`) enter the table once per group, independent of the number of methods.

We compute absolute circular error as `abs((predicted_h - true_h + 12) % 24 - 12)`. The 2 h accuracy includes equality. For the CDF we report counts every 0.05 h. We computed the normalized AUC using the full empirical distribution over 0–12 h, which equals one minus circular MAE divided by 12. The binned and sampled views preserve group counts but cannot recover individual scatter coordinates, jitter, exact violin widths or every CDF step.

We verified the following against the recorded figure inputs.

- The 120 summaries in `summary_metrics.csv` agree with a recalculation for four methods across the full cohort and the four CTs. The file matches the original Figure 2 and S2 summary table byte for byte.
- Figure 2 and S2 convert the recorded phase angles from radians to hours. S3 uses the exported hour columns. The largest difference in true phase is below 0.000003 h. We checked the bins under both representations and retained the original panel-specific values for densities and CDF labels.
- For S3f, all 16 MAEs and 32 confidence limits agree with the [phase benchmark summary](../phase_benchmark/summary.csv). The 95% intervals use 1,000 bootstrap draws stratified by CT and sampling ZT with seed 2026. Predictions and calibration remained fixed.

These tables support independent plotting of the summary quantities. We omit individual predictions, raw feature matrices, machine paths and checkpoints.
