# Phase evaluation with training-set ZT calibration

We evaluate registered predictions without refitting the models or replacing the source results. This report and its quantitative tables are generated in a new output directory. Their adoption remains subject to review.

## Calibration and evaluation

We fit one direction and one circular offset for each method and input-cell cohort using training-cell predictions and sample ZT only. We choose the direction with the larger residual resultant length and use the residual circular mean as the offset. Ties retain the positive direction; an unidentified offset is set to zero and flagged. We retain weak and degenerate calibrations.

We freeze all 16 parameter sets and their predictions, with hashes, before loading true cell phases for scoring. We do not use validation-cell ZT or generating phase to determine the transform, and we do not fit separate cell-type or cell-specific offsets. Tempo's official gene priors remain part of its native fit; its fixed reference-origin rotation is absorbed by the calibration offset and is checked against the native-relative route.

## Validation-cell results

| Method | Input cells | Validation cells | Circular MAE (h) | Conditional 95% interval |
| --- | ---: | ---: | ---: | --- |
{{RESULT_TABLE}}

We retain training, validation and all-cell summaries. The comparator fits used expression from all cohort cells, whereas ClockVAE retained its internal training/validation split and validation-loss checkpoint selection. This is a transductive comparison with held-out calibration labels, not an independent expression-data generalization experiment.

Intervals use 1,000 cell-resampling draws within observed cell-type × sample-ZT strata, with seed 2026 and fixed calibration parameters. They exclude calibration-parameter, training-initialization and biological-replicate uncertainty. Methods with the same cohort and split use the same resampling indices.

## Direct sample-ZT baseline

| Input cells | Validation circular MAE (h) |
| ---: | ---: |
{{BASELINE_TABLE}}

This baseline uses each scored cell's sample ZT directly. It is distinct from the ClockVAE background-feature ablation and does not fit a model.

## Recorded outputs

- `calibration.csv` records directions, offsets, resultant lengths and degeneracy flags.
- `frozen_predictions.csv` and `stage1_frozen.json` retain predictions and hashes before truth is loaded.
- `summary.csv`, `baseline_summary.csv` and `per_cell.csv` retain summary and cell-level values.
- `metrics_by_ct_zt.csv` and `bootstrap_draws.csv` retain stratum-level metrics and all resampling draws.
- `compare_native.csv` preserves descriptive comparisons with identified native absolute phases. Native absolute errors for Cyclum and CYCLOPS remain missing where their origin is unidentified.
- `protocol.json`, `identity_index.json` and `acceptance.json` record scope and numerical checks. Visual review is a separate step.

We leave source fits, predictions and resource measurements unchanged. This evaluation run does not measure training resources or establish a complete model-refitting reproduction.
