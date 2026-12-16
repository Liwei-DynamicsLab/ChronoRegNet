# Phase plots

Use a CSV or TSV with one row per cell. Times are in hours. The script reads precomputed predictions and coordinates. It does not fit a model or compute a new embedding.

| Mode | Required columns by default | What the panel shows |
| --- | --- | --- |
| `embedding` | `encoder_joint_umap1`, `encoder_joint_umap2`, `pred_h` | Two coordinates colored by circadian phase on a cyclic scale |
| `scatter` | `true_h`, `pred_h`, `sample_zt` | Predictions against truth, grouped by sampling ZT. The dashed diagonal marks equality. |
| `density` | `true_h`, `pred_h` | Histogram of absolute circular errors with unit area |
| `cdf` | `true_h`, `pred_h` | Percentage of cells with error at or below each tolerance |
| `ring` | `pred_h` | Percentage of cells per angular bin. Midnight is at the top and time advances clockwise. |

## Run the examples

Start in `visualization/`. Use the [public embedding table](../../reproduce/figures/embedding_story/source_data.csv) or a compatible table saved as `data/phase.csv`. Replace the output prefix on subsequent runs to preserve existing files.

```text
python recipes/phase.py embedding data/phase.csv plots/embedding --phase-label "Predicted phase (h)"
python recipes/phase.py scatter data/phase.csv plots/prediction
python recipes/phase.py density data/phase.csv plots/error_density --label ClockVAE --also "Direct ZT=sample_zt"
python recipes/phase.py cdf data/phase.csv plots/error_cdf --label ClockVAE --also "Direct ZT=sample_zt"
python recipes/phase.py ring data/phase.csv plots/phase_distribution --bins 24
```

Each command exports SVG, PDF, a white 300 dpi PNG and a JSON record. By default the dense point layers are rasterized inside vector files. Use `--vector-points` for editable markers and `--size` for marker area in square points.

## Use a different table

- Select coordinates with `--x` and `--y`. Set their axis prefix with `--axes`. For instance, `--x input_rna_umap1 --y input_rna_umap2 --phase true_h --phase-label "True phase (h)"` shows RNA coordinates colored by true phase.
- Use `--phase` for the embedding and ring, or `--truth` and `--pred` for error panels and the scatter plot. Use `--zt` for sampling time. The scatter palette covers ZT0, 4, 8, 12, 16 and 20.
- For density and CDF panels, `--label` names the first prediction. Add one `--also "Label=column"` per additional series, up to six series total. Predictions must refer to the same cells in the same rows. Direct ZT uses each cell's sampling time as its prediction.
- The shortest distance around a 24-hour circle is between 0 and 12 hours. For example, 23 h and 1 h differ by 2 h. The density and CDF use this distance. Points near opposite corners in the scatter plot can therefore have small errors.
- `--bins` sets the number of equal bins across 12 hours for density or 24 hours for the ring. The first angular bin is centered on midnight. All values in the requested columns must be finite.

The example uses the cells in the supplied table. A held-out analysis requires a separate table containing only the intended held-out cells.
