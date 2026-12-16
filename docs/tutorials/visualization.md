# Visualization

Use the [CSV recipes](../../visualization/README.md) for existing tables, the [Gallery](../gallery/README.md) for worked plots, or the [panel index](../../reproduce/figures/README.md) for paper sources. The two commands below are built into the installed package.

For a ClockVAE history produced by a local run:

```sh
chronoregnet plot history --input results/phase/training_history.csv --output-dir results/phase/visualization
```

The history plot expects `epoch`, `trn_loss` and `val_loss` columns by default. Use `--epoch-column` and `--columns` for a different recorded schema. For a table of paired phases in hours:

```sh
chronoregnet plot phase --input results/phase_pairs.csv --output-dir results/phase_comparison
```

The default phase columns are `predicted_phase_h` and `reference_phase_h`, with finite values in `[0, 24)`. The function plots the supplied coordinates directly and computes wrapped errors; it does not choose a direction, rotate the phase or fit a calibration. Identify whether the reference is sampling ZT or synthetic generating phase when interpreting the result.

Each command creates `checkpoint_figure.svg`, a 300-dpi `checkpoint_figure.png`, `source_data.csv`, `figure_manifest.json`, `visual_qa_report.json` and `decision.md`. New diagnostic bundles require visual and scientific review; successfully saving an image does not mark a model run accepted.

A plot of new model output should retain the cell or replicate values supporting it, the input identities, the plotted quantities and the parameters used to create the figure. Use a cyclic palette for continuous phase and the registered discrete colors for sampling groups.

For paper regeneration, start with the figure index, select the associated source table and renderer, and write into a new output directory. Compare the quantitative data and inspect the resulting image. File hashes can differ because of plotting-library metadata even when displayed values agree.

The [encoder-state example](../../reproduce/figures/embedding_story/README.md) includes a source table and renderer. The [Gallery](../gallery/README.md) links recorded artwork to its actual source boundary. A manuscript image extracted from Word is a display asset, not a replacement for its quantitative source tables.
