# ClockVAE phase inference

ClockVAE combines paired RNA expression and chromatin-derived gene activity with cell-type metadata. In the paper, sampling ZT anchors the phase coordinate through weak supervision during training.

1. Match RNA, gene activity and metadata by unique cell IDs.
2. Select the feature panel and fit preprocessing on training cells only. Preserve that selection and its fitted transforms for validation and inference.
3. Check the [input contract](../input_formats.md). Encoder inputs and reconstruction targets can have different scales; nonnegative targets match the Softplus decoder.
4. Inspect `chronoregnet phase train --help` and select the registered array input and output directories. Use the paper task configuration for a paper rerun.
5. Apply `chronoregnet phase infer` with the selected checkpoint, aligned input and cell metadata. Read `--help` for required flags.
6. Inspect predicted phase together with cell types, sampling ZT, the training history and concentration. Preserve both individual-cell outputs and their identifiers.

## Try the interface with invented inputs

From the repository root in the installed environment:

```sh
python examples/tiny_multiome/generate.py --output results/phase_tutorial/data
chronoregnet phase train --data_dir results/phase_tutorial/data --run_dir results/phase_tutorial/fit --device cpu --epochs 2 --batch-size 8 --hidden-dims 16 8 --kl-warmup-epochs 0 --seed 42
chronoregnet phase infer --ckpt results/phase_tutorial/fit/checkpoints/best_model.pt --data_dir results/phase_tutorial/data --cell_metadata results/phase_tutorial/data/cell_metadata.csv --out results/phase_tutorial/inference --device cpu
```

Use a new `results/phase_tutorial` directory. Training writes the selected checkpoint and `training_history.csv`. Inference writes `stage1_phases.npy` in radians, `stage1_kappa.npy`, the fused circular representation, cell IDs and a tabular phase export. Keep those arrays together: moving phase values without their cell axis can silently attach a prediction to the wrong cell.

The two-epoch schedule above is an interface example. It intentionally does not estimate paper-quality phases.

## Run without ATAC

The registered array workflow can train ClockVAE on RNA alone. Use `--rna-only` explicitly when training; `x_atac.npy` and `x_atac_raw.npy` are then unnecessary. Cell identifiers, RNA features and the existing time metadata remain required by the selected input contract.

From the repository root, use a new output directory:

```sh
python examples/tiny_multiome/generate.py --output results/rna_phase_tutorial/data --rna-only
chronoregnet phase train --data_dir results/rna_phase_tutorial/data --run_dir results/rna_phase_tutorial/fit --rna-only --device cpu --epochs 2 --batch-size 8 --hidden-dims 16 8 --kl-warmup-epochs 0 --seed 42
chronoregnet phase infer --ckpt results/rna_phase_tutorial/fit/checkpoints/best_model.pt --data_dir results/rna_phase_tutorial/data --cell_metadata results/rna_phase_tutorial/data/cell_metadata.csv --out results/rna_phase_tutorial/inference --device cpu
```

Inference reads the RNA-only mode from this checkpoint. When deliberately applying a paired checkpoint to RNA alone, add `--rna-only` to the inference command; retain the checkpoint's RNA feature selection and preprocessing. The inference manifest records which modality was used. These predictions are not assumed equivalent to paired predictions.

RNA-only phase inference can feed circular pooling. Continuing to a GRN requires a separately supplied, axis-aligned candidate skeleton. The small example's invented skeleton is an engineering fixture, not a reconstruction of missing ATAC data.

## Interpret the result

![Recorded encoder-state views](../images/encoder_states.png)

We use the recorded example above to illustrate encoder representations and phase diagnostics. Its source table contains precomputed UMAP coordinates; redrawing this view does not train ClockVAE. Concentration is a circular latent parameter, not a calibrated uncertainty interval for the phase head.

For the manuscript's liver preparation and selected checkpoint, use [the liver workflow](../../reproduce/liver/README.md). The generic array runner does not automatically construct that input from raw GEO files.

The [small-data walkthrough](../quickstart.md) supplies a concrete training and inference sequence. Its short CPU run checks data flow with synthetic inputs; its reduced architecture and schedule are unsuitable for reproducing the manuscript's performance values.
