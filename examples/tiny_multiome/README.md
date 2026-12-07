# Small paired-input software check

We use this entirely invented dataset to exercise our installed Python package.
It contains 1,000 cells (250 per cell type, six collection times and 41 or 42 cells
per cell-type/time combination), 2,000 paired input features and a 16-gene network example. It uses
no private data and downloads no data.

After following [the installation instructions](../../INSTALL.md), run from the
repository root:

```bash
python examples/tiny_multiome/run.py --output results/tiny_multiome
```

The output directory must be new. To regenerate only the input fixture:

```bash
python examples/tiny_multiome/generate.py --output results/toy_inputs
```

To check RNA-only phase training and inference, use a new output directory:

```bash
python examples/tiny_multiome/run.py --output results/tiny_rna_only --seed 20261203 --rna-only
```

This mode does not create `x_atac.npy` or `x_atac_raw.npy`. It retains the same
collection-time supervision and report-only simulated phase truth. The network
step still requires the explicitly supplied toy candidate skeleton; RNA-only
phase inference does not create chromatin evidence or a candidate network.

Our example trains ClockVAE for two epochs on CPU, exports its actual predicted
phase and concentration, pools raw RNA counts within cell type and condition,
prepares the observations, checks exact file identities, fits four small GRNs
and exports continuous edges. Simulated phase truth is used only in the paired
diagnostic figure; it never replaces the inferred phase passed to GRN fitting.

This is a software check, not a miniature benchmark or a scientifically accepted
model. We deliberately use small hidden layers (16 and 8), no KL warm-up, K=2
pooling, two training epochs, four OT anchors, a broad phase-gap range, and an
explicit policy that records empty OT anchors. These settings accommodate
poorly learned phases in a short example and are not our manuscript settings.
The candidate skeleton is an invented weighted matrix; this example does not
validate motif scanning. It does not perform bootstrap uncertainty estimation.

`commands.json` and the per-command logs record execution. `fixture_manifest.json`
records input hashes; `handoff/manifest.json` records input integrity for GRN
fitting. `example_manifest.json` records code hashes and all resulting files.
Training and phase diagnostics include PNG, SVG, source tables and manifests.
Their visual status remains pending until someone inspects the figures; successful
execution is not a scientific acceptance decision.

`exports/CT1` through `exports/CT4` contain all candidate edges, selected edges,
96-point continuous curves and 24 hourly grid evaluations. The historical `ZT`
column in the snapshot CSV denotes a grid on inferred phase, not independently
measured collection time.

## Full ClockVAE phase example

We provide a separate phase-only example with the full ClockVAE architecture and
training schedule. It generates the same 1,000 invented raw cells for a given
seed, normalizes each modality as `log1p(10000 * counts / row_sum)`, and retains
500 training and 500 validation cells. It requires no downloads or Release
assets. From the repository root, in the installed environment:

```sh
python examples/tiny_multiome/run_phase.py prepare --root results/full_phase --seed 20261207
```

Open `results/full_phase/input_visualization/checkpoint_figure.png` and inspect
the sample-ZT/reference-phase relationship. After reviewing it, start training:

```sh
python examples/tiny_multiome/run_phase.py train --root results/full_phase --input-reviewed
```

This runs on CPU with hidden layers `[512, 256, 128]`, batch size 128, a maximum
of 150 epochs and the registered early-stopping rule. AdamW uses a target learning
rate of `1e-4`, with ten learning-rate warm-up epochs and cosine decay. The KL
warm-up lasts 30 epochs; checkpoint selection begins at epoch 31 using validation
total loss. We retain the project loss weights and modality dropout of 0.1.

Sample ZT directly supervises phase through `lambda_reg=0.3`; the group-mean
anchor is inactive because `kappa_zt=0`. The loader masks generating cellular
phase during training and checkpoint selection. The original phases remain in
the input archive and in the separate `reference_phases.csv` for evaluation.

Inspect `results/full_phase/phase/visualization/checkpoint_figure.png`, then run:

```sh
python examples/tiny_multiome/run_phase.py evaluate --root results/full_phase --training-reviewed
```

The `evaluation/` directory contains `phase_predictions.csv` with every cell's
phase, concentration, split and errors, `phase_metrics.csv` with training and
validation MAE/RMSE for ClockVAE and the sample-ZT baseline, and a validation
figure bundle. We do not rotate, reverse or recalibrate predicted phases.
`protocol.json`, `commands.json`, logs and file hashes record the inputs,
configuration, source and outputs. Existing stage outputs are refused.

This example tests the full training configuration on artificial inputs. Its
fixed 27 named synthetic features do not reproduce the manuscript's biological
feature selection. The default seed preserves the earlier software-check split;
the manuscript benchmark used seed 42. Normalization, architecture and schedule
all differ from the two-epoch check, so their individual effects cannot be
isolated by comparing the two runs. Review the actual scores and figures before
drawing conclusions; completing the example does not establish manuscript or
biological performance. It does not train CircaGRN.

In our recorded CPU run with seed `20261207`, training reached 150 epochs and
selected epoch 143. On the same 500 validation cells:

| Prediction | Circular MAE (h) |
| --- | ---: |
| Sample ZT | 0.363 |
| Earlier two-epoch check | 5.407 |
| Full training | 0.635 |

Full training substantially improved the predictions but did not outperform
sample ZT. The generating phases are only small perturbations of sample ZT,
making that baseline particularly strong. These are observed example results,
not an accuracy requirement or evidence for the paper's performance claims.
