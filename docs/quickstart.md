# Quick start

We provide a small paired-input example to check the installed software from phase training to continuous network export. It generates its own inputs, uses CPU only and requires no private data or downloads.

## Install the package

Follow [INSTALL.md](../INSTALL.md) from a source checkout. The [CPU environment](../envs/README.md) records the tested dependency versions. Use the same Python environment throughout this example:

```sh
python -m pip check
python -m chronoregnet --help
```

These checks confirm dependencies and command availability; they do not train a model.

## Run the paired-input example

From the repository root:

```sh
python examples/tiny_multiome/run.py --output results/tiny_multiome
```

The output directory must be new. The script creates 1,000 invented cells across four cell types and six collection times, 2,000 paired RNA/gene-activity input features, and a 16-gene network example. Each cell type has 250 cells, with 41 or 42 cells per collection time. It then:

1. Trains a small ClockVAE on CPU for two epochs.
2. Exports the fitted phase and concentration, with matching cell identifiers.
3. Pools raw RNA counts using those predicted phases within cell type and condition.
4. Prepares observations and verifies the files used for the network handoff.
5. Fits four small CircaGRN models and exports their edges and continuous curves.
6. Saves training and phase diagnostic figures with their numerical source tables.

The network receives the model's inferred phase. Generating phase is used for the diagnostic comparison only; it is not substituted for the prediction before pooling or network fitting.

To test the same small pipeline without ATAC files, use a different output directory:

```sh
python examples/tiny_multiome/run.py --output results/tiny_rna_only --rna-only
```

This variant generates RNA only and keeps the same time-metadata contract. Its GRN stage uses the separately generated toy skeleton; it does not build candidate chromatin support from RNA.

## Inspect the outputs

```text
results/tiny_multiome/
├── data/                    # Generated paired inputs and their identities
├── phase/                   # ClockVAE checkpoints, history and diagnostics
├── inference/               # Cell-aligned phases and concentration
├── pooling/                 # Raw count sums and neighborhood membership
├── observation/             # Network observation preparation
├── handoff/manifest.json    # File-integrity record for network inputs
├── grn/                     # Four cell-type fits and their diagnostics
├── exports/CT1/ ... CT4/     # Named edges, continuous curves and phase grids
├── commands.json            # Executed commands and exit codes
└── example_manifest.json    # Example scope and code/output identities
```

Check the command exit codes and output manifest, then open the PNG diagnostics. Each diagnostic includes an editable SVG, its source table and review records. An execution success or integrity `PASS` is not a scientific quality threshold. Review the images before accepting a run for a scientific analysis.

This short example deliberately changes the architecture, epoch count, pooling size and transport settings. The candidate skeleton is an invented matrix. It does not test motif scanning, bootstrap uncertainty, paper-scale speed or the manuscript's accuracy. Read [the fixture description](../examples/tiny_multiome/README.md) for the exact reduced settings.

## Explore one component

### Complete ClockVAE training

The [full phase example](../examples/tiny_multiome/README.md#full-clockvae-phase-example)
uses 1,000 generated cells with the full `[512, 256, 128]` architecture, up to
150 epochs and a 30-epoch KL warm-up. It preserves generating phase for external
evaluation and masks it during training. Sample ZT remains the weak supervision.
Follow its preparation, visual inspection, training and evaluation commands to
compare validation predictions with the sample-ZT baseline. This route does not
fit a GRN.

For biological inputs, see the [real-liver example scope and prerequisites](../examples/README.md#real-liver-data).

### Circular pooling

To inspect the circular-pooling operation without model fitting:

```sh
python examples/circular_pooling.py
```

The eight supplied phases illustrate why 23.5 h and 0.5 h are neighbors. This separate example explains pooling; it does not estimate phase.

Continue with [input preparation](input_formats.md), the [tutorials](tutorials/README.md), or the [paper reproduction workflows](../reproduce/README.md). Use the selected paper configurations and registered datasets for a scientific rerun.
