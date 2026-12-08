# 1,000-cell example

We provide one synthetic dataset and a script that runs it through ChronoRegNet.
The inputs are generated locally; no external data or pretrained model is required.

## Input data

| Property | Value |
| --- | --- |
| Cells | 1,000; 250 per cell type |
| Cell types | CT1, CT2, CT3 and CT4 |
| Collection times | ZT0, ZT4, ZT8, ZT12, ZT16 and ZT20 |
| Cells per cell-type/time combination | 41 or 42 |
| Phase-model features | 2,000 paired RNA and gene-activity features |
| Network inputs | 16 genes and 4 candidate TFs |

After [installation](../../INSTALL.md), generate the input files from the
repository root:

```sh
python examples/tiny_multiome/generate.py --output results/example_inputs --seed 42
```

The generator writes:

- `x_rna.npy` and `x_atac.npy`: transformed phase-model inputs.
- `x_rna_raw.npy` and `x_atac_raw.npy`: original simulated counts.
- Cell identifiers, cell-type and condition labels, sample IDs and sample ZT.
- `theta_true.npy`: simulated generating phase, separate from sample ZT.
- `cell_metadata.csv`: cell identifiers and collection metadata.
- `rna_counts.h5ad`: the 16-gene raw-count input for pooling.
- `toy_skeleton.npz`: the supplied artificial candidate network.

## Run the model

To generate the same dataset and run the example in one command, choose a new
output directory:

```sh
python examples/tiny_multiome/run.py --output results/example_run --seed 42
```

The script trains ClockVAE, exports phase and concentration, pools raw counts
within cell type and condition, fits a small CircaGRN for each cell type and
exports the fitted edges. Sample ZT supplies weak supervision. Generating phase
is retained for diagnostics and never replaces predicted phase in the GRN inputs.

The same generator and runner support RNA-only mode with `--rna-only`. The
candidate skeleton remains a supplied input in that mode.

## Example settings

The runner uses CPU, two training epochs, ClockVAE hidden layers `[16, 8]`,
no KL warm-up, pooling with two neighbors and four transport anchors. These
reduced settings keep the command short enough for an installation example.
Use the selected task configurations for scientific analysis. The artificial
skeleton demonstrates the input interface; it is not produced by motif scanning.

All generated files are written beneath the specified output directory. The
[quick start](../../docs/quickstart.md#inspect-the-outputs) describes the output
files and their purposes. Existing output directories are refused.
