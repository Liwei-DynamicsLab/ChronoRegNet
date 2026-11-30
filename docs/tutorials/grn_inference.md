# Continuous network inference

CircaGRN estimates continuous periodic TF–target weight functions on a candidate network. The current model uses a baseline and a first-harmonic cosine/sine representation.

1. Prepare pooled RNA and the registered phase, concentration, cell-type and library-size arrays.
2. Match the expression, candidate TF and target-gene axes. Supply cell IDs and the transfer manifest.
3. Run the `chronoregnet grn check` interface with the selected inputs before fitting. Consult `--help` for the required flags.
4. Fit with `chronoregnet grn fit` using the task's selected parameters and output directory.
5. Inspect the training record and checkpoint diagnostics. For the paper liver run, epoch 500 is the primary checkpoint; a training-loss-selected checkpoint is diagnostic.
6. Use `chronoregnet grn export` to obtain named edge outputs. Interpret them on the same phase coordinate used for fitting.

![Selected liver regulatory dynamics](../images/liver_dynamics.png)

The manuscript example links phase-resolved TF programs, expression/activity profiles and network snapshots. Reproducing these panels additionally requires the selected downstream analysis and numerical tables in [the liver task](../../reproduce/liver/README.md).

Bootstrap fitting is a separate workflow with a source-pool membership contract. Overlapping neighborhoods cannot be treated as independent biological replicates. Use the registered protocol for a bootstrap analysis.
