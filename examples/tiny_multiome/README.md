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
