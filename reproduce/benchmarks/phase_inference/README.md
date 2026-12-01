# Phase-inference benchmark

We compare ClockVAE, native Tempo, native Cyclum and the official legacy Julia CYCLOPS implementation. The selected cohorts contain 60, 600, 6,000 and 10,000 cells. We freeze one direction and offset from each method's designated training-cell sampling ZT before scoring generating phase on the full cohort. The 1,000 CT-by-ZT-stratified cell bootstrap draws keep fitted predictions and calibration fixed.

The method adapters in `methods/` require their upstream sources and independent environments. CYCLOPS requires Julia 0.6.4 and the registered legacy v6_2a source; the historical PyTorch reimplementation is not the selected comparison. The native Tempo evidence decision remains a separate reported outcome.

`evaluation/evaluate_zt.py` contains the frozen calibration and scoring implementation. `../../figures/source_data/phase_benchmark` contains the selected summary, calibration and bootstrap tables. See `../../data/README.md` for input availability.

The training adapters use the registered cohort layout: `data/<cohort>/method_input.npz`, `gene_names.txt`, ClockVAE inputs and fixed train/validation indices. A complete reproduction also needs the native results and identity manifests used by evaluation. They are not supplied by the small package example. The migration changes paths and package imports only; full native reruns have not been certified in the new layout.

## Recalculate the selected evaluation

We distribute the fixed predictions and their identity records separately as
`phase-evaluation-records`. This small bundle requires `phase-benchmark-inputs`,
but does not require trained weights or the four method environments. Both
bundles have passed an authenticated download and size/SHA-256 check. While
the repository is private, set `GH_TOKEN` through your environment using an
account with repository access.

From the repository root, use new extraction and output directories:

```sh
python reproduce/data/fetch.py phase-benchmark-inputs --output downloads/phase-inputs.zip --extract-to data/phase-inputs
python reproduce/data/fetch.py phase-evaluation-records --output downloads/phase-evaluation-records.zip --extract-to results/phase-frozen
python -c "import shutil; shutil.copytree('data/phase-inputs/data', 'results/phase-frozen/data'); shutil.copytree('data/phase-inputs/common', 'results/phase-frozen/common')"
python reproduce/benchmarks/phase_inference/evaluation/evaluate_zt.py --root results/phase-frozen --output results/phase-evaluation
```

The evaluation package supplies the matching `protocol.json`. Its 22 numerical
CSV files retain their original bytes; 18 metadata records use portable paths
and derived identities documented in `phase_evaluation_manifest.json`. The
actual evaluation passed 1,219 checks and reproduced all eight registered CSV
outputs byte for byte. This verifies the frozen scoring path, not a new fit or
an independent biological validation. Review newly generated numerical and
visual evidence before treating any new run as accepted.

The optional `phase-clockvae-checkpoints` bundle supports inference from the
four selected ClockVAE weights. It passed local preparation and real-input
inference checks, is retained locally, and is not scheduled for upload. Its
data-index entry is not a remote download; use the archive only if it has been
separately provided. Only training-path metadata changes in that preparation;
tensor storage is unchanged. Checkpoint loading restores the saved anchor
buffers and retains strict validation of the complete model state.
