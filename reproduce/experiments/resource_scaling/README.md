# Resource scaling

We fitted eight prespecified models using seed 2026. The cell-count sweep uses
500, 1,000, 5,000 and 10,000 total cells with 2,000 genes. The gene-count sweep
uses 500, 1,000, 5,000 and 10,000 genes with 2,000 cells. Each model combines the
four original cell types into one `ALL_CT` analysis unit.

`source_data.csv` contains the eight measured results and the hashes of their
task and resource records. It is not a hypothetical resource estimate. GPU
memory uses the explicitly recorded exclusive-device delta fallback; it must
not be described as a process-attributed allocation. Each scale has one seed,
so the table provides no between-seed uncertainty estimate.

| File | Purpose |
|---|---|
| `design.json` | Frozen sampling, training and measurement settings |
| `task_registry.csv` | Eight planned task identities; historical completion is recorded in `source_data.csv` |
| `prepare_inputs.py` | Nested sampling within cell-type/phase strata and variance-based TF/non-TF gene selection |
| `run_campaign.py` | Execute the registered training commands and record resource samples |
| `profile_resources.py` | Process-tree CPU/RAM and NVIDIA memory measurement, independently of predictive scoring |
| `summarize.py` | Aggregate a completed campaign and generate its resource figure |
| `runtime_identity.json` | Reviewed portable model-source identities required for the scientific replay |
| `runtime_derivation.json` | Historical-to-portable source identities and scope of distribution changes |
| `provenance.json` | Source-table and migration hashes |

The campaign requires the registered Simulation 1 matrices and the separately
distributed `scaling-training-source.zip` (asset ID `scaling-training-source`).
Its size, hash and member identities are registered in `runtime_identity.json`.
The source is distinct from the current packaged CLI. `runtime_derivation.json`
retains the historical source identities; portability changes affect comments,
documentation and diagnostic messages, not scientific calculations or selected
defaults. We do not substitute the current implementation or claim that new
hardware reproduces historical timings. The source archive does not contain
the Simulation 1 input matrices.

We prepared the complete nine-file base input locally as
`resource-scaling-inputs.zip` (asset ID `resource-scaling-inputs`). The local ZIP
passed identity, extraction and full base-input structural checks. No upload is
scheduled. Its [asset record](../../data/assets.json) does not supply a remote
download. The input-fetch command below requires the exact archive to have been
separately provided at `--output`; it then verifies that local file without a
network request. The code release retains the generation/preparation scripts,
parameters, seed and input identities.

```sh
python reproduce/data/fetch.py scaling-training-source --output downloads/scaling-training-source.zip --extract-to sources/scaling
python reproduce/data/fetch.py resource-scaling-inputs --output downloads/resource-scaling-inputs.zip --extract-to data/resource-scaling
```

The [data asset index](../../data/README.md) states archive availability and
authentication. Use `sources/scaling/stage2/run_stage2.py` as `--stage2-runner`
and `sources/scaling` as `--project-root`. Every registered source member is
verified before training; an old source tree is not accepted by silently
relabeling it.

The input archive places `expr_final.npy`, the aligned gene/cell/phase vectors
and `skeleton_integrated.npz` directly in `data/resource-scaling/`; it does not
add an `inputs/` subdirectory. Prepare the eight scale-specific inputs with:

```sh
python reproduce/experiments/resource_scaling/prepare_inputs.py --base-input data/resource-scaling --output results/scaling_inputs
```

Inspect the generated input figure and its source table. Record
`manual_review_status: "PASS"` in `visualization/visual_qa_report.json` only after
that review. The training command verifies this decision and every historical
runtime hash before launching. Use `run_campaign.py --help` for the required
paths, including the Python interpreter and historical Stage2 entry point.
Resource profiling additionally requires `psutil` and, for the registered GPU
measurements, `nvidia-smi`.

For a new replay, `--exclusive-gpu` explicitly declares that the visible GPU
resources are reserved and otherwise idle; only this declaration enables the
device-delta memory fallback. Without it, unavailable PID-attributed memory is
reported as unavailable. A campaign may reuse hash-verified completed tasks.
An interrupted fit requires a fresh campaign output because its final attempt
alone does not measure the complete training time. After reviewing each task
figure, set its `manual_review_status` to `PASS` before running `summarize.py`.

Changing gene count changes the number of retained TFs and candidate edges.
These quantities are recorded as complexity covariates; this experiment does
not isolate a biological effect of gene count and does not evaluate GRN accuracy.
