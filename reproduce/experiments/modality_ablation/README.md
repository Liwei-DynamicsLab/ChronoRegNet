# Modality ablation

We compare RNA only, equal RNA/ATAC concatenation and gated PoE with omission rates 0 and 0.1, using random seeds 42, 2026 and 3407. The design contains 15 independent fits and three explicitly registered reuse rows. Training-only detection retains 79 seed genes and 1,921 background features. The held-out split remains fixed at 10,000 cells.

`run_plan.json` is the complete design, `protocol.json` records immutable settings and input hashes, and `code/run_campaign.py` provides preflight, per-fit and campaign entry points. `code/zt_calibration.py` fixes direction and offset using training-cell sample ZT before held-out scoring. No generating phase is used for selection. Recorded quantitative sources are in `../../figures/source_data/modality_ablation/`.

The exact first-party training snapshot is distributed separately, identified in `runtime_asset.json`. The snapshot is required because this experiment used an instrumented training implementation; it must not silently substitute the generic installed implementation. Stable asset and large-input download locations are pending.

```bash
python reproduce/experiments/modality_ablation/code/run_campaign.py preflight --root /path/to/ablation/campaign --snapshot-root /path/to/extracted/runtime
```

The campaign root needs `protocol.json`, `run_plan.json` and the registered `inputs/`. The preflight writes numerical and visual evidence; review that evidence before the `run` action. The repository migration did not repeat any fitting or replace measurements.

The bundled small gene-axis and split files keep their original identities. Input metadata whose registered original embeds archive locations is supplied with the external data asset; a rewritten copy would fail the original hash gate and is not presented as an equivalent input.
