# Modality ablation

We compare RNA only, equal RNA/ATAC concatenation and gated PoE with omission rates 0 and 0.1, using random seeds 42, 2026 and 3407. The design contains 15 independent fits and three explicitly registered reuse rows. Training-only detection retains 79 seed genes and 1,921 background features. The held-out split remains fixed at 10,000 cells.

`run_plan.json` is the complete design, `protocol.json` records immutable settings and input hashes, and `code/run_campaign.py` provides preflight, per-fit and campaign entry points. `code/zt_calibration.py` fixes direction and offset using training-cell sample ZT before held-out scoring. No generating phase is used for selection. Recorded quantitative sources are in `../../figures/source_data/modality_ablation/`.

The reviewed first-party training source is distributed as `modality-training-source.zip`, asset ID `modality-training-source`, with its exact size and SHA-256 in `runtime_asset.json`. The source is required because this experiment used an instrumented training implementation; it must not silently substitute the generic installed implementation. `runtime_derivation.json` retains every historical-to-portable source identity. Changes are limited to English diagnostics and portable documentation; scientific settings and calculations are preserved. Large training inputs are registered separately.

Create a **new** campaign using this checkout's protocol and run plan. Do not overwrite an existing campaign or edit its old protocol to make a hash check pass. The input directory must contain the original registered inputs; the source distribution does not include those arrays.

```bash
python reproduce/data/fetch.py modality-training-source --output downloads/modality-training-source.zip --extract-to sources/modality
mkdir -p results
mkdir results/modality-new
cp reproduce/experiments/modality_ablation/protocol.json reproduce/experiments/modality_ablation/run_plan.json results/modality-new/
cp -R /path/to/registered/modality/inputs results/modality-new/inputs
python reproduce/experiments/modality_ablation/code/run_campaign.py check --root results/modality-new --snapshot-root sources/modality
python reproduce/experiments/modality_ablation/code/run_campaign.py preflight --root results/modality-new --snapshot-root sources/modality
```

These are shell examples; Windows users may copy the same files and directory with their native file tools. `check` verifies the current protocol, run plan, input bytes and distributed source bytes without fitting or querying CUDA. It rejects old or modified campaign protocols. `preflight` additionally requires the declared CUDA environment, exercises the models and writes numerical and visual evidence; review that evidence before the `run` action. Availability and authentication for each archive are stated by the [data asset index](../../data/README.md). The repository migration did not repeat any fitting or replace measurements.

We checked the 15 distributed training-source members, compared all four modality-arm fixtures with the historical source, and recalculated calibration and prediction metrics for the 18 design rows. Fixture losses and predictions are identical on the same CPU; registered error summaries agree within a maximum difference of `2.88e-7` hours from float32 CSV roundtripping. This verifies source portability and the recorded scoring path, not a new set of fits or cross-hardware identity.

The bundled small gene-axis and split files keep their original identities. Input metadata whose registered original embeds archive locations is supplied with the external data asset; a rewritten copy would fail the original hash gate and is not presented as an equivalent input.
