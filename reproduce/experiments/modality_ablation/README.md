# ClockVAE modality and fusion ablation

## Manuscript comparison

We compared three models on the same 20,000 simulated cells. We used 10,000 cells for training and the other 10,000 for validation and checkpoint selection. Each model used the [same ordered gene list](inputs/original_27_genes.txt). Positions 1–27 hold the circadian seed genes and positions 28–2,000 the 1,973 highly variable genes. We normalized RNA and ATAC separately over this axis to 10,000 units per cell and applied `log1p`.

| Model | ATAC encoder omission during training | Validation circular MAE, mean ± sample SD (h) |
|---|---:|---:|
| RNA alone | No ATAC input | 1.119 ± 0.009 |
| Late concatenation | 0.1 | 1.047 ± 0.639 |
| Gated product of experts (PoE) | 0.1 | 0.833 ± 0.017 |

We calculated each mean and sample SD across initializations 42, 2026 and 3407 on the same split. The SD measures variation between fits. For the two multimodal arms, we omitted the ATAC encoder independently per minibatch with probability 0.1. The ATAC reconstruction target stayed active and we skipped the consistency loss on these minibatches. Validation used both modalities. The RNA baseline is shared across the omission settings. The [manuscript protocol](manuscript_protocol.json) lists the loss weights, the separate hidden-layer dropout rates, the checkpoint rule and input identities.

### Verify the reported numbers

From the repository root, run

```bash
python reproduce/experiments/modality_ablation/code/score_manuscript.py
```

The command checks the [nine per-fit records](../../figures/source_data/modality_ablation/calibrated_27.csv) and computes means, sample SDs and percentage reductions without fitting. For each frozen checkpoint we determined a direction (+1 or −1) and an offset in radians with [training-cell sampling ZT](code/zt_calibration.py). We applied this transformation unchanged to validation predictions. We used the true phases only for scoring. We report `calibrated_mae_h` in the manuscript. The PoE mean was 25.6% lower than the RNA mean and 20.5% lower than the late-concatenation mean, calculated before rounding. Late concatenation had lower errors than PoE in two of three individual runs.

The [historical table](../../figures/source_data/modality_ablation/manuscript_source_data.csv) retains the uncalibrated scores under *both* comparison settings. To match the nine fits, select the 0.1 block and join on `arm` and `seed`. Its RNA rows reuse the 0.0 fit. We record the actual omission probability in the nine-row table. Re-evaluation of the same checkpoints reproduced the historical raw MAEs within 0.000001 h.

### Optional per-cell check

For users who already hold the prediction exports, append `--predictions PATH` to the command above. Within `PATH/dropout_{rate}/{arm}/seed_{seed}`, use rates `0` for RNA and `0.1` for the multimodal arms, with four-digit seeds such as `0042`. Supply `training_calibration_predictions.csv` with `cell_index,theta_pred,sample_zt_h` and `validation_predictions.csv` with `cell_index,theta_pred`. Angles are in radians. The script checks the stored zero-based split order and sampling labels, refits only the calibration, then recomputes both errors. We include split indices and labels here. Individual predictions, input matrices and weights are outside this release, so a fresh clone supports summary verification only.

## Separate 79-gene sensitivity analysis

[protocol.json](protocol.json), [run_plan.json](run_plan.json) and [run_campaign.py](code/run_campaign.py) describe the sensitivity analysis. Training-cell RNA detection of at least 1% selected 79 of 104 candidate genes, leaving 1,921 background genes. The 15 independent fits and three reuse rows span omission settings 0 and 0.1. The files `inputs/gene_names.txt`, `seed_genes.txt`, `n_marker.npy` and `n_hvg.npy` in that folder belong to this analysis. The manuscript comparison shares the split and labels but uses its own feature order.

The instrumented training-source archive was withdrawn. The input archive was prepared locally. We retain [historical checksums](runtime_asset.json), the [derivation record](runtime_derivation.json) and the [data registry](../../data/assets.json). Holders of both original archives can verify their existing local copies with `reproduce/data/fetch.py` and check an assembled campaign with `code/run_campaign.py check --root PATH --snapshot-root SOURCE`. That check requires the matching protocol, run plan, input files and instrumented source. Substituting the installed package or the 27-gene axis would change the experiment.
