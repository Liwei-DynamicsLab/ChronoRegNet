# Liver biological validation

We use the selected 99-seed-gene ClockVAE input (99 seed genes plus 1,901 background genes), random seed 42, lambda_reg 0.1 and epoch 133 checkpoint. This is distinct from the historical target-aligned fit. Phase follows the selected original theta_hat path. Pooling uses 30 neighbours plus each cell itself. The five fitted cell types are Endothelial, Fibroblasts, Hep.CV, Hep.PV and Kupffer; their primary GRN checkpoints are epoch-500 latest checkpoints.

The selected input has 20,753 WT profiles, and the five fitted cell types contain 20,336 profiles. Stage2 uses a 16,437-gene axis and a 451-TF axis. `workflows/train.py` applies the accepted nonnegative reconstruction-target adapter to the hash-checked frozen training snapshot. `analysis/export_tf_activity.py` exports the selected GRN coefficients and TF activities. The frozen snapshot is distributed separately with the size and hash in `configs/selection.json`; its download location is pending. Supply `--snapshot-root` and the registered `--input` directory to the training adapter.

`configs/selection.json` records the current scientific selection. The paired raw data, trained weights and external motif/reference resources need stable access locations before this workflow can be reproduced from a clean download. The actual selected application also requires its liver-specific preprocessing and training adapter; the generic ClockVAE synthetic-array route is not a substitute.

```bash
python reproduce/liver/workflows/train.py --snapshot-root /path/to/extracted/runtime --input /path/to/selected/liver/input --output /path/to/new/run
```

The default command checks source identities, input acceptance and frozen settings. Add `--run` only after checking available compute resources. The runner rejects changed inputs and an existing output directory. We have not rerun this frozen fit as part of the repository migration.
