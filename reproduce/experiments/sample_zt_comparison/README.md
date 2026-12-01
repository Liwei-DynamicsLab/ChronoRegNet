# Molecular phase refinement and collection ZT

We compare direct sample ZT, background-feature ClockVAE (`zt_only`), a 27-gene seed arm and the selected 78-gene arm across ten biological concentrations, 0.2 through 2.0. Each dataset has 20,000 cells; the fixed held-out split has 10,000 cells. Generation and initialization use seed 42; biological phases use seed 43 and shared uniform quantiles across conditions. We do not use true phase to train or select checkpoints, or align predictions to truth after fitting.

`run.py` retains the recorded arm contracts, numerical validation and evaluation. It imports the installed ClockVAE implementation. `run_stage1.py` contains the common fit/evaluation adapter, and `plot.R` renders recorded measurements. `common/` contains the frozen gene axes and train/validation indices. `protocol.json` records the loss settings and generating assumptions. The input matrices and per-condition input manifests are separate data assets; their download is pending. We verified migrated model/default source equivalence, three fixed-input forward cases and a historical checkpoint on eight validation cells, and recalculated all 40 registered summaries. These checks preserve the selected computations; we have not repeated full training trajectories.

Run from the repository root after installing ChronoRegNet:

```bash
python reproduce/experiments/sample_zt_comparison/run.py smoke --root /path/to/campaign --key kappa_02 --arm selected_78
python reproduce/experiments/sample_zt_comparison/run.py train --root /path/to/campaign --key kappa_02 --arm selected_78
```

The campaign root contains `protocol.json`, `common/`, and `datasets/<condition>/<arm>/{input/,input_manifest.json,cell_metadata.csv,visualization/}`. It must preserve the recorded gene axes and input hashes. We retain all conditions. The background arm omits the forced seed block but retains six candidate genes in its historical background; it is not a complete clock-gene knockout.

Recorded tables are under `../../figures/source_data/sample_zt_comparison/`; comparison figures are under `../../figures/experiments/sample_zt_comparison/`. They describe one initialization per condition, not independent replicate uncertainty.
