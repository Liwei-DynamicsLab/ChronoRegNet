# Simulation3: periodic_spline

This directory contains the registered configuration and input identities. The shared numerical generator and tests live in `../waveforms/`. It extends the common periodic generator with `waveform_candidate.R`. The random-phase arm distributes regulatory peaks; the spline arm uses a periodic cubic spline with the recorded normalization and first-harmonic reference projection. We preserve the full waveform as ground truth rather than treating its first-harmonic projection as the true generating function.

The R source came from the registered `periodic_spline` generation snapshot. Changes here only make paths portable and remove machine-placement labels; no model was rerun during migration. Put the registered large prerequisites in `../inputs/`, preserving the names and hashes in `generation_config.json`.

```bash
Rscript reproduce/simulation/waveforms/run_generation.R reproduce/simulation/simulation3 --check-only
```

The production `--run` route retains the original numerical, input-identity and visual-acceptance gates. A successful source check alone is not permission to skip those gates. Download locations for the baseline and canonical matrices remain pending. These generators are distinct scientific datasets; benchmark results must retain the simulation identifier.
