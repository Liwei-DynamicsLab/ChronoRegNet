# Simulation3: periodic_spline

This directory contains the registered configuration and input identities. The shared numerical generator and tests live in `../waveforms/`. It extends the common periodic generator with `waveform_candidate.R`. The random-phase arm distributes regulatory peaks; the spline arm uses a periodic cubic spline with the recorded normalization and first-harmonic reference projection. We preserve the full waveform as ground truth rather than treating its first-harmonic projection as the true generating function.

The R source came from the registered `periodic_spline` generation snapshot. Changes here make source and input paths portable; no model was rerun during migration. Copy this `generation_config.json` into `simulation-work/simulation3/`, with the registered prerequisites in `simulation-work/inputs/`, as described in the [shared input layout](../README.md). Preserve names, sizes and hashes.

```bash
Rscript reproduce/simulation/waveforms/run_generation.R simulation-work/simulation3 --check-identities
```

`--check-identities` validates source loading, configuration and file identities without reading R objects into memory. It does not validate their internal axes. The separate `--check-only` mode reads all full-size objects and retains the original scientific contract checks; run it with sufficient memory, then complete visual acceptance before `--run`. A source-identity check cannot satisfy that generation gate. We include the upstream [baseline generation entry](../baseline/README.md); a newly generated baseline needs matching canonical and mapping objects and a new run registration. It cannot replace this configuration's frozen input identities. Large input uploads are not scheduled; the complete matching preparation chain remains to be documented. These generators are distinct scientific datasets; benchmark results must retain the simulation identifier.
