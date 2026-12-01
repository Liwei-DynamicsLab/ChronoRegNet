# Shared waveform generator

The Simulation 2 and Simulation 3 R modules were byte-identical before path portability changes. We maintain that shared numerical source once here; each simulation retains its separate registered configuration. `test_waveform_source.R` tests the full-function generating behavior and projection definitions. `tests/test_full_generation_contract.R` checks the main generator contracts.

`check_source.R OUTPUT_ROOT` parses this actual source directory and checks the three required R dependencies. It rejects an empty source directory or a missing required module. Create `OUTPUT_ROOT` first; the parse record is saved below its `preflight/` directory. Parsing alone does not inspect the large inputs.

Run these bounded tests from the repository root:

```bash
Rscript reproduce/simulation/tests/test_entrypoints.R
Rscript reproduce/simulation/waveforms/test_waveform_source.R reproduce/simulation/waveforms
Rscript reproduce/simulation/waveforms/tests/test_full_generation_contract.R results/source-checks
Rscript reproduce/simulation/waveforms/check_source.R results/source-checks
```

Create `results/source-checks` before the last two commands. The harmonic-generator contract fixture deliberately loads the Simulation1 dynamics; the waveform-specific test checks the random-phase and spline dynamics. Neither test fits a model or generates a full dataset. For the ten real prerequisite files, use the separate [source-identity checks](../README.md).
