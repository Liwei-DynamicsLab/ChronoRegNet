# Shared waveform generator

The Simulation 2 and Simulation 3 R modules were byte-identical before path portability changes. We maintain that shared numerical source once here; each simulation retains its separate registered configuration. `test_waveform_source.R` tests the full-function generating behavior and projection definitions. `tests/test_full_generation_contract.R` checks the main generator contracts.
