# Gene-acrophase prior provenance

This table preserves 17 project acrophases and orientation weights used by the archived Stage1 benchmark. The earliest recovered definition is the project script `Benchmark/stage1/methods/tempo/make_prior_files.py`, last modified on 2026-04-20. That script hard-codes the values but does not cite a paper, identify a source dataset, retain a fitting procedure, or explain the 1/1.5/2 weights.

The exact external origin is therefore unrecoverable from the available project records. These numbers must not be described as the official Tempo liver prior or as a direct copy of the Zhang/BHTC liver table. Comparisons against the pinned Tempo `clock_liver`, `core_clock_and_ubiq`, and BHTC liver tables found no exact match. The closest table, `core_clock_and_ubiq`, differs for 15 of 16 shared genes and does not contain Ciart. None of the compared source tables contains the project weights.

| Consumer | Recorded role |
|---|---|
| Tempo | Gene-acrophase locations during fitting; weighted phase orientation after prediction |
| Cyclum and project CYCLOPS reimplementation | Weighted orientation after prediction, not a training prior |
| ClockVAE | The reviewed adapter does not load this table |

The pinned Tempo implementation reads acrophase locations and an optional interval. It does not read the exported concentration column. The project weights affect only post-prediction orientation in the reviewed adapters.

The table remains available for internal reproduction of the archived experiment. Public scientific use requires either a traceable replacement prior followed by rerunning the affected methods, or an explicit declaration and independent justification of these values as project-defined parameters. This decision remains open.
