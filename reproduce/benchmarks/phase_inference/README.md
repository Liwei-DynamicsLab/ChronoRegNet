# Phase-inference benchmark

We compare ClockVAE, native Tempo, native Cyclum and the official legacy Julia CYCLOPS implementation. The selected cohorts contain 60, 600, 6,000 and 10,000 cells. We freeze one direction and offset from each method's designated training-cell sampling ZT before scoring generating phase on the full cohort. The 1,000 CT-by-ZT-stratified cell bootstrap draws keep fitted predictions and calibration fixed.

The method adapters in `methods/` require their upstream sources and independent environments. CYCLOPS requires Julia 0.6.4 and the registered legacy v6_2a source; the historical PyTorch reimplementation is not the selected comparison. The native Tempo evidence decision remains a separate reported outcome.

`evaluation/evaluate_zt.py` contains the frozen calibration and scoring implementation. `../../figures/source_data/phase_benchmark` contains the selected summary, calibration and bootstrap tables. See `../../data/README.md` for input availability.

The training adapters use the registered cohort layout: `data/<cohort>/method_input.npz`, `gene_names.txt`, ClockVAE inputs and fixed train/validation indices. A complete reproduction also needs the native results and identity manifests used by evaluation. They are not supplied by the small package example. The migration changes paths and package imports only; full native reruns have not been certified in the new layout.
