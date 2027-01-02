# Manuscript resource measurements

We retain the original measurements for Figures S4C, S5C–D and S6C–D. Earlier versions labeled the last two figures S8 and S9. The [source record](provenance.json) distinguishes the earlier files from the current RGB image checksums. The updated CircaGRN performance scores do not change measured resource costs.

| File | Contents |
| --- | --- |
| `resource_summary.csv` | All 84 plotted resource entries, original recorded values, missingness and supplement status |
| `author_gpu_measurements.csv` | Six measured GPU-memory supplements for Simulations 2 and 3 |
| `author_zt_remeasurements.csv` | Twelve measured ZT-scoped timing and RAM supplements for CircaGRN and SCODE |
| `measurement_record_map.csv` | All 18 supplements mapped to their original summary rows, selected plot rows and raw-log availability |
| `provenance.json` | Source hashes, normalization, source types, artwork identities and verification limits |

`plotted_value` is the numerical value used in the figure; `displayed_value` is its formatted label. Empty numerical values with an `NA` label remain missing. The `original_*` columns describe earlier source records and must not be silently substituted for the selected plotted values.

## Supplement provenance

We measured the supplements manually on the same benchmark host using the same methods as the other recorded runs. Manual and automated launch describe how a run was started; they do not define different measurement-quality categories. The retained `AUTHOR_SUPPLIED_MEASURED` and `AUTHOR_SUPPLIED_REMEASURED` labels identify the original archive receipts.

The GPU supplements are 1,429/1,147/15,240 MiB for Simulation 2 and 1,405/1,378/21,470 MiB for Simulation 3, ordered as CircaGRN Global, CircaGRN ZT-resolved and Dictys ZT-resolved. These measurements use the increment above the prelaunch GPU-memory baseline. The twelve ZT supplements provide elapsed time and peak process-tree RAM for CircaGRN and SCODE across the three simulations.

Our retained benchmark-host records identify an NVIDIA RTX A5000, and we confirmed that the supplements used the same host. The 18 measured summary values match the selected plotting inputs exactly. Separate raw sampling logs and per-measurement baseline/timestamp records have not been located in the reviewed archives and registered run directories, so independent reconstruction from those logs remains incomplete. We preserve that availability distinction without changing the measured values or relabelling a summary table as a raw sampling log. Earlier profiles retain their original GPU-attribution gaps.

Local source paths have been replaced by stable source IDs. The GPU acquisition description was corrected after author clarification; original source hashes remain recorded. Numerical values are unchanged. The selected tables contain no values from the separate hypothetical layout preview.

## Interpretation

These tables reproduce the reported plotting inputs. They do not repeat algorithm fitting or resource sampling. Missing GPU measurements do not, on their own, establish a CPU-only workflow; that classification requires the corresponding execution evidence. A CPU-only or missing result is categorical and must not enter numeric averages or ratios as zero.

For Simulations 2 and 3, the registered CellOracle, GENIE3 and SCODE runners support their CPU execution routes in both scopes. LINGER's campaign and wrapper record CPU execution, but the upstream training-function body was not available for an independent device audit. We retain that distinction in `provenance.json`; a preflight report that CUDA was not initialized is not evidence about the whole training run. SCODE reuses each full-cycle static fit for Global and ZT queries.
