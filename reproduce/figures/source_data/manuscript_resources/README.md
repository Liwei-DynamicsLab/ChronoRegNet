# Manuscript resource measurements

We retain the numerical resource inputs used in Figure S4c and Figures S8c–d and S9c–d. The corresponding S8 and S9 artwork is byte-identical to the images embedded in the selected supporting document.

| File | Contents |
| --- | --- |
| `resource_summary.csv` | All 84 plotted resource entries, original recorded values, missingness and supplement status |
| `author_gpu_measurements.csv` | Six author-reported GPU-memory supplements for Simulations 2 and 3 |
| `author_zt_remeasurements.csv` | Twelve author-reported ZT-scoped timing and RAM remeasurements for CircaGRN and SCODE |
| `provenance.json` | Source hashes, normalization, source types, artwork identities and verification limits |

`plotted_value` is the numerical value used in the figure; `displayed_value` is its formatted label. Empty numerical values with an `NA` label remain missing. The `original_*` columns describe earlier source records and must not be silently substituted for the selected plotted values.

## Supplement provenance

The GPU supplements are 1,429/1,147/15,240 MiB for Simulation 2 and 1,405/1,378/21,470 MiB for Simulation 3, ordered as CircaGRN Global, CircaGRN ZT-resolved and Dictys ZT-resolved. They are author-reported measurements of the increment above the prelaunch GPU-memory baseline, obtained separately from the original timing and RAM traces. They are not PID-attributed peaks recovered from the original profiles.

The twelve ZT supplements replace displayed timing and RAM values for CircaGRN and SCODE across the three simulations. We retain them as author-reported independent remeasurements. Raw traces and hardware identifiers for these supplements have not been independently verified. The original GPU-attribution gaps remain recorded; the supplement does not repair or overwrite those original logs.

Local source paths have been replaced by stable source IDs. All other source-table fields and values are retained. The selected tables contain no values from the separate hypothetical layout preview.

## Interpretation

These tables reproduce the reported plotting inputs. They do not repeat algorithm fitting or resource sampling. Missing GPU measurements do not, on their own, establish a CPU-only workflow; that classification requires the corresponding execution evidence. A CPU-only or missing result is categorical and must not enter numeric averages or ratios as zero.

For Simulations 2 and 3, the registered CellOracle, GENIE3 and SCODE runners support their CPU execution routes in both scopes. LINGER's campaign and wrapper record CPU execution, but the upstream training-function body was not available for an independent device audit. We retain that distinction in `provenance.json`; a preflight report that CUDA was not initialized is not evidence about the whole training run. SCODE reuses each full-cycle static fit for Global and ZT queries.
