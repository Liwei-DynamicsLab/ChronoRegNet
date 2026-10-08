# Dictys

The selected historical sources have been read. `code/` now contains reviewed
candidates with local input/export guard fixes; previous bytes remain in the
private review archive. These files remain excluded from Git until portability,
dependencies and licensing gates are closed. No new training was launched.

| File | Purpose and boundary |
|---|---|
| `code/prepare_dictys_input.py` | Register expression, candidate mask and exact cell/gene axes |
| `code/run_dictys_task.py` | Native task fitting, resource evidence and candidate-edge export |
| `code/global/run_dictys_task_gpu_single_context.py` | Global GPU runner with a short-lived CUDA probe |
| `code/global/run_global_gpu_device_b.py` | Frozen Device B environment, GPU and input prechecks; not a portable launcher |
| `code/global/RUN_DEVICE_B_GLOBAL_GPU.ps1` | Historical Windows-to-WSL entry point |
| `code/assemble_dictys_ct1_zt_v3_2.py` | Historical CT1 time-resolved assembly; not a generic four-CT API |
| `code/test_dictys_guards.py` | Required input hashes, extra-row rejection, identifier quoting and duplicate-edge checks |

Prepared inputs must register all required file hashes. Native weight and mask
tables must have exactly matching row counts, including the final row. Exports
quote CSV identifiers and reject duplicate edges even outside the candidate set.
Five guard tests pass, with both native runners covered where applicable.

Global means a separate pooled network within each CT, not a network merged
across CTs. All four selected Global runs completed and were accepted using
post-run numerical, hash and attended visual checks. The four-CT comparison is
available under `../../figures/global/`; no training is currently required to
reproduce those frozen figures.

The frozen launchers and the native resource collector still require release
work. Post-run acceptance must independently check the complete finite loss
record and diagnostic bundle; process exit alone is not acceptance. The CT4
resource clock discrepancy was resolved: use the monotonic-clock duration of
58,051.0703 seconds. The UTC start/end difference is shorter by 2,082.7890
seconds because the calendar clock changed during the run; UTC values remain
event labels. Historical GPU fallback measurements must not be described as
verified process-attributed memory.

`configs/selection.json`, `data/manifest.json`, `environment/` and `files.tsv`
record experiment selection, inputs, installation status, purpose and hashes.
Large results remain in the submission archive. Formal execution belongs on
Device B; local guard fixtures do not replace clean installation or formal QA.
