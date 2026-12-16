# CircaGRN

The Simulation 1 values in Figures 3 and S4 predate the RNA axis correction.
See [scope and limitations](../../README.md) before interpreting the comparison.

`code/export_circagrn_scheme2.py` exports the selected four-CT Stage2 model
results to the common candidate universe. The reviewed candidate checks each
unit's recorded CT identity and exactly 500 completed epochs, and records the
unit/model metadata, target-axis and exporter hashes. Four guard tests pass.
Scientific parameters and accepted prediction tables are unchanged.

`code/ct1/launch_sequential.py` is the historical four-CT launcher despite its
directory name. Its full source was inspected. It binds machine-local paths
and does not provide a portable installation or the required attended visual
handoff between formal stages. It remains historical, excluded from Git and
must not be promoted to a supported public command without those changes.

`configs/selection.json`, `data/manifest.json` and `environment/`
record selection, shared inputs and environment status. The historical file inventory remains in internal provenance.
The model implementation is reviewed under the separate Stage2 module, not
duplicated here. Comparison figures are under `../../figures/`; large results
remain in the submission archive. Formal execution requires the registered model environment.

Reviewed candidate code and local tests are not full release acceptance.
Stage2 clean installation and the shared-input release chain remain open.
