# Stage1 benchmark figures

The author-selected Figure S2g is the three-panel figure in
[`selected_input_scale/`](selected_input_scale/README.md). Its 16-row source
table, rendering code, PDF, PNG, SVG and visual evidence are stored together.
ClockVAE was independently refitted for each input size with sampled-ZT
supervision. This differs from the historical frozen-checkpoint experiment;
the comparison is transductive and not matched for supervision or hardware.
Cyclum uses the author-selected 500-epoch formal refit. Exact prior-value
provenance remains an open publication gate.

`PUBLIC_FIGURE_INDEX.tsv` preserves the original selected paths and hashes.
The mapping to this layout remains in the internal provenance record. The
former four-panel `input_scale/` images, `source_data/input_size_summary.csv`
and `evidence/` remain on the local archive for traceability but are excluded
from the intended Git file set. Their original checks and hashes do not
certify Figure S2g. The older submission-archive inventory remains in
internal provenance, not in the current Git file set.
