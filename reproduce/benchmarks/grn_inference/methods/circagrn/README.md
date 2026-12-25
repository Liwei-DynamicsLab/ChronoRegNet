# CircaGRN

For Figures 3 and S4, read the [limits of the archived CircaGRN scores](../../README.md#simulation-1-inputs)
alongside the [benchmark figures and tables](../../../../figures/benchmarks/grn_inference/README.md).

The [selection record](configs/selection.json) identifies the four cell types
and the Global and ZT-resolved scoring rules. The original export checked each
cell type and the 500-epoch endpoint before mapping predictions to the common
candidate universe.

The [model implementation](../../../../../src/chronoregnet/circagrn/) is part
of the main package. This directory records the [data requirements](data/manifest.json),
[shared inputs](../../data/shared/method_inputs.json) and [environment status](environment/README.md).
The original launcher, exporter and fitted models are outside this repository.
Replaying the original workflow requires those external resources and a verified environment.
