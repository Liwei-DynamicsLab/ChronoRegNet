# CircaGRN

See the [current CircaGRN inputs](../../plotting/input_snapshot/README.md) and the
[benchmark figures and tables](../../../../figures/benchmarks/grn_inference/README.md) for Figures 3 and S4.

The [selection record](configs/selection.json) identifies the four cell types
and the Global and ZT-resolved scoring rules. For Simulation 1, we checked the epoch-500 checkpoint for each CT against the corrected input and evaluated the same candidate universe. The Global and six ZT queries share a fit within each CT. Keep the [cell order and UMI checks](../../README.md#rna-axes-and-cached-observations) enabled.

The [model implementation](../../../../../src/chronoregnet/circagrn/) is part
of the main package. This directory records the [data requirements](data/manifest.json),
[shared inputs](../../data/shared/method_inputs.json) and [environment status](environment/README.md).
The original launcher, exporter and fitted models are outside this repository.
Replaying the original workflow requires those external resources and a verified environment.
