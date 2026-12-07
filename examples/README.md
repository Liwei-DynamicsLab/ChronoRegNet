# Examples

Our examples connect documented input formats to executable commands and outputs that can be inspected. Choose the scope you need:

- [Tiny paired-input pipeline](tiny_multiome/README.md): actual CPU training,
  phase inference, pooling, GRN fitting and edge exports on 1,000 invented cells.
- [Full ClockVAE phase example](tiny_multiome/README.md#full-clockvae-phase-example):
  the full model architecture and training schedule on the same invented cells,
  with separate training/validation scores and a sample-ZT baseline.
- `circular_pooling.py`: an eight-cell demonstration of circular neighbors.

These examples generate their inputs locally and require no external data. The
two-epoch pipeline checks software execution; use the full phase example to
inspect learned phase predictions. Neither is a substitute for the manuscript's
simulation or biological experiments.

## Real liver data

Our [liver workflow](../reproduce/liver/README.md) uses paired RNA and
chromatin-derived gene activity from the study registered as
[GSE288579](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE288579).
We have also checked a 1,000-cell subset of the selected processed liver cohort:
200 cells each from Hep.PV, Hep.CV, endothelial, Kupffer and fibroblast populations,
covering ZT2, ZT6, ZT10, ZT14, ZT18 and ZT22.

This local check runs the selected pretrained ClockVAE and within-cell-type
circular pooling. It retains the model's 2,000-feature axis, 99 seed genes and
training-derived scalers. The cells came from the historical validation split,
which was used for checkpoint selection. The check demonstrates inference and
pooling on real inputs; it is not independent validation, training from scratch,
or a complete GRN rerun. Collection ZT is not single-cell phase ground truth.

The processed subset and matching pretrained weights are not currently bundled
with these examples. The GEO accession provides the source study, not our
processed input and checkpoint. A downloadable real-data tutorial still needs
that delivery step. Consult [data availability](../docs/data_availability.md)
and the liver workflow's frozen input manifests before attempting reproduction.

## Circular pooling

We use eight invented cells to demonstrate the ClockVAE pooling functions. We
select one circular nearest neighbor within each cell type and condition, then
sum the two cells' raw RNA counts. Cells at 23.5 h and 0.5 h are neighbors
across the 24-hour boundary.

Install ChronoRegNet as shown in the
[installation guide](../INSTALL.md). From the repository root, in
that environment, run:

```sh
python examples/circular_pooling.py
```

The key inputs and expected outputs are:

| Cell | Supplied phase | Raw counts (gene 1, gene 2) | Selected neighbor | Pooled phase | Pooled counts |
| --- | ---: | --- | --- | ---: | --- |
| `cell_0` | 23.5 h | (1, 0) | `cell_1` | 0.00 h | (3, 1) |
| `cell_1` | 0.5 h | (2, 1) | `cell_0` | 0.00 h | (3, 1) |

The two phases meet across midnight on a 24-hour circle. Each pool contains
the center cell and one neighbor, so `cell_0` has pooled counts `(1, 0) +
(2, 1) = (3, 1)`. The terminal table includes all eight cells in two separate
cell-type groups.

We supply the phases as illustrative inputs; they are not ClockVAE predictions.
This example does not train a model, establish biological performance, or
constitute a Stage2 handoff. For recorded scientific figures, use our
[illustrated tutorials](../docs/tutorials/README.md) and [gallery](../docs/gallery/README.md).
