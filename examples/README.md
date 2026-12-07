# Examples

We provide two examples that need no private data:

- [Tiny paired-input pipeline](tiny_multiome/README.md): actual CPU training,
  phase inference, pooling, GRN fitting and edge exports on 1,000 invented cells.
- `circular_pooling.py`: an eight-cell demonstration of circular neighbors.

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
