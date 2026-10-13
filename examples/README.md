# Circular pooling example

This example uses eight invented cells to demonstrate the reviewed ClockVAE
pooling functions. It selects one circular nearest neighbor within each cell
type and condition, then sums the two cells' raw RNA counts. Cells at 23.5 h
and 0.5 h are neighbors across the 24-hour boundary.

Install the ClockVAE component as shown in the
[installation guide](../docs/INSTALLATION.md). From the repository root, in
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

The phases are illustrative inputs, not ClockVAE predictions. This example
does not train a model, establish biological performance, or constitute a
Stage2 handoff. For actual recorded scientific figures, use the
[illustrated tutorials](../docs/tutorials/README.md) and [gallery](../docs/gallery/README.md).
