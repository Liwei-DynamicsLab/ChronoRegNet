# Circular pooling example

This example uses eight invented cells to demonstrate the reviewed ClockVAE
pooling functions. It selects one circular nearest neighbor within each cell
type and condition, then sums the two cells' raw RNA counts. Cells at 23.5 h
and 0.5 h are neighbors across the 24-hour boundary.

From the repository root, in a Python 3.10 or newer environment:

```sh
python -m pip install -e packages/clockvae
python examples/circular_pooling.py
```

The table reports pooled phase in hours and the two summed gene counts. The
input phases are illustrative values, not ClockVAE predictions. This example
does not train a model, establish biological performance, or constitute a
Stage2 handoff.
