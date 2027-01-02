# Benchmark figure reproduction

[render_comparison.py](render_comparison.py) redraws the six-method Global
and ZT-resolved comparisons from [numerical tables and method colors](input_snapshot/README.md)
without fitting or evaluating a model. [comparison_style.py](comparison_style.py)
defines the matrix, radar and sensitivity plots. The two JSON files here
specify the palette and method order.

We generate 20 figure sets, including additional GT-hit summaries. For the exact
manuscript layout, open [Figure 3](../../../figures/benchmarks/grn_inference/figure_3.png)
or [Figure S4](../../../figures/benchmarks/grn_inference/figure_s4.png).
The renderer exports the 252 manuscript entries in `plot_matrix.csv` and
80,724 coordinates in `global_panel_coordinates.csv`. We checked the values
against the manuscript sources at absolute tolerance 1e−12. The separate
plots use probabilities where the manuscript labels percentages.
The Dictys per-CT PR figure is not generated or required by this entry point.
New outputs use PNG (300 dpi, white background), editable SVG and PDF.

`requirements.txt` records the complete dependency closure observed for this
plotting entry on Python 3.11.4, Windows. It is separate from method-training
environments and does not certify a clean installation on every platform.

From the repository root, an isolated plotting check can use the bundled
input snapshots; the commands below do not retrieve other data.

```text
python -m venv reproduce/benchmarks/grn_inference/plotting/.venv
& 'reproduce/benchmarks/grn_inference/plotting/.venv/Scripts/python.exe' -m pip install -r reproduce/benchmarks/grn_inference/plotting/requirements.txt
& 'reproduce/benchmarks/grn_inference/plotting/.venv/Scripts/python.exe' -m pip check
& 'reproduce/benchmarks/grn_inference/plotting/.venv/Scripts/python.exe' -B -m unittest discover -s reproduce/benchmarks/grn_inference/plotting -p test_comparison.py
```

Render the bundled source tables to a new directory:

```text
& 'reproduce/benchmarks/grn_inference/plotting/.venv/Scripts/python.exe' -B reproduce/benchmarks/grn_inference/plotting/render_comparison.py `
  --inputs reproduce/benchmarks/grn_inference/plotting/input_snapshot `
  --method-order reproduce/benchmarks/grn_inference/plotting/method_order.json `
  --palette reproduce/benchmarks/grn_inference/plotting/palette.json `
  --output reproduce/benchmarks/grn_inference/plotting/reproduced
```

Choose a new output directory; existing output directories are refused.
We also checked table replay with NumPy 2.2.6, pandas 2.3.3 and Matplotlib 3.10.8. Font and library versions can affect rendered pixels.
`test_comparison.py` checks incomplete and duplicate CT records,
missing PR endpoints, invalid values, ties and error direction.

MAE, MedAE and RMSE are lower-is-better: radar radii and matrix circle areas
use reversed min-max benefit. Sensitivity curves and error bars retain raw
values. Matrix GT hits are CT sums; comparison bars are equal-weight CT means.
Weight errors are conditional on recovered true edges. The four CTs belong to
one simulation seed and are not independent simulation replicates. Gray
reference lines are CircaGRN means, not significance thresholds.
