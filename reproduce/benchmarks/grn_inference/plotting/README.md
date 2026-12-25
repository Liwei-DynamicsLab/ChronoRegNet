# Benchmark figure reproduction

For Figures 3 and S4, see the [limits of the archived scores](../README.md#simulation-1-inputs).
[render_comparison.py](render_comparison.py) redraws the six-method Global
and ZT-resolved comparisons from [six CSVs and a color file](input_snapshot/README.md)
without fitting or evaluating a model. [comparison_style.py](comparison_style.py)
defines the matrix, radar and sensitivity plots. The two JSON files here
specify the palette and method order.

The reviewed implementation reproduces all 20 selected comparison PNGs pixel for pixel
and all 14 quantitative source tables exactly in the tested environment.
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
A clean plotting environment remains a separate release check.
`test_comparison.py` checks incomplete and duplicate CT records,
missing PR endpoints, invalid values, ties and error direction.

MAE, MedAE and RMSE are lower-is-better: radar radii and matrix circle areas
use reversed min-max benefit. Sensitivity curves and error bars retain raw
values. Matrix GT hits are CT sums; comparison bars are equal-weight CT means.
Weight errors are conditional on recovered true edges. The four CTs belong to
one simulation seed and are not independent simulation replicates. Gray
reference lines are CircaGRN means, not significance thresholds.
