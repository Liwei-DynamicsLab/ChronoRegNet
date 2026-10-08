# Benchmark figure reproduction

`render_comparison.py` renders the accepted six-method Global and ZT-resolved
tables. `comparison_style.py` contains the shared matrix, radar and sensitivity
plot implementation. `input_snapshot/` supplies the seven frozen input tables
and color records. The two JSON contracts in this directory retain the project
palette and method order. No model is fitted or evaluated by this entry point.

The reviewed implementation reproduces all 20 selected comparison PNGs pixel for pixel
and all 14 quantitative source tables exactly in the tested environment.
The Dictys per-CT PR figure is not generated or required by this entry point.
New outputs use PNG (300 dpi, white background), editable SVG and PDF.

`requirements.txt` records the complete dependency closure observed for this
plotting entry on Python 3.11.4, Windows. It is separate from method-training
environments and does not certify a clean installation on every platform.

On **Device A**, the historical plotting check used the staged repository.
The following Device A transcript records the reviewed checkout identity by
PUBLIC_PATH_INDEX ID. It is historical and is not an executable public recipe.
The listed input snapshots are
bundled with this candidate; this example does not retrieve other data.

```text
# Device A historical checkout: public-path-index:P0178 (not executable)
python -m venv benchmark/stage2/plotting/.venv
& 'benchmark/stage2/plotting/.venv/Scripts/python.exe' -m pip install -r benchmark/stage2/plotting/requirements.txt
& 'benchmark/stage2/plotting/.venv/Scripts/python.exe' -m pip check
& 'benchmark/stage2/plotting/.venv/Scripts/python.exe' -B -m unittest discover -s benchmark/stage2/plotting -p test_comparison.py
```

On **Device A**, the following render command is a historical transcript.
Its checkout ID is not a filesystem path or a data-acquisition recipe:

```text
# Device A historical checkout: public-path-index:P0179 (not executable)
& 'benchmark/stage2/plotting/.venv/Scripts/python.exe' -B benchmark/stage2/plotting/render_comparison.py `
  --inputs benchmark/stage2/plotting/input_snapshot `
  --method-order benchmark/stage2/plotting/method_order.json `
  --palette benchmark/stage2/plotting/palette.json `
  --output benchmark/stage2/plotting/reproduced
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

`review_pending/legacy/` is retained only as excluded historical evidence.
It is not an alternative current entry point. Existing manuscript figures and
historical resource comparisons are not overwritten by this reproduction.
