# Figure S2: Stage1 input-scale comparison

The author-selected Figure S2 is the one-row, three-panel comparison in
`visualization/checkpoint_figure.{pdf,png,svg}`. Panel a shows circular MAE
(hours, lower is better) with 95% cell-resampling intervals; panel b shows
fit-plus-inference wall time on a logarithmic axis; panel c shows peak process
tree host RSS. The exact 16-row plotted table is
`visualization/source_data.csv`. Circular correlation remains in the table but
is not a selected panel. The former four-panel `../input_scale/` package and
`../source_data/input_size_summary.csv` are historical and have a different
source-table SHA-256.

The four ClockVAE rows are independently fitted and reevaluated at 60, 600,
6,000 and 10,000 cells (training seed 42). Training used RNA, ATAC and
per-cell sampled-ZT labels with supervision weight 0.3. Reading sampled ZT
from the paired metadata is an explicit exception to the historical
benchmark method-input boundary, which excluded sampled ZT. The remaining 12
Tempo, Cyclum and CYCLOPS rows retain their historical numeric results;
their CSV integer formatting was normalized in the selected export.
Continuous true phase was not supplied to ClockVAE training or checkpoint
selection. The displayed accuracy values come from the independent evaluator,
not from the trainer's placeholder phase-error logs.

All four sizes belong to one deterministic nested development-cohort family.
ClockVAE was fitted and evaluated on that same cohort; this is a transductive
comparison, not external generalization. The MAE intervals are 95% percentile
bootstrap intervals from 1,000 cell resamples stratified by cell type and
sampled ZT (bootstrap seed 2026). They do not measure variation across model
refits, cohort draws or hardware runs. The methods differ in input information,
modalities and CPU/GPU execution, so the time panel is a descriptive resource
record rather than an input- or hardware-matched speed ranking.

`render_figure.py` is a plotting-only, standalone redraw of the frozen CSV.
It verifies the bundled source and palette SHA-256 values and refuses to
overwrite an existing output directory. Its only Python dependencies are
Matplotlib and Pillow, which must be installed in the selected Python
environment before running the command. The Device A verification used
Matplotlib 3.7.5 and Pillow 10.4.0. To redraw on **Device A Positron**, run
from the local GitHub checkout root with that environment's Python:

```powershell
python benchmark/stage1/figures/selected_input_scale/render_figure.py --output benchmark/stage1/figures/selected_input_scale/redraw_001
```

The redraw creates `redraw_001/visualization/` with SVG, 300 dpi white PNG,
PDF, the exact source CSV, palette and code snapshots, relative-path manifest,
machine QA report and stage decision. It does not train methods, recompute
metrics, or reproduce the upstream benchmark runs. Differences in SVG/PDF
file bytes between Matplotlib exports do not change the selected originals;
the archived redraw check matched the selected PNG pixel for pixel.
