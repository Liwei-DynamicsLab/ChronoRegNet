# ChronoRegNet plotting recipes

We provide 16 chart types that you can adapt to your own CSV files. See the [visual gallery](../docs/gallery/README.md) for three worked examples. Plotting requires no model training, external data service or project-specific path. The scripts draw existing estimates. They do not recreate every manuscript panel, infer biological relationships or establish the validity of an input table.

## Start with your own data

1. From the repository root, change into `visualization/`. Use a Python 3.10 or 3.11 environment with NumPy, pandas and Matplotlib installed. See [requirements.txt](requirements.txt) for the tested versions.
2. Choose a chart in the index below. Copy the matching file in `headers/` to your working directory and fill in its columns. The package intentionally contains no observations, precomputed scores or model files.
3. Run from `visualization/`. After filling `data/phase.csv` with the columns from `headers/phase.csv`, run

```powershell
python recipes/phase.py embedding data/phase.csv plots/embedding
python recipes/phase.py cdf data/phase.csv plots/error_cdf
```

For an optional test of the five phase plots, the [existing public embedding table](../reproduce/figures/embedding_story/source_data.csv) has the expected columns. The scripts never download anything. Use your own output prefix each time. The exporter protects existing files.

## Chart index

Each command takes a mode, a populated CSV and a new output prefix. We write SVG, PNG, PDF and a JSON record. The related figures below identify chart families, not exact panel replicas. Read the [Simulation 1 input provenance](../reproduce/benchmarks/grn_inference/README.md#simulation-1-inputs) before using any archived method scores.

| Script | Modes | Input headers | Related figure families |
| --- | --- | --- | --- |
| [phase.py](recipes/phase.py) | embedding, scatter, ring, density, cdf | phase.csv | 2, S1–S3 |
| [profiles.py](recipes/profiles.py) | dispersion, radar, sensitivity | dispersion.csv, radar.csv, sensitivity.csv | 2, 3, S4 |
| [comparison.py](recipes/comparison.py) | matrix, resources, phase | matrix.csv, resources.csv, phase_inputs.csv | 3, S4, S8–S10 |
| [dynamics.py](recipes/dynamics.py) | curves, heatmap, network | curves.csv, edges.csv | 4, S5–S7 |
| [enrichment.py](recipes/enrichment.py) | atlas, scatter | enrichment_atlas.csv, enrichment_scatter.csv | S7 |

See the [phase guide](recipes/README_phase.md), [comparison guide](recipes/README_comparison.md) and [dynamics guide](recipes/README_dynamics.md) for field names, transformations and options. These templates use the standard ChronoRegNet labels where a semantic distinction is required. Adapt your own column names and units before plotting. The example comparison file names in the guides are descriptive. The shorter template names above specify the same required fields.

## Profiles

From `visualization/`, use your populated tables in `data/`.

```powershell
python recipes/profiles.py dispersion data/dispersion.csv plots/dispersion
python recipes/profiles.py radar data/radar.csv plots/radar
python recipes/profiles.py sensitivity data/sensitivity.csv plots/sensitivity
```

- Dispersion uses one circular mean absolute error in hours per arm and concentration. The plot shows every supplied concentration and arm. Use a single summary per pair. The full archived sweep contains more conditions than the manuscript view.
- Radar uses one direction-adjusted score per method, density and metric, already normalized to [0,1] with higher scores better. The renderer never reverses errors or recomputes ranks. Sensitivity uses raw measured values. Precision, recall and F0.1 must be supplied as fractions. They are displayed as percentages.
- Use positive density fractions or the registered labels 0p5pct, 1pct and 2pct. Use one scope per file and the six fixed metric identifiers in the comparison guide. Omit an entire metric if unavailable for all methods. The radar requires at least three. Each plotted metric requires complete observations for the same methods and densities.

## Enrichment

From the same folder, run these commands with your populated tables.

```powershell
python recipes/enrichment.py atlas data/enrichment_atlas.csv plots/enrichment_map
python recipes/enrichment.py scatter data/enrichment_scatter.csv plots/enrichment_scatter
```

Use within-group adjusted P values in (0,1]. In the atlas use one term per cell type and mode, with mode labels Light dominant and Dark dominant. Symbol area represents the negative base-10 logarithm of the adjusted P value. A cross means q = 1. Blank positions are absent rows. In the scatter plot each row must pair the same pathway and cell type between groups. The diagonal marks equal transformed values. Separate within-group tests do not test a between-group difference.

## Export and attribution

Each run saves an SVG, a white-background PNG at 300 dpi, a PDF and a JSON file with input and output checksums. Dense scatter layers are rasterized by default. Add `--vector-points` to the supported phase commands for vector points. Always check the finished layout for your own labels and data. See [common.py](recipes/common.py) for typography and export, and [palette.json](palette.json) for the color definitions. The method order comes from the distributed benchmark order file.

This package covers reusable quantitative charts. Original workflow diagrams, third-party marks, manuscript page assembly, scientific fitting, raw datasets and model weights are outside its scope. Cite [ChronoRegNet](https://github.com/Liwei-DynamicsLab/ChronoRegNet) and the source of your data separately. The included license covers project code, not outside data or illustrations.
