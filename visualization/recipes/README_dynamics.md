# Phase-dependent profiles and edge weights

Run `recipes/dynamics.py` from the gallery root with a UTF-8 CSV. Choose a new output prefix without an extension. Each run writes SVG, PDF, 300 dpi PNG and a JSON record with input and output checksums. The recipes plot supplied measurements or model estimates. They do not fit a model or identify significant edges.

## Inputs

Use one row per phase and TF for the profile plot, or per phase and directed TF–target pair for the other two plots. Use hours in the half-open interval [0, 24). If the table contains multiple cell types, use `--cell-type` with the exact value from the `cell_type` column. Select one analysis condition, threshold and replicate before plotting. Repeated observations of the same keyed phase are rejected.

| Plot | Required columns | Optional columns |
|---|---|---|
| `curves` | `tf`, `phase_hour`, `expression_log2_cpm_plus_1`, and either `activity_log2_target_count_plus_1` or `target_count` | `cell_type`, `tf_subgroup`, `display_color` |
| `heatmap` | `tf`, `target`, `phase_hour`, `signed_weight` | `cell_type`, `heatmap_row_order`, `edge_subgroup` |
| `network` | `tf`, `target`, `phase_hour`, `signed_weight` | `cell_type` |

## Paired TF profiles

For the command below, supply your own long-format table and replace the cell type and TF symbols as needed.

```shell
python recipes/dynamics.py curves profiles.csv figures/profile --cell-type Hep.PV --tfs Clock Arntl Nr1d1 Nr1d2
```

Use a complete, evenly spaced phase grid starting at zero. The line closes at 24 h using the value at zero. The gray band covers 12–24 h. The right panel shows the log-transformed count of retained targets, which depends on the selection rule. If both count columns exist, the precomputed log column takes precedence. Each subgroup gets a separate row with up to eight TFs. Leader lines separate coincident end labels. Provide one consistent `display_color` per TF if desired.

## Signed edge heatmap

```shell
python recipes/dynamics.py heatmap weights.csv figures/weight_profiles
```

Use the same phase grid rules as for the profiles. Each row is divided by its largest absolute weight. An all-zero row remains zero. A row therefore shows sign and relative variation over the cycle. Compare absolute magnitudes using the unscaled input table. A dashed line marks 12 h. The plot preserves first appearance order unless `heatmap_row_order` is provided. Labels for rows whose `edge_subgroup` starts with “Dark” have gray backgrounds. Row labels are suppressed above 40 edges or when `--hide-labels` is specified.

## Two snapshots of a fixed subnetwork

```shell
python recipes/dynamics.py network selected_edges.csv figures/network --phases 6 18
```

Supply a small selected subnetwork with at most six TFs and 16 targets. Both requested phases must contain exactly the same directed pairs. A numerical zero omits the arrow at that phase. Missing measurements are rejected. Boxes denote TFs, circles denote target genes. Arrow direction runs from TF to target. Warm and cool colors encode positive and negative fitted weights. Both panels use identical node positions and the same absolute weight scale. Check for crossing arrows when selecting a dense subnetwork.

These reusable layouts differ from the manuscript composites. They contain no hard-coded gene lists or study data.
