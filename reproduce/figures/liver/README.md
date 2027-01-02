# Liver figures and source tables

We provide the numerical inputs behind Figure 4 and Figures S8–S10, together with compact redraws. We use the same coefficients, gene sets and plotting order for the heatmaps. Panel placement and network layout differ from the manuscript. The workflow schematic (4A) and individual nuclear coordinates (part of 4B, S8 and S9) are outside this table-based redraw. The [liver analysis guide](../../liver/README.md) describes input requirements for the original fits.

## Run from the repository root

Install the Python package and dependencies using our [installation instructions](../../../README.md). The first command checks the included tables. Each plotting command writes editable SVG and 300 dpi PNG files to a new directory.

~~~bash
python reproduce/figures/liver/verify.py
python reproduce/figures/liver/plot.py --output results/liver/pv
python reproduce/figures/liver/plot.py --cell-type Endothelial --output results/liver/endothelial
python reproduce/figures/liver/plot.py --cell-type Fibroblasts --output results/liver/fibroblasts
python reproduce/figures/liver/plot.py --cell-type Hep.CV --output results/liver/cv
python reproduce/figures/liver/plot.py --cell-type "Kupffer cells" --output results/liver/kupffer
~~~

The default Hep.PV command also draws the KLF10 atlas heatmap and all five cell types' enrichment panels. We shade inferred phases [12, 24) in gray. All other phases in [0, 12) belong to the Light window. This revision supersedes the earlier [8, 20) grouping, without rotating fitted weights.

## Panel map

All CSVs are in [source/](source/). Figure 4B–H focuses on Hep.PV (11,545 nuclei). Figure S8 shows endothelial cells (A–C, 2,015) and fibroblasts (D–F, 964). Figure S9 shows Hep.CV (A–C, 4,857) and Kupffer cells (D–F, 955). Figure S10D–G follows Hep.CV, endothelial cells, Kupffer cells and fibroblasts in that order.

| Panel | Inputs | What we draw |
|---|---|---|
| 4B, S8A/D, S9A/D | `phase_density.csv`, `programs.csv`, `tf_curves.csv` | Phase densities for six sampling ZTs, TF phase, contrast, strength percentile and smoothed retention curves. |
| 4C, S8B/E, S9B/E | `tf_curves.csv` | Expression and counts of retained targets at 96 phases for six TFs per program. |
| 4D, S8B/E, S9B/E | `edges.csv`, `selected_edge_curves.csv` | Thirty edges per cell type. We divide each signed curve by its maximum absolute value on the 96-point grid. Gray labels indicate Dark-dominant edges. |
| 4E | `network_edges.csv`, `layout_arrows.csv` | The same 24 Hep.PV relationships at 6 and 18 h. Eight representative edges encode sign and magnitude. Gray arrows give context. |
| S8C/F, S9C/F | `supplementary_networks.csv` | Fixed subnetworks at 0, 4, 12 and 16 h. |
| 4F–G, S10D–G | `core_tf_curves.csv`, `core_edges.csv` | Six core clock factors and the selected heatmaps. In Hep.PV, nine retained edges involve Nr1d1 or Nr1d2. The other four factors have zero retained counts at every phase, shown by overlapping dashed lines. |
| 4H | `atlas_targets.csv` | The 832 shared Hep.PV curves before the 1% cutoff, ordered by the phase of maximum absolute weight. We scale by the continuous maximum, `abs(mesor) + hypot(cosine, sine)`. Empty coefficients indicate no fitted Hep.PV match in the atlas list. |
| S10A–C | `ora_a.csv`, `ora_b.csv`, `ora_c.csv` | Paired effects, cross-cell-type enrichment and the two separate enrichment scores for 80 terms per cell type. Dot area encodes overlap. An outline in B denotes recurrence at 0.5% or 2%. Dotted lines in C mark q = 0.05. |
| S10 numerical checks | `ora_queries.csv`, `ora_counts.csv` | Query sizes and complete term counts for all 40 primary target families, including terms with zero overlap. |
| KLF10 binding analysis | `klf10_binding.csv`, `klf10_reference.csv` | Independent functional-table matches and their conditional enrichment test. |

## How we verify the results

[verify.py](verify.py) reconstructs signed curves, checks TF and network summaries, checks the atlas row order and recomputes the full 73,270 one-sided hypergeometric tests at 1% target density. We apply Benjamini–Hochberg correction within each cell type, program and database separately. We compare the resulting q values, overlaps and odds ratios against the S10 displays. Reportable terms require q below 0.05, an odds ratio above 1 and at least three overlapping genes. The two programs are tested against their own scoreable backgrounds. The scatter is a descriptive comparison.

The query table has 240 rows covering 5 cell types, 2 programs, 4 databases, 3 densities and 2 scopes. Only the primary target-only families have full term counts here. We retain the recorded sensitivity flags. Rebuilding those flags, endpoint analyses and pathway membership from scratch requires the original edge table, skeletons and pathway snapshots. We do not redistribute complete database annotations.

If you have the original 2%-ever coefficient export, add `--edges PATH_TO_CSV` to the verification command. This additionally recovers all 60 TF selections, the 150 representative edges, target and edge counts by window, and the 531 retained Hep.PV KLF10 targets. We use analytic extrema for the TF programs, including exact ties at the positive extremum, and the original 96-point grid peaks for ORA. See [programs.py](../../liver/analysis/programs.py) and [target_sets.py](../../liver/analysis/target_sets.py).

## Two KLF10 questions

1. **Which atlas targets did we fit?** We collapsed repeated cis-regulatory-element links in [Tong et al., Supplementary Table 4](https://doi.org/10.1093/gpbjnl/qzag050) to 1,154 distinct hepatocyte targets. Before the 1% cutoff, 812 occurred in both fitted networks, 20 only in Hep.PV and 18 only in Hep.CV. The union therefore contains 850 targets. For Figure 4H we select only the 832 rows with `present_PV` set to true and sort by `display_row`. The first row, Klf10 → Dusp16, changes from positive at 6 h to negative at 10 h.
2. **Which retained Hep.PV targets have independent binding annotations?** Among 531 targets selected at least once at 1%, 11 matched [Ruberto et al., Figure 7 Source Data 1](https://doi.org/10.7554/eLife.65574). Seven had both ChIP enrichment and a reported P value. Compared with 306 of 795 in the functional table, the ratio is 1.65 and the one-sided P value is 0.081. This comparison did not reach statistical significance. The 520 unlisted targets remain unassessed. These whole-liver ZT9 annotations cannot establish model-wide precision, hepatocyte zone, sign or peak phase.

To repeat the symbol match, export the `KLF10_network` worksheet as CSV with worksheet row 3 as the header. Keep `node name`, `Mfold` and `pval`. Run `python reproduce/liver/analysis/klf10.py --network PATH_TO_CSV`. The check uses case-insensitive exact gene symbols.
