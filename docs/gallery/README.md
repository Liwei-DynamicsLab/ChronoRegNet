# Gallery

Our [homepage](../../README.md#reading-the-outputs) highlights three views from the study. See the original [ClockVAE panels](../images/figure_2a.png) and [Hep.PV panels](../images/figure_4de.png) for the manuscript layout.

We render these views from numerical study tables using our [16 CSV plotting recipes](../../visualization/README.md). They illustrate how to read the outputs, independently of the 1,000-cell software example. Run the commands from the repository root with the [core environment](../../INSTALL.md) or the [plotting requirements](../../visualization/requirements.txt). Choose a new output prefix for each run.

## Cellular phase

<img src="../images/phase_embedding.png" alt="A continuous phase color scale follows the ring of joint encoder states" width="470">

We color the [20,000 simulated cells](../../reproduce/figures/embedding_story/source_data.csv) by ClockVAE phase. Each point uses two precomputed UMAP coordinates of the joint encoder state. The phase color wraps at 24 hours. UMAP distances do not measure elapsed time.

```sh
python visualization/recipes/phase.py embedding reproduce/figures/embedding_story/source_data.csv results/plots/phase
```

[Phase plots](../../visualization/recipes/README_phase.md) · [Original encoder panels](../../reproduce/figures/embedding_story/README.md)

## Continuous weights

<img src="../images/dynamics_heatmap.png" alt="Rows of signed Hep.PV regulatory weights along circadian phase" width="540">

We follow [30 representative TF–target relationships](../../reproduce/figures/liver/source/selected_edge_curves.csv) in periportal hepatocytes (Hep.PV). For each pair we divide the signed weight by its largest absolute value across the sampled phase grid. Read across a row to locate peaks and sign changes. Use the unscaled table to compare magnitudes between rows.

```sh
python visualization/recipes/dynamics.py heatmap reproduce/figures/liver/source/selected_edge_curves.csv results/plots/heatmap --cell-type Hep.PV
```

## Two network snapshots

![Fixed Hep.PV subnetwork at two inferred phases](../images/dynamics_network.png)

We compare [24 Hep.PV relationships](../../reproduce/figures/liver/source/layout_arrows.csv) at 6 and 18 h. Boxes are TFs, circles are targets and arrow width uses one absolute-weight scale across the two panels. For example, follow Klf10 to Ppm1j to see the fitted sign change. This example colors all 24 relationships by sign. In [manuscript Figure 4e](../images/liver_dynamics.png), we highlight eight representative relationships and draw the other 16 in gray.

```sh
python visualization/recipes/dynamics.py network reproduce/figures/liver/source/layout_arrows.csv results/plots/network --phases 6 18
```

[Curve, heatmap and network guide](../../visualization/recipes/README_dynamics.md) · [Hep.PV figure sources](../../reproduce/figures/liver/README.md) · [Image records](../images/manifest.json)

## More plots

Choose a header in [visualization/headers](../../visualization/headers/) and supply your own observations or estimates. We provide [profiles, error and sensitivity plots](../../visualization/README.md#profiles), [comparison plots](../../visualization/recipes/README_comparison.md) and [enrichment plots](../../visualization/README.md#enrichment). The recipes draw the supplied values. They do not reconstruct fitted models or all paper layouts.
