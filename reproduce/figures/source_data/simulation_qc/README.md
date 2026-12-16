# Figure S1 · Simulation 1 quality control

We summarize 20,000 simulated cells from four cell types. The tables retain aggregate measurements and selected curves. [Input identities](sources.json) identify the source exports and cell metadata. We matched cell IDs in order and checked the generating phases before aggregation.

| Panels | Files | Definition |
| --- | --- | --- |
| a–b | [Library statistics](library_summary.csv), [phase coverage](phase_coverage.csv), [batch counts](batch_counts.csv), [depth matches](baseline_summary.csv) | Mean, range and linear quartiles for depth, detected features, fraction and complexity by cell type and pooled. Complexity uses log detected features divided by log depth. Phase bins span 2 h. We compared realized depth to independently recorded target depth. |
| c | [Dynamic-edge distributions](dynamic_edges.csv) | We retained 944 dynamic true edge records across four cell types. We provide 25 equal-width amplitude bins per cell type and 2 h peak-phase bins across all types. Density is count divided by the group count and bin width. |
| d | [Clock gene profiles](clock_gene_zt.csv) | Six sampling times for each gene, modality and cell type. Use the row-scaled signal and check the status for constant rows. |
| e | [Binned signals](clock_gene_curve.csv) and [harmonic coefficients](harmonic_gene_metrics.csv) | Arntl, Clock, Per1, Per2, Per3 and Cry1. We translate zero-based cell-type indices 0–3 to CT1–CT4. Evaluate the intercept plus cosine and sine terms at 2π × hour / 24. |
| f | [Generating functions](edge_function.csv) | Six directed relationships, four cell types and 241 grid points. These are simulation truth, independent of the inference benchmark. |
| g | [Fivefold ridge errors](baseline_summary.csv) | We average the absolute wrapped difference in hours between each held-out prediction and generating phase. The `All` rows include every cell and must be excluded when combining CT rows. |

These summaries support checking the displayed statistics. They omit individual cell coordinates, exact scatter layers and violin densities. We do not distribute the simulation matrix or a complete Figure S1 renderer.
