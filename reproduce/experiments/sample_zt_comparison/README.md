# Can molecular profiles refine sampling ZT?

## Figure 2G–H

We varied the concentration κbio of the generating phase distribution around sampling ZT. A higher concentration gives less phase variation among cells sampled at the same ZT. This quantity differs from the concentration that ClockVAE estimates for an individual cell.

| Trace | Input for phase prediction | Training |
|---|---|---|
| ClockVAE (Seed + ZT), `selected_78` | Paired RNA and ATAC with 78 seed genes and 1,922 additional genes, plus cell type | Sampling ZT provides weak supervision |
| ClockVAE (ZT only), `zt_only` | Paired RNA and ATAC with 2,000 background genes, plus cell type | Sampling ZT provides weak supervision |
| Sample ZT (no model), `direct_sample_zt` | Assign each cell its sample's ZT | No fit |

The **ZT only** label describes supervision. The background model uses molecular profiles with no forced seed block. Six candidate genes occur in its background. We retained [78 genes](common/selected_seed_evidence.csv) under the 1% training detection rule for the seed model. The [ordered feature lists](common/) were fixed across concentrations.

From the repository root, run

```bash
python reproduce/experiments/sample_zt_comparison/figure2gh.py --output results/figure2gh
```

The script checks the [four-point source](../../figures/source_data/sample_zt_comparison/figure2gh.csv) against the [full scan](../../figures/source_data/sample_zt_comparison/metrics.csv) and draws standalone panels in PNG, PDF and editable SVG with a CSV. Omit `--output` to check the numbers only. These commands need no training inputs.

- **G** uses all 12 circular MAEs at κbio = 0.2, 0.8, 1.6 and 2.0, measured on the same 10,000 validation cells within each concentration.
- **H** subtracts the background model's MAE at each concentration from the other two MAEs. Negative differences favor the displayed approach. At 1.6, the seed model, background model and direct assignment have MAEs of 1.314, 2.086 and 2.977 h. The seed model's difference is −0.772 h.

We use one initialization per trained arm (42). The full scan records 42 on every row as a design label. In the four-point table the initialization field is empty for direct assignment. Its MAE is measured, and it has no model seed. The standalone plot labels the four actual concentrations on the horizontal axis.

## Full scan

[protocol.json](protocol.json) covers ten concentrations from 0.2 through 2.0 in steps of 0.2 and includes an additional `original_27` arm. [results.csv](../../figures/source_data/sample_zt_comparison/results.csv) gives the 30 fit summaries with a repeated direct baseline. [metrics.csv](../../figures/source_data/sample_zt_comparison/metrics.csv) records all 40 arm-by-concentration measurements and contrasts. Figure 2G–H shows four of these ten concentrations. The 27-seed arm here has a different ordered background from the [modality experiment](../modality_ablation/README.md).

Across all ten concentrations, Seed + ZT gave lower MAE than direct ZT assignment at nine concentrations and lower MAE than the background model at eight. Direct assignment performed best at κbio = 0.2. The background model outperformed Seed + ZT at 1.2 and 1.4. The largest gain over the background model occurred at 1.6.

Each simulation contains 20,000 cells with the same train/validation split. We use seed 42 for generation and initialization and seed 43 for biological phases, with shared uniform quantiles across conditions. We keep true phase out of training and checkpoint selection. We score predictions without post-hoc alignment to the truth.

[run.py](run.py) and [run_stage1.py](run_stage1.py) document the input checks, model interface and evaluation for the registered campaign. [plot.R](plot.R) draws the full campaign views. Repeating those fits requires per-condition matrices, input manifests, cell metadata and generation checks in the recorded directory layout. These materials are outside this release.
