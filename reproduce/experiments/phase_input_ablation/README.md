# Figure S10 · How phase input affects network inference

We hold the pooled RNA, cell types, candidate edges and center cells fixed.
We change only the phase assigned to each pool. Direct ZT uses the sample
collection time, ClockVAE uses each cell's inferred phase, and True phase
uses the simulated phase. Every arm retains the original ClockVAE-derived
neighbors. This comparison isolates the phase supplied to CircaGRN within
those pools. It does not test three different ways to construct the pools.

We use **corrected cells-by-genes observations** for S10. This matched subset
is distinct from the [historical Simulation 1 benchmark](../../benchmarks/grn_inference/README.md)
in Figures 3 and S4. It does not replace those results or compare six methods.

## Redraw from the public table

With ChronoRegNet installed, run from the repository root into a new folder.

```sh
python reproduce/experiments/phase_input_ablation/plot.py --output results/figure_s10
```

The [table](source_data.csv) records each of the 108 plotted values and its
four CT contributions. The script verifies the table checksum, completeness,
cell-type means, scale and range before writing `figure_s10.png` (300 dpi),
`figure_s10.svg` and `figure_s10.pdf`. This is a redraw from the recorded
numbers. Font metrics and layout may differ from the submitted artwork.

| Panels | Quantity | Plotted value |
| --- | --- | --- |
| a–c | Precision, recall and F0.1 | CT mean × 100, in percent |
| d–f | MAE, MedAE and RMSE | CT mean of the conditional edge-weight error |

At each density (0.5%, 1%, 2%) we rank the 381,380 candidate edges per CT
by continuous-cycle RMS for Global selection or by absolute weight separately
at ZT 0, 4, 8, 12, 16 and 20 for ZT-resolved selection. We use the native
Fourier coefficients. ZT-resolved F0.1 combines the CT's mean precision and
mean recall across ZTs. Errors use target-wise L1-normalized absolute weights
on selected ground-truth hits. We then average each quantity equally across
CT1–CT4. The four CTs come from one simulation. S10 reports fixed densities
only and makes no full-ranking or resource comparisons.

## Matched cohort and model settings

- We pool each center with its 30 fixed neighbors within the cell type. For
  each arm we take the angle of the unweighted mean of 31 unit vectors.
- We draw 1,000 centers per CT from the original 5,000 using proportional
  sampling-ZT strata, largest-remainder allocation and one seed (2026).
  These 4,000 centers are unrelated to the tutorial dataset.
- A source needs a potential destination 1–2 hours ahead in **all three**
  arms. We apply the intersection before optimal transport. All 1,000 centers
  remain eligible as destinations in each CT. We never widen the window.
- Each arm uses unit-length cosine and sine features (`point`). The κ vector
  of ones is a placeholder. Standard CircaGRN keeps its posterior moments
  with concentration attenuation and unrestricted sources by default.

| Cell type | Centers | Shared eligible sources | Fit seed in each arm |
| --- | ---: | ---: | ---: |
| CT1 | 1,000 | 999 | 2026 |
| CT2 | 1,000 | 1,000 | 2027 |
| CT3 | 1,000 | 1,000 | 2028 |
| CT4 | 1,000 | 995 | 2029 |

The [protocol](protocol.json) specifies the 12 fits, including PCA, transport,
penalties and 500 epochs. We use the endpoint. The minimum training NLL is
diagnostic only.

## External inputs and verification

The public table is sufficient for the redraw. Repeating the fits requires
the exact original simulation inputs and corrected technical-expression
arrays. We provide [checksums](checksums.json) to verify local copies. These
records do not supply the arrays or a download location.

1. For Simulation 1 the source matrix was cells by genes. We verified its
   20,000 row totals against the independent `rna_target_umi` metadata and
   checked the pooled totals. We retained all rows, used `log1p` of pooled
   counts plus Gaussian jitter (σ = 0.1, seed 2026) and rebuilt depth and
   batch correction on all 5,000 rows per CT before selecting centers.
2. [prepare.py](prepare.py) takes a folder with the eight `phase_inputs` files
   and a separate folder containing `<CT>/module_a/technical_corrected_expression.npy`
   and `<CT>/module_a/gene_names.npy`. Only the recorded corrected caches
   pass. We use `z_hat_source` from the phase archive, never its historical
   depth or counts. We check the IDs, neighbor membership, selected indices,
   phases and masks before using a prepared unit.
3. [fit.py](fit.py) is an explicit, single-CT, single-arm CUDA entry point.
   It rechecks the prepared files and skeleton before starting a new fit.
   Run it separately for each CT and arm only if the required inputs are
   available. It does not resume checkpoints. The public source table and the
   tutorial inputs cannot substitute for these files.

```sh
python reproduce/experiments/phase_input_ablation/prepare.py --inputs inputs/phase --corrected inputs/corrected --output results/s10_prepared
python reproduce/experiments/phase_input_ablation/fit.py --prepared results/s10_prepared --skeleton inputs/skeleton_integrated.npz --output results/s10_fits --ct CT1 --arm clockvae
```

The [fixed-density evaluator](../../benchmarks/grn_inference/evaluation/support/README.md)
requires the original aligned candidate universe and predictions. For each
native parameter archive, use the indexed TF and gene names and the unscaled
`beta_e0`, `fourier_cos` and `fourier_sin` as `beta0`, `beta_cos` and
`beta_sin`. Use `continuous_fourier` with `global_rms` and `per_zt`.
To cross-check the 72 original evaluation summaries against the public table,
point the verifier at a directory containing
`<CT>/<arm>/<scope>/<density>/summary.json` (for example
`CT1/clockvae/Global/0.005/summary.json`).

```sh
python reproduce/experiments/phase_input_ablation/verify_summaries.py results/fixed_density
```

The verifier checks 432 CT entries and all 108 displayed bars. It reads
existing summaries and runs no training or prediction.
