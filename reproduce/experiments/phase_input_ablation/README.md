# Figure S7 · How phase input affects network inference

We hold the pooled RNA, cell types, candidate edges and center cells fixed.
We change only the phase assigned to each pool. Direct ZT uses the sample
collection time, ClockVAE uses each cell's inferred phase, and True phase
uses the simulated phase. Every arm retains the original ClockVAE-derived
neighbors. This comparison isolates the phase supplied to CircaGRN within
those pools. It does not test three different ways to construct the pools.

For S7, we fit each of the three phase inputs separately in four cell types
(CTs), giving 12 fits on a matched subset of Simulation 1. The
[six-method comparison in Figures 3 and S4](../../benchmarks/grn_inference/README.md#comparison-files)
uses the full cohort.

## Redraw from the public table

With ChronoRegNet installed, run from the repository root into a new folder.

```sh
python reproduce/experiments/phase_input_ablation/plot.py --output results/figure_s7
```

The [table](source_data.csv) records all 432 cell-type values (`CT1`–`CT4`),
their 108 equal-weight means (`macro`) and the resulting bar heights
(`display`). The script verifies the table checksum, completeness,
cell-type means, scale and range before writing `figure_s7.png` (300 dpi),
`figure_s7.svg` and `figure_s7.pdf`. This is a redraw from the recorded
numbers. Font metrics and layout may differ from the submitted artwork.

| Panels | Quantity | Plotted value |
| --- | --- | --- |
| A–C | Precision, recall and F0.1 | CT mean × 100, in percent |
| D–F | MAE, MedAE and RMSE | CT mean of the conditional edge-weight error |

At each density (0.5%, 1%, 2%) we rank the 381,380 candidate edges per CT
by continuous-cycle RMS for Global selection or by absolute weight separately
at ZT 0, 4, 8, 12, 16 and 20 for ZT-resolved selection. We use the native
Fourier coefficients. ZT-resolved F0.1 combines the CT's mean precision and
mean recall across ZTs. Errors use target-wise L1-normalized absolute weights
on selected ground-truth hits. We then average each quantity equally across
CT1–CT4. The four CTs come from one simulation. S7 reports fixed densities
only and makes no full-ranking or resource comparisons.

At each density we compute the relative reduction in mean absolute error as
`100 × (1 − ClockVAE MAE / Direct ZT MAE)` using the two CT means. Across
the three densities, these reductions range from 23.5% to 57.8% for Global
selection and from 12.5% to 26.7% for ZT-resolved selection. Each fit can
recover a different set of true edges, so the errors describe weights on
that fit's recovered edges.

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
the original simulation inputs and the batch-corrected expression arrays
used for S7. We provide [checksums](checksums.json) to verify local copies. These
records do not supply the arrays or a download location.

1. For Simulation 1 the source matrix was cells by genes. We verified its
   20,000 row totals against the independent `rna_target_umi` metadata and
   checked the pooled totals. We retained all rows, used `log1p` of pooled
   counts plus Gaussian jitter (σ = 0.1, seed 2026) and rebuilt depth and
   batch correction on all 5,000 rows per CT before selecting centers.
2. [prepare.py](prepare.py) takes a folder with the eight `phase_inputs` files
   and a separate folder containing `<CT>/module_a/technical_corrected_expression.npy`
   and `<CT>/module_a/gene_names.npy`. We verify these files against
   the registered checksums. We read `z_hat_source` from the phase archive
   and exclude its counts and depth values. We check the IDs, neighbor membership, selected indices,
   phases and masks before using a prepared unit.
3. [fit.py](fit.py) is an explicit, single-CT, single-arm CUDA entry point.
   It rechecks the prepared files and skeleton before starting a new fit.
   Run it separately for each CT and arm only if the required inputs are
   available. It does not resume checkpoints. The public source table and the
   tutorial inputs cannot substitute for these files.

```sh
python reproduce/experiments/phase_input_ablation/prepare.py --inputs inputs/phase --corrected inputs/corrected --output results/s7_prepared
python reproduce/experiments/phase_input_ablation/fit.py --prepared results/s7_prepared --skeleton inputs/skeleton_integrated.npz --output results/s7_fits --ct CT1 --arm clockvae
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

The verifier checks 432 CT entries and all 108 displayed bars. If you also
have the original `phase_fixed_density.csv` and `phase_macro_fixed_density.csv`,
append `--tables` followed by their directory to check both file hashes and
compare each CT value and mean with the public table. Neither check runs
training or prediction.
