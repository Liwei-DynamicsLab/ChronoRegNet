# Reproducing the study

We separate manuscript experiments from the installable ChronoRegNet software. The code under this directory defines the specific datasets, comparison protocols and biological application used by the study.

| Directory | Contents |
|---|---|
| `simulation/` | Main periodic generator, shared waveform generator for Simulations 2 and 3, registered configurations and numerical contract tests |
| `benchmarks/phase_inference/` | ClockVAE, native Tempo, native Cyclum and legacy Julia CYCLOPS adapters, environments, source registry, ZT calibration and bootstrap evaluation |
| `benchmarks/grn_inference/` | Six method adapters, common evaluation, process profiling and frozen-table plotting |
| `experiments/modality_ablation/` | Three modality configurations, two omission rates, three initialization seeds and fixed train/validation split |
| `experiments/sample_zt_comparison/` | Molecular versus collection-time phase estimates over ten biological concentrations |
| `experiments/resource_scaling/` | Registered cell/gene-size scaling design and measured resource results |
| `liver/` | Selected 99-seed-gene liver fit, target-aligned reconstruction adapter, immutable source/input identities and TF-activity export |
| `data/` | Large-input inventory and checksum verifier |
| `figures/` | Recorded quantitative source tables, plotting inputs, figure collections and renderers |

Install the core package from the repository root. Each native comparator and the R generator uses its own documented environment. Figures can be rendered from the supplied numerical tables without refitting a model. Large matrices, native method resources and frozen training snapshots require the registered external assets; locations that have not been published remain explicitly pending.

The selected manuscript contains Figures 1–4 and Supporting Figures S1–S9. Dataset identifiers and scope must remain explicit: the added simulations have five available Global methods and six ZT-resolved methods. We retain missingness rather than constructing Dictys Global substitutes. Some final resource panels use author-reported remeasurements; their provenance differs from the earlier native resource exports.

Repository migration changes paths and package imports. Syntax, numerical utility tests and limited rendering checks do not certify an entire research rerun. The immutable-source routes and the maintained-package routes have distinct purposes; see each experiment's README before starting a fit. No training or generation starts simply by importing these modules.
