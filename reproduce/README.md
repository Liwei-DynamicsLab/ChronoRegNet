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
| `liver/` | Selected 99-seed-gene input preparation and fit, inference, posterior pooling, all-gene/Stage2 preparation, five-cell-type GRN execution, TF/target exports and frozen-pathway ORA |
| `data/` | Large-input inventory, asset fetch/extraction tools and checksum verification |
| `figures/` | Recorded quantitative source tables, plotting inputs, figure collections and renderers |

Install the core package from the repository root. Each native comparator and the R generator uses its own documented environment. Figures can be rendered from the supplied numerical tables without refitting a model. Our GitHub release prioritizes code, environments, small examples, figure tables and configurations. We use original accessions for public raw data and record scripts, parameters, seeds and hashes for generated intermediates. Large local archives are retained, with no upload scheduled; any necessary external delivery will be decided separately.

The selected manuscript contains Figures 1–4 and Supporting Figures S1–S9. Dataset identifiers and scope must remain explicit: the added simulations have five available Global methods and six ZT-resolved methods. We retain missingness rather than constructing Dictys Global substitutes. Final resource panels include 18 manually acquired supplements measured on the same benchmark host using the same methods. Their summary values match the selected plotting inputs. Separate raw sampling logs and individual baseline/timestamp records have not been located in the reviewed archives; the [resource provenance](figures/source_data/manuscript_resources/README.md) retains that limitation without treating manual measurements as a lower-quality category.

## What we have checked

The migrated phase-evaluation command passed 1,219 checks and regenerated eight registered CSVs byte-for-byte. Source and fixed-input checks also passed for the native phase adapters and low-concentration comparison; recalculation covered 40 low-concentration summaries and 18 modality-ablation design rows representing 15 unique fits. These checks establish the stated migration equivalence without repeating the formal fits.

The liver entries now cover the full execution order. Real-input checks, ten contract tests, 15 numerical-kernel comparisons, 20,753-cell CPU inference, accepted-input KNN/pooled-latent replay, target-set reconstruction and 439,620-row ORA recalculation passed within their documented scopes. The diagnostic CPU predictions changed one neighbour in 44 cells; they have not replaced the accepted inputs. Complete raw-input rebuilding, full pooled-expression replay and five new long GRN fits remain unexecuted through the migrated entries.

CPU installation and small end-to-end execution, bounded CUDA execution, external motif-adapter execution and a small bootstrap run passed. The new wheel contains the checkpoint-loader repair: its 54 package files matched the source, four original/portable model pairs passed real-input inference comparisons, and its installed test suite passed 136 tests plus 108 subchecks with one skip. The earlier Conda archive passed its own installation and example checks, but predates this repair; its original Windows build wrapper retained exit 1. These are software checks, not certification of the entire research workflow. See the [reproduction scope](../docs/reproducibility.md) and [machine-readable manifest](manifest.json).

We retain the five already published archives: phase inputs, selected phase-evaluation records and three training-source packages. All passed actual authenticated size/SHA-256 download checks. Four larger archive groups—phase checkpoints, modality inputs, scaling inputs and simulation prerequisites—passed their local preparation checks and are not scheduled for upload. The full nine-file scaling base passed read-only structural checks. Simulation preparation included a serialized-string audit without loading the large matrices, three metadata derivations and successful identity checks through all three public R entries. Full large-object checks and formal generation remain unexecuted. These checks do not certify a new scientific run. Follow each experiment's required-input and generation instructions; importing modules starts no training or generation.
