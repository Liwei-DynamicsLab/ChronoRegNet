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

Install the core package from the repository root. Each native comparator and the R generator uses its own documented environment. Figures can be rendered from the supplied numerical tables without refitting a model. Large matrices, native method resources and frozen training snapshots require the registered external assets; locations that have not been published remain explicitly pending.

The selected manuscript contains Figures 1–4 and Supporting Figures S1–S9. Dataset identifiers and scope must remain explicit: the added simulations have five available Global methods and six ZT-resolved methods. We retain missingness rather than constructing Dictys Global substitutes. Final resource panels include 18 manually acquired supplements measured on the same benchmark host using the same methods. Their summary values match the selected plotting inputs. Separate raw sampling logs and individual baseline/timestamp records have not been located in the reviewed archives; the [resource provenance](figures/source_data/manuscript_resources/README.md) retains that limitation without treating manual measurements as a lower-quality category.

## What we have checked

The migrated phase-evaluation command passed 1,219 checks and regenerated eight registered CSVs byte-for-byte. Source and fixed-input checks also passed for the native phase adapters and low-concentration comparison; recalculation covered 40 low-concentration summaries and 18 modality-ablation design rows representing 15 unique fits. These checks establish the stated migration equivalence without repeating the formal fits.

The liver entries now cover the full execution order. Real-input checks, nine contract tests, 15 numerical-kernel comparisons, 20,753-cell CPU inference, accepted-input KNN/pooled-latent replay, target-set reconstruction and 439,620-row ORA recalculation passed within their documented scopes. The diagnostic CPU predictions changed one neighbour in 44 cells; they have not replaced the accepted inputs. Complete raw-input rebuilding, full pooled-expression replay and five new long GRN fits remain unexecuted through the migrated entries.

CPU installation and small end-to-end execution, bounded CUDA execution, external motif-adapter execution and a small bootstrap run passed. The constructed Conda archive also passed independent installation and the complete small example; the original Windows build-wrapper limitation is documented separately. These are software checks, not a certification of the entire research workflow. See the [reproduction scope](../docs/reproducibility.md) and [machine-readable manifest](manifest.json) for the completed checks and remaining gates.

The phase-input archive and all three portable training-source archives passed actual authenticated download roundtrips with matching size/SHA-256 identities. Both prerequisite transfers passed archive, member and extracted-file identity checks: ten simulation files and five resource-scaling arrays. The four retained scaling companion files were also assembled, and all nine registered base-input identities and read-only structural checks passed; scale-specific generation, OT, training and measurement were not repeated. Download entries for these inputs have not been published. Other external assets remain listed with their actual availability. The three public R --check-identities entries verified all ten simulation inputs by SHA-256 and MD5; no RDS object was deserialized. These delivery and bounded input checks do not certify complete scientific generation. The registered-source routes and maintained-package routes have distinct purposes, so follow each experiment's README before starting a fit. No training or generation starts simply by importing these modules.
