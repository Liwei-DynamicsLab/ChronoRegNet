# Synthetic observations and generating truth

We retain the selected R mechanism, technical RNA/ATAC observation models, validation and generating-truth exports. `mainline_generation.R` joins nine shared modules in `waveforms/generator/R/` with the original Simulation1 dynamics in `R/periodic_edge_dynamics.R`. Simulation2 and Simulation3 use their distinct waveform dynamics; these implementations are not interchangeable. The selected configuration has 20,000 cells, 20,000 genes, 60,000 peaks, four cell types, seed 42 and 32 trajectories.

Keep the source in this repository and create a separate working directory. Copy this directory's `generation_config.json` into that working directory, then place the ten registered input files under `inputs/`. Preserve their filenames and identities. Simulation2 and Simulation3 can share the same input directory:

```text
simulation-work/
  generation_config.json
  inputs/
    baseline.rds
    canonical_dataset.rds
    historical_records.rds
    ct_equilibrium.rds
    grn_candidate_aligned.csv
    peak_gene_map.mtx
    top20_candidates.csv
    generation_manifest.json
    baseline_manifest.json
    candidate_export.log
  simulation2/generation_config.json
  simulation3/generation_config.json
```

Copy the latter two configurations from their matching repository directories. From the repository root, first check source loading, configuration and every input's size, SHA-256 and MD5:

```bash
Rscript reproduce/simulation/run_generation.R simulation-work --check-identities
Rscript reproduce/simulation/waveforms/run_generation.R simulation-work/simulation2 --check-identities
Rscript reproduce/simulation/waveforms/run_generation.R simulation-work/simulation3 --check-identities
```

This bounded-memory check streams file hashes without deserializing the large R objects. It writes `preflight/source_identity/numeric_report.json`; `SOURCE_IDENTITY_CHECK_PASS` does not certify the internal matrix axes or permit generation. Hashing still reads every input byte.

The separate `--check-only` mode loads the complete baseline, canonical and other R objects and checks their scientific contracts. It can require substantially more memory than the 14.59 GB input files. Run it only in an environment sized for the full objects, then complete the required visual preflight. The production `--run` mode additionally requires a matching `control/generation_authorization.json`. Neither check overwrites its previous record, and generation cannot overwrite a prior result.

This generator starts from registered baseline and mapping objects; it does not generate those prerequisites from nothing. Their expected sizes and SHA-256 values are in `../data/manifest.tsv`. Public download locations are pending. `environment.yml` declares the direct R dependencies; an exact cross-platform dependency lock and a complete production run in this reorganized layout remain unverified.

For small source-level tests, run `Rscript reproduce/simulation/tests/test_entrypoints.R`. The waveform tests and original harmonic-generator contract tests are described in [waveforms/README.md](waveforms/README.md). These tests do not generate a scientific dataset.
