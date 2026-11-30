# Synthetic observations and generating truth

We retain the selected R mechanism, technical RNA/ATAC observation models, validation and generating-truth exports. `R/` contains the numerical implementation and `mainline_generation.R` joins the modules. The selected configuration has 20,000 cells, 20,000 genes, 60,000 peaks, four cell types, seed 42 and 32 trajectories.

Copy this simulation directory into a new working directory, place the registered source files under its `inputs/` directory, and run `Rscript run_generation.R WORKING_DIRECTORY --check-only`. Registered hashes are required; paths in `generation_config.json` must resolve to the downloaded files. The production `--run` mode additionally requires the original visual preflight and a matching `control/generation_authorization.json`. It does not overwrite a prior result. The scientific acceptance gate is retained from the selected execution.

This generator starts from registered baseline and mapping objects; it does not generate those prerequisites from nothing. Their expected sizes and SHA-256 values are in `../data/manifest.tsv`. Public download locations are pending. `environment.yml` declares the direct R dependencies; an exact cross-platform dependency lock and a complete production run in this reorganized layout remain unverified.
