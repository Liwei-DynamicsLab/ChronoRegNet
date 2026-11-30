# Reproduction data

We register input identity separately from code. `manifest.tsv` records the size and SHA-256 of the selected simulation inputs. Empty URL fields mean that a stable access location has not yet been assigned; they are not executable download instructions. Raw liver inputs, full benchmark matrices and model weights are not bundled in this Git repository.

Use `python reproduce/data/verify.py DATA_DIRECTORY` to check files against this manifest. Numerical figure source tables are supplied under `reproduce/figures/source_data/`. Access to source tables permits figure reconstruction but does not replace training inputs or checkpoints.
