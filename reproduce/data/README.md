# Reproduction data

We register input identity separately from code. `manifest.tsv` records the size and SHA-256 of the selected simulation inputs. Empty URL fields mean that a stable access location has not yet been assigned; they are not executable download instructions. Raw liver inputs, full benchmark matrices and model weights are not bundled in this Git repository.

Use `python reproduce/data/verify.py DATA_DIRECTORY` to check files against this manifest. Numerical figure source tables are supplied under `reproduce/figures/source_data/`. Access to source tables permits figure reconstruction but does not replace training inputs or checkpoints.

## Downloadable asset index

`assets.json` registers complete data bundles separately from the historical file index. The phase benchmark bundle contains the four frozen cohorts, fixed train/validation splits, comparator matrices and ClockVAE arrays. All 84 numerical/text input files retain their original bytes. Nine metadata files use portable paths; their original and distributed identities are recorded inside `asset_manifest.json`. Historical status fields in those manifests are provenance, not acceptance of a new run.

The index states whether each asset is available or still awaiting upload. Our downloader completed an actual authenticated download of the phase bundle; its 242,793,555 bytes and SHA-256 matched the registered and locally validated archive. This closes the phase bundle's download check. It does not make all research assets available. Do not construct a URL for a pending asset. An account with repository access can download private assets using a `GH_TOKEN` environment variable; keep that value outside scripts and configuration files. Credentials are sent only to the GitHub API and removed on redirects to another host.

We checked the extracted bundle with the actual phase-adapter configuration and native input loaders for all four cohorts. Registered file identities, loss-input contracts and fixed splits passed; generating truth remained masked from the training inputs. This was an input-consumption check without a model, optimizer or new preflight acceptance.

```sh
python reproduce/data/fetch.py phase-benchmark-inputs --output downloads/phase-inputs.zip --extract-to data/phase-benchmark
```

An existing archive at `--output` is verified without a network request, including when upload is still pending. Extraction requires a new destination, checks archive paths and size, and never overwrites an existing result directory. This input bundle does not include native method environments, trained comparator results or a new visual preflight decision. Those remain separate requirements in the phase benchmark guide.
