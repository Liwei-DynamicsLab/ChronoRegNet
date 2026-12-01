# Reproduction data

We register input identity separately from code. `manifest.tsv` records the size and SHA-256 of the selected simulation inputs. Empty URL fields are not download instructions. Our code-focused release includes environments, small examples, figure tables and necessary configurations. Public raw data use upstream accessions and acquisition instructions; generated intermediates use scripts, parameters, seeds and checksums. Large local archives are retained with no upload scheduled. Any additional external delivery will be decided separately.

Use `python reproduce/data/verify.py DATA_DIRECTORY` to check files against this manifest. Numerical figure source tables are supplied under `reproduce/figures/source_data/`. Access to source tables permits figure reconstruction but does not replace training inputs or checkpoints.

## Choose assets for your task

| Task | Required material |
|---|---|
| Redraw a recorded figure | Its source table, rendering script and plotting environment; no model refit is needed. |
| Recalculate a score | The selected predictions or networks, evaluation inputs and identity records. Trained weights are not needed when scoring fixed outputs. |
| Infer from a selected model | Its registered checkpoint, aligned inputs and compatible inference code. |
| Repeat training | The registered training inputs, fixed splits, source distribution and declared environment. Historical weights are optional. |
| Generate a new simulation or scale-specific cohort | The generator's registered prerequisites and environment; a figure table is not a substitute. |

Each workflow states its minimum inputs. We keep result replay, checkpoint inference and new fitting separate so that a small evaluation does not require every historical run directory.

## Downloadable asset index

`assets.json` registers complete data bundles separately from the historical file index. The phase benchmark bundle contains the four frozen cohorts, fixed train/validation splits, comparator matrices and ClockVAE arrays. All 84 numerical/text input files retain their original bytes. Nine metadata files use portable paths; their original and distributed identities are recorded inside `asset_manifest.json`. Historical status fields in those manifests are provenance, not acceptance of a new run.

The index distinguishes available assets from `local_prepared_not_scheduled_for_upload` records. We retain the already published phase inputs, phase evaluation records and three training-source packages; all passed actual authenticated download checks. The phase bundle's 242,793,555 bytes and SHA-256 matched its locally validated archive. This does not make every research asset downloadable. Do not construct a URL for a local-only record. An account with repository access can download available private assets using a `GH_TOKEN` environment variable; keep that value outside scripts and configuration files. Credentials are sent only to the GitHub API and removed on redirects to another host.

We checked the extracted bundle with the actual phase-adapter configuration and native input loaders for all four cohorts. Registered file identities, loss-input contracts and fixed splits passed; generating truth remained masked from the training inputs. This was an input-consumption check without a model, optimizer or new preflight acceptance.

```sh
python reproduce/data/fetch.py phase-benchmark-inputs --output downloads/phase-inputs.zip --extract-to data/phase-benchmark
```

An existing archive at `--output` is verified without a network request, including for local-only records. Extraction requires a new destination, checks archive paths and size, and never overwrites an existing result directory. This input bundle does not include native method environments, trained comparator results or a new visual preflight decision. Those remain separate requirements in the phase benchmark guide.

## Modality and resource-scaling inputs

The `modality-inputs` and `resource-scaling-inputs` ZIPs passed local identity, extraction and bounded input-consumption checks. They are retained locally and are not scheduled for upload. Check their `url`, `access_status` and validation fields in [assets.json](assets.json). For these local-only entries, the following commands require the exact registered ZIP to have been separately provided and already be present at `--output`; they do not offer a remote download. Input preparation and generation instructions remain part of the corresponding workflow.

```sh
python reproduce/data/fetch.py modality-inputs --output downloads/modality-inputs.zip --extract-to data/modality-ablation
python reproduce/data/fetch.py resource-scaling-inputs --output downloads/resource-scaling-inputs.zip --extract-to data/resource-scaling
```

The modality archive creates `data/modality-ablation/inputs/` with 16 unchanged registered input files. The resource-scaling archive places its nine base-input files directly in `data/resource-scaling/`. Follow the [modality campaign](../experiments/modality_ablation/README.md) or [resource-scaling campaign](../experiments/resource_scaling/README.md) for preparation and training. Their accepted measurements and scientific parameters are unchanged.

## Multipart downloads and disk space

An asset with a `parts` list is handled automatically: the downloader verifies every part, joins them in registered order, then verifies the complete archive's size and SHA-256 before extraction. Completed verified parts are reused from `.<archive filename>.parts` beside `--output`. A failed partial part is discarded; this is part caching, not byte-range resumption. Keep the cache while retrying a multipart download.

Reserve at least `bytes + unpacked_bytes` on the relevant filesystems for a single archive. Multipart delivery also retains one archive's worth of verified parts, so reserve at least `2 × bytes + unpacked_bytes`, plus working space. These sizes are recorded in the asset index. Extraction uses a temporary directory beside the requested destination and renames it after validation; that destination must not already exist. Supplying an already complete ZIP skips downloading and part assembly but still verifies its full identity.
