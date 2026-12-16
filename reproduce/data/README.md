# Input identities and availability

We use [assets.json](assets.json) to recognize existing archives. None of its entries is currently downloadable. The [data guide](../../docs/data_availability.md) links the upstream liver accession and simulation generator.

| Status | Archive identifiers | Use |
| --- | --- | --- |
| `withdrawn` | `phase-benchmark-inputs`, `phase-evaluation-records` | Frozen cohorts, splits and predictions for rescoring |
| `withdrawn` | `liver-training-source`, `modality-training-source`, `scaling-training-source` | Historical portable training code |
| `local_prepared_not_scheduled_for_upload` | `modality-inputs`, `resource-scaling-inputs`, `simulation-prerequisites`, `phase-clockvae-checkpoints` | Locally prepared inputs or checkpoints |

Historical transfer checks refer to the files at the time of verification. A tag source snapshot does not contain these bundles. The [1,000-cell software example](../../examples/tiny_multiome/README.md) requires none of them.

## Verify an existing copy

From the repository root, point `--output` at an **existing** archive. For example, if you already hold the phase input bundle, run the following command.

```sh
python reproduce/data/fetch.py phase-benchmark-inputs --output downloads/phase-inputs.zip --extract-to data/phase-inputs
```

We verify size and SHA-256 before extracting to a new directory. Omit `--extract-to` for verification alone. Missing withdrawn or local-only files stop the command before any network request. The multipart simulation archive also accepts all locally cached, registered parts.

[manifest.tsv](manifest.tsv) identifies ten individual Simulation 1 prerequisites. The empty URL fields and `local_only` status indicate that we do not distribute these files. To compare a directory of existing files with the frozen identities, run

```sh
python reproduce/data/verify.py simulation-work/inputs
```

A newly generated `baseline.rds` can differ from the registered object. Record its own identity and regenerate the matching downstream inputs. The [simulation guide](../simulation/README.md) distinguishes the original objects from portable metadata copies. Do not relabel a new input to force a match.
