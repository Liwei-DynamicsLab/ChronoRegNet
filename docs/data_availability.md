# Data availability

We use the published mouse liver paired single-nucleus RNA–ATAC dataset deposited as [GSE288579](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE288579). The original study identifies this accession in its [data availability statement](https://pmc.ncbi.nlm.nih.gov/articles/PMC12026578/). Follow the source dataset's terms and retain the sample metadata when preparing the wild-type cohort.

We focus the GitHub repository on code, environments, small executable examples, figure source tables and necessary configurations. Our [reproduction data index](../reproduce/data/README.md) records inputs, numerical outputs and checkpoints separately. We do not schedule large raw-data or intermediate-data uploads as part of this code release. Public raw data are obtained from their original accessions; project-generated intermediates are described by generation scripts, parameters, seeds and checksums. Any additional external data delivery will be decided separately.

The selected manuscript describes three network simulations, a four-method phase benchmark, additional phase experiments and a mouse liver application. Each reproduction directory states its actual availability. Consult those records before starting a full rerun.

## Current asset availability

| Asset group | Verified preparation | Download status |
|---|---|---|
| Four frozen phase-benchmark cohorts (`phase-inputs.zip`) | Local extraction, registered identities and actual loaders passed for all four cohorts. Numerical input payloads are unchanged. | An actual authenticated download through our downloader passed size, SHA-256 and equality checks against the locally verified archive. Repository access is required. |
| Selected phase evaluation records | The 40-file bundle preserves 22 numerical CSVs and derives 18 portable metadata records. The actual evaluation passed 1,219 checks and reproduced eight CSVs byte-for-byte. | Uploaded and verified by an actual authenticated network download with matching size/SHA-256. |
| Portable liver, modality and scaling training sources | Original-to-derived source identities, unchanged calculations/defaults, bounded execution checks and MIT licensing are recorded in each archive. | All three uploaded server identities and actual authenticated download roundtrips passed size/SHA-256 checks. Repository access is required. |
| Four selected ClockVAE checkpoints | Only training-path metadata was derived; tensor storage is unchanged. Eight original/derived loads and four small real-input inference comparisons passed through the repaired loader and the new installed wheel. | Prepared and retained locally; no upload is scheduled. |
| Modality-ablation inputs | All 16 registered inputs passed local identity, extraction and actual campaign-consumer checks. | Prepared and retained locally; no upload is scheduled. |
| Simulation prerequisites | Ten inputs passed identity checks. Three metadata derivations retain scientific settings and canonical binding. Large RDS serialization strings were audited without loading the matrices; all three public R identity entries passed. Full scientific object checks and generation were not run. | Prepared and retained locally; no upload is scheduled. |
| Resource-scaling inputs | All nine registered base inputs passed identity, structural/axis and expression finite-value checks. Scale-specific generation, OT, training and measurement were not repeated. | Prepared and retained locally; no upload is scheduled. |
| Other raw data, generated matrices, native outputs and references | Registries retain scientific selections and available size/hash records. | Use upstream accessions and documented generation routes. Any necessary external distribution and its terms will be decided separately. |

We retain the five already published input/evaluation/source archives. An entry marked `local_prepared_not_scheduled_for_upload` is a local preparation record, not a promise of a download; its URL remains empty. A registered identity alone does not supply the bytes. The [reproduction manifest](../reproduce/manifest.json) separates local checks, available assets and remaining acquisition/generation guidance. The small example needs no private data, but does not replace manuscript-scale inputs for a full scientific rerun.

Reference genomes, motif collections, TSS annotations and third-party algorithms retain their upstream licenses. We record the selected versions and checksums separately from the first-party software license. See [third-party notices](third_party_notices.md).
