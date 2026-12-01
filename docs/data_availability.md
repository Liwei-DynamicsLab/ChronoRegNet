# Data availability

We use the published mouse liver paired single-nucleus RNA–ATAC dataset deposited as [GSE288579](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE288579). The original study identifies this accession in its [data availability statement](https://pmc.ncbi.nlm.nih.gov/articles/PMC12026578/). Follow the source dataset's terms and retain the sample metadata when preparing the wild-type cohort.

Our [reproduction data index](../reproduce/data/README.md) records the inputs, numerical outputs and checkpoints required by each experiment. Small example inputs and registered figure tables may be bundled with the repository. Large matrices, complete native method outputs and trained models require their own verified download entries; a listed file identity without a download location does not make that file available to a new user.

The selected manuscript describes three network simulations, a four-method phase benchmark, additional phase experiments and a mouse liver application. Each reproduction directory states its actual availability. Consult those records before starting a full rerun.

## Current asset availability

| Asset group | Verified preparation | Download status |
|---|---|---|
| Four frozen phase-benchmark cohorts (`phase-inputs.zip`) | Local extraction, registered identities and actual loaders passed for all four cohorts. Numerical input payloads are unchanged. | An actual authenticated download through our downloader passed size, SHA-256 and equality checks against the locally verified archive. Repository access is required. |
| Portable liver, modality and scaling training sources | Original-to-derived source identities, unchanged calculations/defaults, bounded execution checks and MIT licensing are recorded in each archive. | All three uploaded server identities and actual authenticated download roundtrips passed size/SHA-256 checks. Repository access is required. |
| Simulation input prerequisites | The archive and all ten extracted files passed size/SHA-256 checks. All three public R `--check-identities` entries independently verified those inputs by SHA-256 and MD5. Full RDS-object loading and scientific generation were not run. | A download entry has not been published. |
| Resource-scaling input prerequisites | The five transferred arrays and four retained companion files form the complete registered nine-input base set. All identities, read-only structural/axis checks and the expression finite-value scan passed. Scale-specific input generation, OT, training and resource measurement were not repeated. | A download entry has not been published. |
| Remaining large matrices, native outputs, weights and external references | Experiment registries identify required files and their available size/hash records. | Stable access and applicable redistribution terms still need to be completed for each asset. |

We keep unavailable URLs empty rather than providing a link that cannot supply the registered bytes. Preparing an archive or creating a release entry is not equivalent to publishing the archive. The [reproduction manifest](../reproduce/manifest.json) separates completed local checks from these access requirements. The small synthetic example remains runnable without these research assets; it does not replace them for manuscript reproduction.

Reference genomes, motif collections, TSS annotations and third-party algorithms retain their upstream licenses. We record the selected versions and checksums separately from the first-party software license. See [third-party notices](third_party_notices.md).
