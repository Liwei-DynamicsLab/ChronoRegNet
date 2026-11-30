# Third-party software and resources

Our MIT license covers ChronoRegNet's first-party code and documentation. Upstream algorithms, reference data and their source code retain their own licenses.

| Resource | Upstream source | Use |
| --- | --- | --- |
| Tempo | [bauerbach95/tempo](https://github.com/bauerbach95/tempo) | Phase benchmark |
| Cyclum | [KChen-lab/Cyclum](https://github.com/KChen-lab/Cyclum) | Phase benchmark |
| CYCLOPS | [ranafi/CYCLOPS](https://github.com/ranafi/CYCLOPS) | Legacy Julia phase benchmark; source selection is recorded by the adapter |
| Dictys | [pinellolab/dictys](https://github.com/pinellolab/dictys) | Network benchmark |
| SCODE | [hmatsu1226/SCODE](https://github.com/hmatsu1226/SCODE) | Network benchmark |
| Other comparator methods | Their method-specific source and environment records | Network benchmark |
| Mouse liver RNA–ATAC | [GSE288579](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE288579) | Biological application |

The [phase method directories](../reproduce/benchmarks/phase_inference/methods) and [network method directories](../reproduce/benchmarks/grn_inference/methods) record source selection, compatibility changes and available environment evidence. Where a revision or a dependency remains unresolved, retain that gap before claiming a frozen rerun. Install each comparator in its declared environment. Attribution alone does not confer redistribution permission.

Genome assemblies, motif databases, TSS annotations and enrichment catalogs must be used under their respective terms. Obtain these resources from the registered upstream sources. We do not replace an upstream license with the repository's MIT license.
