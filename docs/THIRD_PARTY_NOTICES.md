# Third-party software and resources

ChronoRegNet's benchmark compares independently developed methods. The repository's MIT license covers first-party code and accompanying documentation, not the upstream methods or reference resources. Their upstream source code is not included in this tracked release candidate. The metadata files linked below record the versions and license statements used during the local review; each upstream project retains its own terms.

| Method | Upstream | Recorded license information | Local record |
| --- | --- | --- | --- |
| Tempo | [bauerbach95/tempo](https://github.com/bauerbach95/tempo) | MIT; the reviewed local copy retained its license file | [third_party.json](../benchmarks/phase_inference/methods/tempo/third_party.json) |
| Cyclum | [KChen-lab/Cyclum](https://github.com/KChen-lab/Cyclum) | MIT; the reviewed local copy retained its license file | [third_party.json](../benchmarks/phase_inference/methods/cyclum/third_party.json) |
| SCODE | [hmatsu1226/SCODE](https://github.com/hmatsu1226/SCODE) | The reviewed upstream README declares MIT and credits Hirotaka Matsumoto (2016) | [upstream.json](../benchmarks/grn_inference/methods/scode/environment/upstream.json) |

Other method integrations and external reference catalogs must be assessed against their individual licenses before their source files or data are redistributed. In particular, the real-liver reference inputs are not released here, and their access status is recorded in the [data availability statement](DATA_AVAILABILITY.md). This notice records attribution and review status; it does not grant rights to third-party materials.
