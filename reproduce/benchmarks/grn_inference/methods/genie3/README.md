# GENIE3

**Reviewed local candidate; not a portable, publication-approved release.**

`code/` contains the campaign controller, RNA export, native R runner, preflight, assembly and assembly tests. All six files were read in this review batch. The recovered R runner matches the registered historical preflight and the file retrieved from the execution archive. The assembly candidate now checks all 28 task identities and native-output hashes before creating an output directory; nine boundary tests pass.

The historical design is four cell types, each with six independently fitted ZT networks and one independently fitted pooled network. ZT importance is summarized by RMS. GENIE3 importance is non-negative and is not a signed regulatory coefficient. No frozen predictions or scientific parameters were changed.

- `configs/selection.json`: selected experiment and review boundaries.
- `data/manifest.json`: input references; method-specific dependency closure remains open.
- `environment/`: historical environment evidence, not clean-install certification.
- `results/`: immutable selected output in the submission archive.

All 28 selected native-output files were subsequently consolidated into the submission archive and checked against their registered sizes, hashes and assembly content. The registered shared RNA and cell axes are present in the private submission archive; see `data/manifest.json` and `../../data/shared/method_inputs.json`. Historical path examples target a machine-local checkout and must not be run against accepted output directories. The source folder remains excluded from default Git staging until portability, preflight integration, clean installation and redistribution checks are complete.

Comparison figures and source tables are centralized under `../../figures/`.
