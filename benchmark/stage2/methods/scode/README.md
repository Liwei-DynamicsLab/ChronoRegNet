# SCODE

**Reviewed candidate; full dependency and installation acceptance remain open.**

The historical campaign fits one signed, time-invariant network per cell type using registered Stage1 posterior phases to order cells. It uses latent dimension 4, 100 iterations, 20 replicates, seed 2026 and a 0 h seam. The ensemble is the arithmetic mean of the native networks. The runner interprets `A[target, source]` as the weight from source to target.

The Global output is the static signed network. The six-ZT table repeats exactly the same weight in all six columns; it is not six independent fits or a time-varying SCODE model. Topology scores are absolute weights. All four archived cell-type outputs pass the corresponding hash, candidate-set and signed-weight checks.

The reviewed campaign candidate now rejects duplicate or empty candidate/native edges instead of silently collapsing duplicates in a set. Fourteen boundary and semantic tests pass. New campaigns bind all 12 cell/TF/target axes across four CTs; resume also verifies completed native and resource files. Legacy manifests are not retroactively assigned missing hashes. No scientific parameters or frozen results were changed.

- `code/`: input preparation, campaign, assembly, native R wrappers and tests.
- `configs/selection.json`: scientific scope and remaining review gates.
- `data/manifest.json`: references to shared inputs in the submission archive.
- `environment/upstream.json`: upstream source identity and license evidence.
- `files.tsv`: file roles, hashes and review status.
- `results/`: frozen outputs in the submission archive.

The R wrappers require the pinned [upstream SCODE source](https://github.com/hmatsu1226/SCODE/tree/d481cd807b9b44e8148d540cdac15cbcae159478). Its README declares Copyright (c) 2016 Hirotaka Matsumoto and MIT licensing. The inspected source is unchanged.

The registered shared RNA, Stage1 phases and cell axes are verified in the private submission archive; all four selected native results passed their size, hash and assembly-content checks. The archived resource profiler is not approved for new comparative measurement. A clean Device B method installation and redistribution checks remain open; candidate resume guards have passed local tests. Do not run the historical examples against accepted output directories. The candidate training code remains excluded from default Git staging.

Comparison figures and source tables are centralized under `../../figures/`.
