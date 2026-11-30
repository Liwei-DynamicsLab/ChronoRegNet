# CellOracle

**Reviewed candidate; dependency closure and clean installation remain open.** Formal execution requires the registered method environment. Copying these sources does not authorize a new campaign.

The registered comparison uses CellOracle 0.20.0 with bagged ridge regression, alpha 10, 20 bags, seed 2026, 50 requested PCA components and balanced KNN with fraction 0.025. Each CT has six independently fitted ZT networks and one separately fitted pooled network. Global means pooled within a CT, not merged across CTs.

Native output retains signed mean coefficients, absolute scores and `was_fitted`. Candidate edges omitted by fitting are zero-filled; this is not evidence that those edges were fitted. The six-ZT topology score is the RMS of the signed weights. Assembly now checks all 28 task identities, registered parameters, cell-axis labels and native file hashes. The native adapter rejects non-finite fitted coefficients and duplicate AnnData axes.

- `code/`: native adapter, campaign, assembly and contract tests.
- `configs/selection.json`: exact scope and review status.
- `data/manifest.json`: shared input references; no duplicated large data in Git.
- `environment/`: dependency review status.
- `results/`: frozen outputs in the submission archive.

Ten boundary tests and the archived eight-table contract pass. All 28 selected native CSV files were subsequently consolidated into the submission archive and checked against registered sizes, hashes and assembly content. The shared RNA input is verified in the private submission archive. The retrieved native source is not yet tied to a contemporaneous source hash. The campaign requires `runners.profile_command`; assembly requires `circagrn_benchmark`, both supplied by `../../evaluation/support/`. Portability, a clean method installation and redistribution checks remain open. Candidate training sources remain excluded from default Git staging until those gates are closed.

Comparison figures and source tables are centralized under `../../figures/`.
