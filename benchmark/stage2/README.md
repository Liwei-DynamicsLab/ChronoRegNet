# Stage2 benchmark

**Local release candidate; not ready for public upload.**

The browsing layout is organized by algorithm and scientific role, not by workstation. Execution placement remains governed by the project execution map.

| Directory | Purpose |
|---|---|
| `methods/` | Algorithm adapters or explicitly pending historical sources, selection records and environment status |
| `data/` | Shared data inventory; large data remain in the submission archive |
| `figures/` | Current comparison figures, source tables and evidence |
| `review_candidates/` | Previous frozen review copies; excluded from Git |

`figures/global/` and `figures/zt_resolved/` separate pooled and time-resolved comparisons. `plotting/review_pending/` preserves the exact historical plot dependencies and is excluded from Git until reviewed.

Current reviewed plotting entry: `plotting/render_comparison.py`; shared evaluator package: `runtime/`. The 20 multi-method comparison figure sets remain selected. No `dictys_pr_by_ct.png` is generated or required. The existing per-CT PR PDF/SVG are historical evidence, not part of the selected multi-method figure set. See `plotting/README.md` and `evaluation/README.md` for reproduction boundaries.

Two unregistered `*_01.png` alternate rasters remain in the local archive but are excluded from the public file set; the named selected figures remain included.

`figures/PUBLIC_FIGURE_INDEX.tsv` records the actual figure files, source tables and SHA-256 values. The two Global PDF files use the registered original layout; separate manuscript layout derivatives remain in the submission archive. The resource panel retains its provisional measurement label, and the excluded Dictys PNG is not a published result.

See [REPRODUCE.md](REPRODUCE.md) to choose between frozen-table figure rendering,
core utility checks and a complete Device B benchmark campaign. The first two
routes do not retrain methods or alter the accepted results.
