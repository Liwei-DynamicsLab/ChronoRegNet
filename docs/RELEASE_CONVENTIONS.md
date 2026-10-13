# Release conventions

## Scope and review order

Review root and shared contracts, ClockVAE, candidate-skeleton construction, CircaGRN, phase inference benchmarking, GRN inference benchmarking, biological validation, then manuscript figures. Review records must distinguish full content inspection, metadata checks, tests, scientific reconciliation, and clean-environment reproduction. A missing dependency or skipped test remains visible.

## Version and naming rules

Select code by the source and configuration that generated a specific result, not by the newest file date. Synthetic and real-liver runs may require different verified configurations. Preserve immutable evidence and historical hashes. Record every public-candidate change with its original source, before/after SHA-256, reason, and validation.

Use short descriptive `snake_case` names for Python files, configuration files, and derived tables; retain ecosystem conventions such as `README.md` and `LICENSE`. Use figure identifiers such as `figure_2` and `figure_s1` only after panel identity is confirmed. These are project conventions, not a claim that a journal or GitHub mandates a universal filename scheme. Do not rename files until imports, commands, figure manifests, and documentation links can be updated together.

## Scientific contracts

- Preserve the existing colors in `packages/clockvae/src/chronoregnet_stage1/config.py`. The cross-language palette must match them. Continuous circadian phase is cyclic, with identical colors at 0 and 24 h; the six discrete ZT colors remain fixed.
- The current GRN benchmark order is CircaGRN, CellOracle, Dictys, GENIE3, LINGER, SCODE. Subsets retain that order. Geneformer and scFoundation are excluded from the current comparison. The frozen [method order](../benchmarks/grn_inference/plotting/method_order.json) is the machine-readable authority; older eight-method prose is historical.
- Missing results remain missing in source data, ranks, normalization, and statistics. Display sentinels are annotations, not zero-valued observations. Global and ZT-resolved results must remain distinct; never synthesize Global results from ZT outputs.
- Each formal stage retains editable SVG, publication PDF, 300-dpi white-background PNG, exact plotted data, a figure manifest, visual QA, and a recorded decision. Numeric or automated PASS does not replace actual figure inspection.
- Keep biological sample time separate from predicted cell phase. Sampling ZT is not cell-level phase ground truth in the real-liver cohort.

## Execution and storage

The private candidate is organized as `packages/` for installable components, `benchmarks/` for method comparisons, `analyses/` for biological validation, and `docs/` for cross-cutting guidance. Stage1 and Stage2 remain the scientific workflow order. An internal relocation record maps the original private snapshot to this layout without changing historical run identities. Do not create host-specific copies of release files. Select one reviewed version for each public path and retain its source identity and hash in the internal release record. Unreviewed `review_candidates/` and private provenance registers remain outside the public file set.

Stage1, skeleton construction, Stage2 and benchmark execution retain their registered software and hardware requirements. Motif scanning requires FIMO and bedtools; model training may require CUDA. Public commands should use repository-relative paths or explicit user-supplied paths. Temporary execution and transfer locations are not release deliverables.

Installed-package snapshots describe observed environments; they are not automatically installation locks. Do not combine the independent benchmark environments into one environment. Resolve duplicate package metadata against the actual runtime before producing a tested lock.

## Public distribution

Keep model source, necessary configurations, tested dependency specifications, concise documentation, meaningful tests, and permitted small examples. Exclude credentials, local environments, caches, internal operator logs, and unreviewed candidates. The `.gitignore` excludes internal review directories; it neither audits secrets nor controls web-based file selection. The selected snapshot was uploaded to a private GitHub repository; public release remains on hold.

The authors selected MIT for first-party code and accompanying documentation; do not infer that this covers third-party code, reference data, or figures derived from restricted inputs. Do not guess an author list, DOI, accession, or download URL. Preserve third-party licenses and provenance. Installation instructions, attribution, examples, input/output contracts, and a clean reproduction test must be complete before approving public upload.
