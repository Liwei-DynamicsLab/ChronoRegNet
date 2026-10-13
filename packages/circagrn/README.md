# Stage2 engine

This directory contains the selected source package for continuous GRN
inference. It is a release candidate, not a replacement for the frozen paper
execution snapshots.

Production Stage2 training, bootstrap and evaluation require a suitable
compute environment. CPU unit fixtures were run locally; no formal model campaign
was launched by this review. Historical input paths in module docstrings are nonportable.

Install the [shared execution support](../execution_support/README.md)
(`chronoregnet-runtime`) together with this package (`chronoregnet-stage2`).
Python dependencies are declared in their
`pyproject.toml` files. Do not copy an installed environment into Git. Retain the
resolved dependency list and `pip check` output. CPU installation does not verify
CUDA compatibility. The prior Stage2 source audit recorded 74 passing tests,
an isolated CPU installation, and a CUDA fixture in an existing
environment. Clean CUDA installation remains unverified following denial
of access to the new isolated Python executable. Those historical checks are
distinct from validation of this packaging layout. External resource rights,
fully resolved dependency locks and scientific acceptance remain release gates;
first-party code uses the repository's [MIT license](../../LICENSE).

Installed commands are `chronoregnet-stage2-check`, `chronoregnet-stage2`,
`chronoregnet-bootstrap`, `chronoregnet-export` and `chronoregnet-recover`;
each provides `--help`.
`chronoregnet-export` reads skeleton name axes without pickle by default. For
historical object arrays, `--trusted-legacy-object-arrays` explicitly enables
pickle loading. Use this option only for files from a trusted source. The export
records input SHA-256 values and the loading mode; matching hashes establish
byte identity but do not prove that the source is trustworthy.
Other registered legacy arrays and checkpoint recovery may still use Python
object loading. Run those paths only on trusted, hash-verified files; do not
run the engine on untrusted inputs or checkpoints.
Use the canonical runner for inference. The optional [../skeleton](../skeleton/README.md) package
requires FIMO and bedtools for motif scanning under WSL.

The canonical preflight and runner require `--cell_ids` and `--transfer_manifest`
alongside expression, gene names, phase, concentration, cell type, pre-jitter
log library size and the skeleton. Optional batch, condition and filtering arrays
must also be registered. The passed Stage1 transfer manifest records file names,
byte sizes and SHA-256 hashes. Its directory must contain the registered
`knn_neighbor_idx.npy` on the source-cell ID axis.

Each unit retains `cell_ids.npy` and `pool_members.npy`. Module A and Module B
check the same axis. Missing historical IDs are not reconstructed from row
numbers. A manifest validates registered bytes, not its producer's scientific
correctness. Low-level fitting functions do not certify a full Stage1 handoff.

Process locks serialize cooperating writers for the runner, Module A, Module B,
bootstrap and export. Operating-system ownership, rather than PID age, determines
whether a lock is held. The sibling lock file remains after release; do not
delete a live lock. Shared-filesystem locking and external child processes are
not certified by local-process tests.

Requests rejected before execution do not rewrite accepted outputs. Exceptions
after a stage starts create a separate `failures` visual evidence bundle with
recorded numeric values and a FAIL decision. Visual QA remains pending attended
inspection. Abrupt termination cannot execute a Python handler: retain the logs
and finalize interruption evidence before resuming. Pass the actual
run's Module B directory to `chronoregnet-recover --module-b-dir`. The command
preserves logs, configuration and the latest checkpoint and renders operational
failure evidence without advancing the scientific stage. Inspect the generated
PNG/SVG and source data. An attended `visualization/attended_review.json` in that
evidence directory must contain `review_status: "PASS"`, `png_sha256` matching the
reviewed PNG and `resume_allowed: true` before an interrupted fit can resume.
The attempt's FAIL decision is retained. Never add this review without inspecting
the evidence. If there is no checkpoint, preserve partial records and start a new
run. Locks do not certify a scientific stage transition.

`test_review_contracts.py` checks input validation, source-file preservation,
checkpoint identity, deterministic CPU resume, named export axes and propagation
of phase concentration to a mocked bootstrap fitter. It does not validate a full
bootstrap analysis or biological claims.

`test_release_contracts.py` checks primary-fit configuration propagation, resume
identity, undefined phase handling, tied ranks, scale-aware drift diagnostics,
parameter parity against the prior candidate, and two complete CPU bootstrap
fixture refits. The historical parameter-parity test requires an internal
snapshot and explicitly skips when it is absent from a public checkout. The
remaining tests do not require that snapshot. CPU fixtures do not establish
biological bootstrap validity.

Bootstrap refits require the primary run's `module_b/config.json` (or an explicit
`--fit_config` path). All fitting parameters and the requested epoch must match;
only resampling and replicate seeds change. Existing bootstrap outputs require
`--resume` with unchanged input and code hashes. Block labels are supplied by the
caller. `--block_cell_ids` must match the unit axis. At least two blocks are
required, and no source cell may occur in pools belonging to different blocks.
This excludes shared-cell dependence; it does not establish independent
biological replicates. Do not repartition real cells just to pass this check.

The audited historical synthetic K=30 input has one connected source-sharing
component per cell type. Its complete cell axis cannot supply two disjoint
blocks under this contract. This bootstrap entry point is therefore inapplicable
to that input without a separately specified and validated resampling design.
The historical equal-weight pooled phase package also lacks the new registered
concentration/neighbor contract; do not silently reinterpret it as a new handoff.

Zero-amplitude replicates have undefined peak phase and are excluded from phase
concentration summaries. Edges with no defined phase receive NaN and an explicit
zero count. Stability diagnostics account for the TF standardization scale and
distinguish sampled bounds from a conservative bound valid for every phase.

Keep this candidate separate from the liver execution snapshot: the snapshots
have different policies for unsupported optimal-transport source cells. Do not
substitute one for the other when reproducing published results.
