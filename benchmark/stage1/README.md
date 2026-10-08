# Stage1 benchmark

**Local release candidate; not ready for public upload.**

The browsing layout is organized by algorithm and scientific role, not by workstation. Execution placement remains governed by the project execution map.

| Directory | Purpose |
|---|---|
| `methods/` | Algorithm adapters or explicitly pending historical sources, selection records and environment status |
| `data/` | Shared data inventory; large data remain in the submission archive |
| `figures/` | Current comparison figures, source tables and evidence |
| `review_candidates/` | Previous frozen review copies; excluded from Git |

Stage1 common validation and evaluation modules remain at this directory root to preserve tested imports. `efficiency/` handles nested input cohorts and resource-aware summaries. No algorithm retraining was performed during organization.

The author-selected Figure S2g uses four independently refitted ClockVAE runs with sampled-ZT supervision; the other three methods retain their registered results. Its [three-panel figure and exact source table](figures/selected_input_scale/README.md) supersede the historical four-panel scale plot. The selected protocol and its comparability limits are stated in [the benchmark specification](BENCHMARK_SPEC.md).

`data/files.tsv` and `data/manifest.json` preserve an earlier submission-archive inventory. Their hashes and byte total do not describe every current file after the author-selected Cyclum refit and later code review. They are not the Git file list or a current integrity check; selected-version boundaries are recorded below and in `docs/reproduction_status.md`.

## Method audit status

Seven local regression scripts pass; all four registered environments pass dependency imports. These checks do not establish clean installation or benchmark scientific validity. Cyclum now uses the author-selected 500-epoch formal refit and its registered evaluation. Tempo prior use is confirmed; exact project phase values and orientation-weight provenance remain unresolved. See `priors/README.md` for the distinction between fitting priors, post-prediction orientation and evaluation truths. See each method README and `figures/RELEASE_STATUS.json`.

[Reproduction status](docs/reproduction_status.md) identifies the selected
version of each method, the separate official-method campaign and the remaining
public reproduction requirements.
