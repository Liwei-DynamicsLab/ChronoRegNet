# ChronoRegNet

ChronoRegNet combines ClockVAE phase inference from paired single-cell RNA and gene-activity measurements with CircaGRN inference of continuous circadian regulatory networks.

The public candidate is organized by scientific component and reproduction task, with one selected copy of each release file. Device names in the review records describe where historical work was executed and verified; they are not upload directories. Unreviewed `review_candidates/` trees and private provenance registers are excluded from the public file set.

**Release status:** this directory is a local code-release candidate, not an approved public repository. The author-selected real-liver analysis uses the target-aligned ClockVAE fit and its matched five-cell-type Stage2 results. The historical standardized-target liver fit is comparison evidence and must not be mixed with that selected chain. See [biological-validation selection](docs/BIOLOGICAL_VALIDATION_SELECTION.md).

| Directory | Contents | Current reproduction boundary |
| --- | --- | --- |
| [stage1](stage1/README.md) | ClockVAE model, inference and circular pooling package | Generic synthetic-data interface has passed a local isolated-wheel check; the selected liver training entry is separate. |
| [stage2](stage2/README.md) | CircaGRN engine, candidate-skeleton builder and shared runtime | Component checks passed on Device A; a clean Device B CUDA installation and full scientific reproduction remain open. |
| [benchmark/stage1](benchmark/stage1/README.md) | Phase-inference comparisons and selected figure evidence | Methods use separate environments; source-prior provenance and some portability checks remain open. |
| [benchmark/stage2](benchmark/stage2/README.md) | Network-inference comparisons, evaluation core and figure renderer | The selected frozen figures are distinct from a full six-method rerun. |
| [biological_validation](biological_validation/README.md) | Liver workflow and selected-source register | A portable end-to-end liver adapter and public data access remain open. |

The intended reproduction routes are figure regeneration from registered tables and model execution from registered inputs. Their requirements and limitations are described in the [reproducibility plan](docs/REPRODUCIBILITY_PLAN.md). Module READMEs describe dependencies and execution boundaries; complete installation instructions remain under verification and do not establish an end-to-end reproduction of the selected liver analysis.

Large input data, trained checkpoints, internal review evidence and manuscript working files are not part of this code repository. Public data access, code and third-party licensing, citation metadata and a clean clone-based end-to-end check must be resolved before public upload. No public repository upload has been performed.
