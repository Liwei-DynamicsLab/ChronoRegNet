# Stage2 reproduction routes

Read the [Simulation 1 input provenance](README.md#simulation-1-inputs) before rendering or interpreting
the historical CircaGRN values in Figures 3 and S4.

| Route | Entry and inputs | Current boundary |
|---|---|---|
| Render selected comparison figures | `plotting/render_comparison.py` and bundled `plotting/input_snapshot/` | Reviewed code, dependencies and frozen source tables; no fitting or raw-edge evaluation |
| Install and inspect evaluation utilities | `evaluation/support/pyproject.toml` | Standard-library evaluation core; separate profiler under `profiling/` |
| Repeat full benchmark evaluation | `evaluation/` plus selected method predictions and ground truth | Requires matching local inputs and method-specific environments |
| Refit a compared method | Entry not included in this public candidate | Method source and environment release checks remain open; refitting is not available from this repository alone |

Start with [figure reproduction](plotting/README.md) for the historical
comparison. The seven input snapshots are sufficient to render all 20 selected
Global and ZT-resolved figure sets. This route preserves the selected results
and does not require retraining Dictys or the other methods.

The [evaluation support guide](evaluation/support/README.md) describes the installable core.
`evaluation/README.md` records how the complete versioned evaluation differs
from the core CLI. Do not substitute a different selection policy or metric
definition when reproducing the frozen comparison.

Large model inputs and predictions are listed in `data/manifest.json` and
method-specific data manifests. These external files are not distributed
with the repository. A complete refit requires additional inputs. Input
hashes identify the required versions; method runners must not read evaluation
truth.

Global networks are fitted to pooled cells separately within each CT. SCODE
is static: its six-ZT export repeats the same fitted network. These are part
of the frozen scientific definitions, not alternative directory labels.
