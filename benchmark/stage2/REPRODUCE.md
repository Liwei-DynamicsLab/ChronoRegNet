# Stage2 reproduction routes

| Route | Entry and inputs | Execution location | Current boundary |
|---|---|---|---|
| Render selected comparison figures | `plotting/render_comparison.py` and bundled `plotting/input_snapshot/` | Device A | Reviewed code, dependencies and frozen source tables; no fitting or raw-edge evaluation |
| Install and inspect evaluation utilities | `runtime/pyproject.toml` | Device A for component checks | Standard-library evaluation core and optional process profiler |
| Repeat full benchmark evaluation | `evaluation/` plus selected method predictions and ground truth | Device B | Versioned orchestration and private data release still required |
| Refit a compared method | Entry not included in this public candidate | Device B under the execution map | Method source and environment release checks remain open; refitting is not available from this repository alone |

Start with [figure reproduction](plotting/README.md) for the published
comparison. The seven input snapshots are sufficient to render all 20 selected
Global and ZT-resolved figure sets. This route preserves the selected results
and does not require retraining Dictys or the other methods.

The [runtime guide](runtime/README.md) describes the installable core.
`evaluation/README.md` records how the complete versioned evaluation differs
from the core CLI. Do not substitute a different selection policy or metric
definition when reproducing the frozen comparison.

Large model inputs and predictions are listed in `data/manifest.json` and
method-specific data manifests. They are currently held in the private
submission archive. No public data URL or DOI has been assigned, and the
repository alone cannot yet reproduce a complete training campaign. Input
hashes identify the required versions; method runners must not read evaluation
truth.

Global networks are fitted to pooled cells separately within each CT. SCODE
is static: its six-ZT export repeats the same fitted network. These are part
of the frozen scientific definitions, not alternative directory labels.
