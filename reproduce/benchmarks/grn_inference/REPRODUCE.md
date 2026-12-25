# Stage2 reproduction routes

For Figures 3 and S4, check the [limits of the archived CircaGRN scores](README.md#simulation-1-inputs) before comparing runs.

| Route | Entry and inputs | Current boundary |
|---|---|---|
| Render selected comparison figures | `plotting/render_comparison.py` and bundled `plotting/input_snapshot/` | Reviewed code, dependencies and frozen source tables; no fitting or raw-edge evaluation |
| Install and inspect evaluation utilities | `evaluation/support/pyproject.toml` | Standard-library evaluation core; separate profiler under `profiling/` |
| Repeat full benchmark evaluation | `evaluation/` plus selected method predictions and ground truth | Requires matching local inputs and method-specific environments |
| Refit a compared method | See the [method guides](methods/) | The repository lacks some original fitting scripts. Full refits also require external inputs and method-specific environments. |

To [render the 20 Global and ZT-resolved figure sets](plotting/README.md), use the six CSVs and color file in [the input snapshot](plotting/input_snapshot/README.md). This step requires no model fitting.

The [evaluation support guide](evaluation/support/README.md) describes the installable core.
The [evaluation guide](evaluation/README.md) records how the complete versioned evaluation differs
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
