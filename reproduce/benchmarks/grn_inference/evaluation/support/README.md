# Benchmark runtime

This package supplies the reviewed Scheme2 readers, metrics and CLI, plus
`runners.profile_command` used by method drivers. The evaluation core uses only
the Python standard library; process profiling has an optional `psutil` extra.
It preserves the accepted evaluator's valid-input formulas. Input guards reject
non-binary labels before integer conversion and missing requested CT, scenario
or seed labels instead of silently accepting an unbound universe.

The legacy adapter, aggregation and rendering CLIs from the historical 0.2.0
package are deliberately not advertised here. Their modules are not part of
this selected runtime. Figure scripts and the versioned evaluation drivers
remain separate from this package.

Formal Stage2 execution requires the registered compute environment. The
local checks cover small synthetic unit fixtures and frozen results. Do not
replace an environment used by a frozen historical run with this candidate.

The profiler extra requires psutil. GPU memory requires nvidia-smi and is
attributed only to matching process IDs. Missing measurements are null.
Sampled peaks are lower bounds on between-sample maxima; the target process
must wait for its workers. CPU percent uses one logical CPU as 100%.
Historical resource measurements are not corrected by installing this code.

## Local installation check

The historical local component check used Python 3.11. From the repository root,
the following commands describe an isolated installation check:

```text
python -m venv reproduce/benchmarks/grn_inference/evaluation/support/.venv
& 'reproduce/benchmarks/grn_inference/evaluation/support/.venv/Scripts/python.exe' -m pip install reproduce/benchmarks/grn_inference/evaluation/support
& 'reproduce/benchmarks/grn_inference/evaluation/support/.venv/Scripts/python.exe' -m pip check
& 'reproduce/benchmarks/grn_inference/evaluation/support/.venv/Scripts/python.exe' -m circagrn_benchmark.scheme2_cli --help
```

Python 3.10 or later is required. The build backend requires setuptools 68 or
later. A clean local core installation is a component check, not validation of
the six methods' separate Python, R, CUDA or WSL environments.

## Interfaces

`circagrn-scheme2` exposes `align-universe`, `export-gt`, `export-prediction`,
`assemble-six-zt`, `evaluate` and `compare`. Each subcommand has its own help.
The versioned orchestration scripts and their frozen selection policies remain
under `../evaluation/`; the core CLI alone is not a one-command reproduction of
all published endpoints. Formal evaluation and method orchestration require
registered inputs and a new output directory.

`chronoreg-profile` measures a supplied command. Install the `profile` extra in
the selected execution environment when this interface is needed. The profiler
does not correct historical measurements or make unlike fitting/inference
tasks comparable.
