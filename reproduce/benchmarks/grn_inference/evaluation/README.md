# Stage2 evaluation

The first-party scripts in this directory evaluate already obtained, registered
universes and prediction tables. They do not train CircaGRN, CellOracle,
Dictys, GENIE3, LINGER or SCODE, and they do not download benchmark inputs or
native results. Review the [Simulation 1 input provenance](../README.md#simulation-1-inputs) first.
Formal Stage2 evaluation requires the registered inputs and a suitable
compute environment. Local validation covers small fixtures and frozen results only.

| Component | Purpose |
|---|---|
| `../evaluation/support/` | Installable readers, metrics, Scheme2 CLI and command profiler |
| `run_method_evaluation.py` | Fixed-density and threshold-free task orchestration |
| `run_method_evaluation_split_env.py` | Method task with separate numeric and plotting Python environments |
| `run_ordered_method_evaluation.py` | Ordered endpoints, optional historical 1% check and evaluation resource samples |
| `evaluate_threshold_metrics.py` | AP, partial AUPR, F0.1 and threshold curves |
| `evaluate_threshold_metrics_split_env.py` | The same numeric metrics with rendering delegated to a separate Python environment |
| `evaluate_dynamic_fidelity.py` | Trajectory correlation, phase error and sign concordance |
| `render_threshold_checkpoint.py` | Source-bound threshold diagnostic bundle |
| Five `test_*.py` files | Boundary, mathematical and output-contract tests |

The original `review_pending/` copies remain excluded from Git. Its loose
`scheme2.py` and older color files remain historical and are not part of this
entry point. The current importable implementation is exclusively
`../evaluation/support/src/circagrn_benchmark/scheme2.py`; do not add the loose file to a
Python package or treat it as a second evaluator.

The threshold metrics script imports the installed `../evaluation/support/` package. Plotting
requires Matplotlib; the ordered controller also requires psutil. The split-environment
controller accepts separate numeric and plotting Python executables and checks
their roles. Pass an existing project palette and registered method colors as
input files. Method-specific environments, input licenses and native training
code have separate open release gates.

Fixed-density selection is exact and deterministic and does not fill the
selected set with zero-weight predictions. Signed weight fidelity is conditional
on recovered true edges. Dynamic fidelity retains its registered flat-profile
penalties and GT intersection. These definitions are not interchangeable with
errors over every candidate edge or with inference over independent replicates.
Uncalibrated weight scales and one simulation seed limit comparisons.

CPU samples from the ordered controller measure evaluation overhead only.
They are not method-training resource measurements. Unknown CPU/RSS samples
remain missing; the controller's elapsed time includes sampling overhead.
The separate runtime profiler uses process identity and an independent child
exit timer. Neither repair retrospectively validates historical resource plots.

Small numeric fixture tests pass locally. The current twelve Python files
pass all 28 fixture tests in the registered report environment
(Python 3.13.9, Matplotlib 3.11.1). Isolated fixtures verify seven
SVG/PDF/PNG/source/manifest/QA/decision artifacts for independent V3,
threshold, and dynamic entry failures or recoverable interruption, including
preservation of prior figures and truthful main-directory FAIL decisions. The
dynamic success/NA figure and failure figure were visually checked. The ordered
controller's separate resource-failure fixture still has its own six-artifact
scope and does not establish the seven-artifact contract.
These are interface tests, not a six-method benchmark rerun. Full method
dependency installation and legal input access remain open. Do not replace a
frozen historical environment or run a formal benchmark based only on these
tests.
Independent V3, threshold, and dynamic-fidelity entries now write a failure
bundle when an exception or KeyboardInterrupt is caught in a working plotting
environment. Abrupt process termination, missing plotting dependencies, full
end-to-end V3 execution, and attended PDF/manifest review remain unverified.
No component-level PASS or provisional bundle authorizes a formal stage transition.
