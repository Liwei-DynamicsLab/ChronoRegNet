# Stage1 benchmark

The author-selected Figure S2g is a separate input-scale analysis. ClockVAE
was refitted at each size with sampled-ZT supervision, while the three other
methods retain registered historical results. The figure-only reproduction
package is in [`../figures/selected_input_scale/`](../figures/selected_input_scale/README.md).
The historical input and resource boundary described below does not apply to
the new ClockVAE Figure S2g rows.

This candidate compares phase recovery from a fixed synthetic development
cohort using ClockVAE, Tempo, Cyclum and a project-specific CYCLOPS
reimplementation. It is not yet an independently installable public release.
Archived inputs and original execution sources remain available for traceability.
The selected Cyclum result is the author-approved 500-epoch formal refit; the
previous untrained final-model predictions remain historical.

## Data and evaluation

`prepare_v31_cohort.py` separates method inputs from evaluation truth.
`benchmark_core.py` validates row identities, count ranges, phase units and
registered file hashes. Method inputs accept only the six registered fields;
continuous ground-truth phase and sample ZT are not passed to method runners.
Synthetic row identifiers describe positions in the registered source array;
they do not establish biological sample independence.

`evaluate_predictions.py` reports circular errors and CT-by-ZT stratified
cell-bootstrap intervals. Undefined circular correlations are stored as JSON
`null`. These intervals do not represent repeated training or independent
biological replicates. No post-hoc ground-truth phase alignment is introduced.

`efficiency/run_scalability.py` constructs nested input subsets.
`efficiency/efficiency_summary.py` verifies registered contents and requires
identical method inputs and evaluation truth across methods at each input size.
The historical runs and this report-only audit have separate execution records; this candidate
does not authorize a new formal workload.

## Resource interpretation

`profile_command.py` records sampled process-tree resources. Device-wide GPU
memory never substitutes for task memory. An unavailable GPU measurement is
not zero. CPU sampling retains process handles between observations.

The summary excludes legacy GPU-memory and CPU-percentage values whose
attribution or sampling cannot be verified. It preserves their original values
and provenance in separate source-data columns. Missing values are not plotted
as measurements. Sampling can miss short-lived peaks, and recorded wall time
includes launcher and profiling overhead.

ClockVAE timing covers frozen-checkpoint inference; other methods include
fitting and inference. The comparison does not establish equal training cost
or independent generalization.

## Release boundary

Tests cover input rejection, evaluation, lineage, resource attribution and
figure generation. Historical accuracy checks reused frozen predictions; the
later author-selected Cyclum refit was separately trained and accepted.
Method-specific dependency closure, clean installation, prior provenance,
third-party notices and final manuscript-panel tracing remain release gates.
The original Julia bridge is retained for provenance; its presence does not
mean that it produced the reported CYCLOPS results or passed execution review.

The historical run guide and environment registry describe the archived
execution route, not a validated installation recipe for this candidate.
