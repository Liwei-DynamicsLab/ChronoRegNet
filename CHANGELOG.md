# Changelog

## Unreleased

- Guard square RNA matrices with explicit orientation and independent cell totals. Block reuse of unverified square pooled inputs.
- Document [comparison limits for Figures 3 and S4](reproduce/benchmarks/grn_inference/README.md#simulation-1-inputs) and the separate [Figure S10 experiment](reproduce/experiments/phase_input_ablation/README.md).
- Link calibrated modality results, the four concentration points, liver programs and clock-factor comparisons to their sources.
- Provide reusable CSV plotting recipes, worked chart views and a panel index through S10.
- Retire inactive download links while preserving historical file identities. Cite the bioRxiv preprint separately from the software.


- Organize the algorithm under `src/chronoregnet` and paper workflows under `reproduce`.
- Introduce a unified command-line interface and one Python package definition.
- Add Conda build metadata, environment specifications and small-data validation.
- Update the manuscript figure previews and citation metadata to the author-selected submission files.
- Separate algorithm plotting from paper-specific figures and numerical source tables.

Scientific adoption and data-access status are recorded in the reproduction manifest. Directory migration alone does not establish equivalence to a frozen scientific run.
