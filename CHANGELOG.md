# Changelog

## Unreleased

- Guard square RNA matrices with explicit orientation and independent cell totals. Block reuse of unverified square pooled inputs.
- Update Simulation 1 CircaGRN scores in Figures 3 and S4 and recalculate six-method ranks and relative scores. Retain the other methods and original resource measurements. See the [42 paired estimates](reproduce/figures/benchmarks/grn_inference/source_data/score_changes.csv).
- Follow the [revised manuscript numbering](reproduce/figures/README.md#versions) for Simulations 2 and 3 (S5–S6), the independent [phase experiment](reproduce/experiments/phase_input_ablation/README.md) (S7) and liver analyses (S8–S10).
- Link calibrated modality results, the four concentration points, liver programs and clock-factor comparisons to their sources.
- Provide reusable CSV plotting recipes, worked chart views and a panel index through S10.
- Retire inactive download links while preserving historical file identities. Cite the bioRxiv preprint separately from the software.


- Organize the algorithm under `src/chronoregnet` and paper workflows under `reproduce`.
- Introduce a unified command-line interface and one Python package definition.
- Add Conda build metadata, environment specifications and small-data validation.
- Update the manuscript figure previews and citation metadata to the author-selected submission files.
- Separate algorithm plotting from paper-specific figures and numerical source tables.

Scientific adoption and data-access status are recorded in the reproduction manifest. Directory migration alone does not establish equivalence to a frozen scientific run.
