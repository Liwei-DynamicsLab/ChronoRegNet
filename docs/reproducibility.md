# Reproduction scope

We distinguish four checks:

1. **Installation:** build and import the package, resolve dependencies and expose the commands.
2. **Small-data execution:** train and query a reduced fixture through the implemented interfaces.
3. **Figure regeneration:** redraw a figure from its recorded numerical source table.
4. **Scientific reproduction:** obtain the registered inputs, run the selected preprocessing and fits, then compare the resulting metrics and figures.

A passed earlier check does not establish a later one. The repository's automated checks and example output describe their own scope; the [reproduction manifest](../reproduce/manifest.json) records paper experiment availability.

## Verified software scope

We built a wheel, installed it without editable source links in an isolated Python 3.11.4 environment with PyTorch 2.6.0+cpu, and ran the small paired-input example from a working directory outside the repository. The run completed ClockVAE training and inference, posterior-based pooling, observation preparation, four cell-type network fits and continuous-edge export. All six diagnostic images were opened and reviewed.

The example uses two training epochs and deliberately reduced dimensions and transport settings. Its phase estimates do not establish scientific accuracy. This check does not validate a CUDA installation, the external motif-scanning toolchain, bootstrap inference, or complete reproduction of the manuscript experiments. The CPU dependency set is recorded in [envs](../envs/README.md).

## Manuscript scope

The selected submission contains Figures 1–4 and S1–S9. The primary phase comparison uses the official Tempo, Cyclum and Julia CYCLOPS routes with a common training-ZT calibration. The GRN comparison covers three simulations. The selected liver analysis uses the 99-seed-gene panel and the matched five-cell-type network fits. Source records must follow those selections; an older package snapshot is not interchangeable with a newer paper execution.

Figures S8 and S9 each summarize five available methods for Global inference and six for ZT-resolved inference. Missing Global outputs are not performance measurements and are excluded from ranks and averages. A completed ZT result does not establish a completed Global result for the same method.

The [resource source tables](../reproduce/figures/source_data/manuscript_resources/README.md) distinguish original recorded profiles from six author-reported GPU supplements and twelve author-reported ZT timing/RAM remeasurements. The supplement values match the selected figures, but their raw traces and hardware metadata have not been independently verified. Their source status must remain visible when regenerating or interpreting resource comparisons.

Full reproduction also requires accessible large input matrices, pretrained models where used, external references and all source tables. We track unresolved downloads and figure-source coverage in the reproduction manifest. A manuscript preview, an input checksum or a successful small example does not close a missing-data requirement.

Some generic software entries and the exact frozen paper adapters have different input preparation requirements. Use the task-specific reproduction instructions for scientific reruns. The archived encoder-state example redraws precomputed UMAP coordinates and does not refit an encoder or recompute UMAP.
