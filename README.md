# ChronoRegNet

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/chronoregnet-logo-dark.png">
  <img src="docs/images/chronoregnet-logo.png" alt="ChronoRegNet logo" align="right" width="142">
</picture>

**How does the influence of a transcription factor change over the course of a day?** We developed ChronoRegNet to trace regulatory relationships along a continuous 24-hour clock in single-cell multiomics.

[Install](#installation) · [Quick start](#quick-start) · [Tutorials](docs/tutorials/README.md) · [Gallery](docs/gallery/README.md) · [Reproduce the study](reproduce/README.md)

<br clear="right">

## Overview

**ClockVAE** combines RNA expression and chromatin-derived gene activity to estimate the circadian phase of each cell. Sampling time (zeitgeber time, ZT) anchors the estimates while allowing cells from the same sample to differ in phase.

**CircaGRN** fits a periodic weight for each candidate transcription factor (TF)–target pair. We can trace a relationship through the cycle and compare the same network at any two phases, including times between samples. These inferred weights describe model predictions and require biological validation.

![Paired inputs, phase estimation and circular pooling, chromatin-supported candidates and continuous edge weights](docs/images/workflow.png)

## Installation

For a CPU installation with Python 3.11, run these commands in a terminal with Conda available.

```sh
git clone https://github.com/Liwei-DynamicsLab/ChronoRegNet.git
cd ChronoRegNet
conda env create -f envs/core.yml
conda activate chronoregnet
python -m pip install --no-deps torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -c envs/constraints-cpu.txt .
python -m pip check
python -m chronoregnet --help
```

See [installation options](INSTALL.md) for virtual environments, Windows, GPU support and external motif tools.

## Quick start

Our [1,000-cell example](examples/tiny_multiome/README.md) generates four synthetic cell types at six sampling times. From the repository root, choose a new output directory and run

```sh
python examples/tiny_multiome/run.py --output results/example_run --seed 42
```

The command generates the inputs, runs a short ClockVAE fit, pools RNA counts using the inferred phase and exports continuous CircaGRN weights for a small artificial network. We use this example to check the software. It needs no downloads or pretrained weights.

To generate only the inputs for the same example, run

```sh
python examples/tiny_multiome/generate.py --output results/example_inputs --seed 42
```

[Walkthrough and output files](docs/quickstart.md) · [Paired or RNA-only input](docs/input_formats.md) · [Commands](docs/cli.md) · [Configuration](docs/configuration.md)

## Reading the outputs

Select an image to enlarge it or a heading to explore the source tables and plotting commands.

<table>
  <thead>
    <tr>
      <th width="39%"><a href="docs/gallery/README.md#cellular-phase">Cellular phase</a></th>
      <th width="32%"><a href="docs/gallery/README.md#continuous-weights">Continuous weights</a></th>
      <th width="29%"><a href="docs/gallery/README.md#two-network-snapshots">Network snapshots</a></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center" valign="middle">
        <a href="docs/images/figure_2a_predicted_phase.png"><img src="docs/images/figure_2a_predicted_phase.png" alt="Joint ClockVAE embedding of 20,000 simulated cells colored by phase" width="100%"></a><br>
        <a href="docs/images/figure_2a_phase_key.png"><img src="docs/images/figure_2a_phase_key.png" alt="Circadian phase from 0 to 24 hours" width="100%"></a>
      </td>
      <td align="center" valign="middle">
        <a href="docs/images/figure_4d.png"><img src="docs/images/figure_4d.png" alt="Signed weights of 30 TF–target pairs in periportal hepatocytes" width="100%"></a>
      </td>
      <td align="center" valign="middle">
        <a href="docs/images/figure_4e.png"><img src="docs/images/figure_4e.png" alt="The same Hep.PV network at ZT6 above and ZT18 below" width="100%"></a>
      </td>
    </tr>
    <tr>
      <td valign="top">Each dot represents one simulated cell. Color follows the phase that ClockVAE predicts around the 24-hour cycle.</td>
      <td valign="top">In periportal hepatocytes (Hep.PV), we scale each TF–target pair by its peak absolute weight. Red is positive and blue is negative.</td>
      <td valign="top">Follow Klf10 → Ppm1j. Its fitted weight is positive at ZT6 and negative at ZT18. Gray arrows show connections without their weights.</td>
    </tr>
  </tbody>
</table>

[Explore the Gallery](docs/gallery/README.md) · [Plot your own CSV files](visualization/README.md)

## Paper reproduction and data

Start with the [figure index](reproduce/figures/README.md) to find a panel, its numerical sources and the steps we can replay from this repository.

- **Phase inference** · [Four displayed concentrations from a ten-level scan](reproduce/experiments/sample_zt_comparison/README.md) and [RNA versus paired inputs](reproduce/experiments/modality_ablation/README.md).
- **Network inference** · [Figures 3 and S4](reproduce/figures/benchmarks/grn_inference/README.md) compare six methods. [Figure S7](reproduce/experiments/phase_input_ablation/README.md) changes the phase input for CircaGRN on a separate matched subset.
- **Mouse liver** · [Figure 4 and Figures S8–S10](reproduce/figures/liver/README.md) connect inferred phase with regulatory programs across five cell types.

We provide [analysis scripts](reproduce/README.md), numerical figure tables and environment specifications. The [data guide](docs/data_availability.md) covers [GEO GSE288579](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE288579), simulation inputs and access to full matrices and trained models. For differences from the preprint, see the [version guide](reproduce/figures/README.md#versions).

## Citation, license and feedback

For software, cite [ChronoRegNet](CITATION.cff) and record the commit you used. For the study, cite Xiao et al., [*ChronoRegNet links cellular circadian phase to continuous regulatory dynamics in single-cell multiomics*](https://doi.org/10.64898/2026.12.07.771900), bioRxiv preprint (2026).

We release our code under the [MIT License](LICENSE). [Third-party terms](docs/third_party_notices.md) apply to external resources. Please [open an issue](https://github.com/Liwei-DynamicsLab/ChronoRegNet/issues) with the command, environment and a minimal reproducible example.
