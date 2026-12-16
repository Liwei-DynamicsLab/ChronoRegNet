# ChronoRegNet

<img src="docs/images/chronoregnet-logo.png" alt="ChronoRegNet logo" align="right" width="142">

**How does the influence of a transcription factor change over the course of a day?** We developed ChronoRegNet to trace regulatory relationships along a continuous 24-hour clock in single-cell multiomics.

[Install](#installation) · [Quick start](#quick-start) · [Tutorials](docs/tutorials/README.md) · [Gallery](docs/gallery/README.md) · [Reproduce the study](reproduce/README.md)

<br clear="right">

## Overview

**ClockVAE** combines RNA expression and chromatin-derived gene activity to estimate the circadian phase of each cell. Sampling time (zeitgeber time, ZT) anchors the estimates while allowing cells from the same sample to differ in phase.

**CircaGRN** fits a periodic weight for each candidate transcription factor (TF)–target pair. We can trace a relationship through the cycle and compare the same network at any two phases, including times between samples. These inferred weights describe model predictions and require biological validation.

![Figure 1. Paired inputs, phase estimation and circular pooling, chromatin-supported candidates and continuous edge weights](docs/images/figure_1_workflow.png)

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

We generated these views from study tables. Select an image to see its data and plotting command.

| [Cellular phase](docs/gallery/README.md#cellular-phase) | [Continuous weights](docs/gallery/README.md#continuous-weights) |
| :--- | :--- |
| [![UMAP of joint ClockVAE encoder states colored by phase](docs/images/phase_embedding.png)](docs/gallery/README.md#cellular-phase) | [![Phase profiles of 30 signed TF–target weights in Hep.PV](docs/images/dynamics_heatmap.png)](docs/gallery/README.md#continuous-weights) |
| Color marks predicted phase in the simulated cells. The two ends of the color scale meet at midnight. | In periportal hepatocytes (Hep.PV), red and blue show positive and negative weights. We scale each row independently. |

[![The same Hep.PV subnetwork at phases 6 and 18 hours](docs/images/dynamics_network.png)](docs/gallery/README.md#two-network-snapshots)

**Hep.PV at 6 and 18 h.** We hold the nodes fixed so changes in arrow color and width show how sign and magnitude vary with phase.

[Explore the Gallery](docs/gallery/README.md) · [Plot your own CSV files](visualization/README.md)

## Paper reproduction and data

We keep the [software](src/chronoregnet/), [study workflows](reproduce/README.md) and [figure sources for Figures 1–4 and S1–S10](reproduce/figures/README.md) separate. The [data guide](docs/data_availability.md) links [mouse liver data at GEO](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE288579) and the [simulation generators](reproduce/simulation/README.md). Full training inputs and checkpoints are outside the repository.

> [!WARNING]
> The historical Simulation 1 CircaGRN benchmark used a transposed RNA matrix. Do not use its archived values or ranks to assess the corrected pipeline. See the [input audit](reproduce/benchmarks/grn_inference/README.md) and the separate [Figure S10 phase-input experiment](reproduce/experiments/phase_input_ablation/README.md).

## Citation, license and feedback

For software, cite [ChronoRegNet](CITATION.cff) and record the commit you used. For the study, cite Xiao et al., [*ChronoRegNet links cellular circadian phase to continuous regulatory dynamics in single-cell multiomics*](https://doi.org/10.64898/2026.12.07.771900), bioRxiv preprint (2026).

We release our code under the [MIT License](LICENSE). [Third-party terms](docs/third_party_notices.md) apply to external resources. Please [open an issue](https://github.com/Liwei-DynamicsLab/ChronoRegNet/issues) with the command, environment and a minimal reproducible example.
