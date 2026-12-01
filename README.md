# ChronoRegNet

<img src="docs/images/chronoregnet-logo.png" alt="ChronoRegNet logo" align="right" width="220">

We link cellular circadian phase to continuous regulatory dynamics in single-cell multiomics.

**ClockVAE** integrates paired RNA and chromatin-derived gene activity for ZT-anchored phase refinement. **CircaGRN** learns continuous periodic TF–target weight functions within a chromatin-supported candidate network.

[Installation](INSTALL.md) · [Quick start](docs/quickstart.md) · [Tutorials](docs/tutorials/README.md) · [Gallery](docs/gallery/README.md) · [Paper reproduction](reproduce/README.md)

<br clear="right"/>

## Overview

![ChronoRegNet workflow](docs/images/figure_1_workflow.png)

We use sampling ZT as weak supervision during phase training. ClockVAE supplies cellular phase estimates and fused latent concentration; within-cell-type circular pooling connects these estimates to network inference. Candidate edges combine accessibility, TF motifs and peak–gene links. CircaGRN represents each supported relationship by a periodic weight function that can be queried throughout the 24-hour cycle.

Latent concentration describes the fused circular representation. It is not a calibrated prediction interval. Inferred regulatory weights describe model-supported relationships and require independent biological validation.

## Installation

We install the Python software from this repository. Follow [INSTALL.md](INSTALL.md) to choose a CPU or GPU environment, install the package and check the available commands. The Conda recipe is in [packaging/conda](packaging/conda/README.md); the recipe does not imply that a published Conda channel is available.

```sh
python -m pip install .
chronoregnet --help
```

## Quick start

Start with our [small-data walkthrough](docs/quickstart.md). The [examples](examples/README.md) distinguish a small pipeline check from the eight-cell circular-pooling illustration. Neither substitutes for reproducing a paper experiment.

## Tutorials

| Goal | Guide |
| --- | --- |
| Prepare aligned RNA, gene activity and metadata | [Input formats](docs/input_formats.md) |
| Train ClockVAE and interpret phase outputs | [Phase inference](docs/tutorials/phase_inference.md) |
| Pool counts and construct a candidate network | [Pooling and skeleton](docs/tutorials/pooling_and_skeleton.md) |
| Fit and export a continuous GRN | [Network inference](docs/tutorials/grn_inference.md) |
| Redraw recorded results | [Visualization](docs/tutorials/visualization.md) |
| Reproduce the paper's experiments | [Reproduction guide](reproduce/README.md) |

## Gallery

### ClockVAE encoder states

[![Recorded synthetic encoder-state views](docs/images/encoder_states.png)](docs/gallery/README.md#clockvae-encoder-states)

We inspect paired RNA, gene-activity and joint encoder representations together with phase diagnostics. The recorded UMAP views describe high-dimensional representations; the model's circular latent variable has one angular coordinate. The source table and renderer support redrawing this example.

### Regulatory programs and continuous networks in mouse liver

[![Selected mouse liver regulatory programs and continuous networks](docs/images/liver_dynamics.png)](docs/gallery/README.md#mouse-liver-regulatory-dynamics)

We compare TF expression, inferred regulatory activity and signed edge-weight profiles across inferred phase. The current manuscript figure shows Hep.PV programs and Hep.CV network snapshots. Our [liver workflow](reproduce/liver/README.md) records the selected analysis and its required inputs.

## Repository guide

| Directory | Contents |
| --- | --- |
| [src/chronoregnet](src/chronoregnet) | Algorithm implementation, shared I/O, plotting and command-line workflows |
| [reproduce](reproduce/README.md) | Simulation generators, comparison methods, additional experiments, liver analysis and paper figures |
| [docs](docs/README.md) | Tutorials, input definitions, command reference and figure previews |
| [examples](examples/README.md) | Small inputs and executable examples |
| [envs](envs) | Runtime environment specifications |
| [packaging/conda](packaging/conda/README.md) | Conda build recipe and package checks |
| [tests](tests) | Software tests and integration fixtures |
| [.github](.github) | Contribution templates and automated checks |

We record dataset access separately from the software installation. The phase-benchmark input bundle passed an actual authenticated download and size/SHA-256 checks; other research assets have their own availability records. See [data availability](docs/data_availability.md), [third-party notices](docs/third_party_notices.md) and the [reproduction manifest](reproduce/manifest.json) before selecting a paper workflow. The repository remains private during submission preparation.

## Citation and license

Please use [CITATION.cff](CITATION.cff) to cite the software. The manuscript is titled *ChronoRegNet links cellular circadian phase to continuous regulatory dynamics in single-cell multiomics*. A publication DOI will be added when assigned.

Our first-party code and documentation use the [MIT License](LICENSE). Upstream algorithms, reference databases and source datasets retain their respective terms.
