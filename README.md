# ChronoRegNet

<img src="docs/assets/chronoregnet-logo.png" alt="ChronoRegNet logo" align="right" width="380">

[![Status](https://img.shields.io/badge/status-private%20candidate-orange)](#)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](#)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

We connect cellular circadian phase to time-varying gene regulation in
single-cell multiomics.

<br clear="right"/>

## Overview

We developed ChronoRegNet to connect phase inference from paired single-cell
RNA and gene-activity measurements with continuous circadian gene-regulatory
network inference. ClockVAE estimates cellular phase and its uncertainty; we
then use phase-aware pooling, an independently constructed candidate skeleton,
and CircaGRN to study how regulatory connections vary across the day.

![Figure 1: ChronoRegNet workflow from paired multiomics to continuous circadian GRNs](docs/assets/figure_1_workflow.png)

*Figure 1. Our workflow links multimodal phase inference, candidate-edge
construction, circular pooling, and continuous network inference. This overview
is a methods diagram, not a benchmark result.*

We are preparing this **private code-release candidate** for publication; it is
not yet an approved public release. Our selected real-liver analysis uses the
target-aligned ClockVAE fit and its matched five-cell-type GRN results. We retain
the older standardized-target fit for comparison and do not mix its outputs with
the selected chain. See the
[biological-validation selection](docs/BIOLOGICAL_VALIDATION_SELECTION.md).

## Installation

We provide a source-install route for Python 3.10 or 3.11. Clone the
repository, open a terminal in its root, and create an environment. ClockVAE
declares Python 3.10+, but we have not yet verified other Python versions or
a clean CUDA installation.

```sh
python -m venv .venv
```

Activate `.venv` with `. .venv/bin/activate` on Linux/macOS or
`.\.venv\Scripts\Activate.ps1` in Windows PowerShell, then run:

```sh
python -m pip install ./packages/clockvae
python -m pip check
python examples/circular_pooling.py
```

This installs the declared dependencies, including PyTorch. Select an
appropriate PyTorch build using its [official installer](https://pytorch.org/get-started/locally/)
before installing ChronoRegNet if you need a specific GPU build. The
[installation guide](docs/INSTALLATION.md) covers platform commands, package
checks, and the separate Skeleton and CircaGRN environments. These commands
are a source-install route; a full clean dependency installation and
CUDA-enabled end-to-end run remain release checks.

## Quick start

We use the last command above to run an eight-cell example with invented
counts and supplied phases. Its first two rows should be:

```text
cell_id  neighbor  pooled_phase_h  gene_1  gene_2
cell_0   cell_1    0.00            3       1
cell_1   cell_0    0.00            3       1
```

We use this example to check circular neighbors across midnight and raw RNA
count pooling. It does not infer phase, train a model, or reproduce a manuscript
result. See the [illustrated walkthrough](examples/README.md) and the
[tutorial index](docs/tutorials/README.md) for figure regeneration.

## Tutorials

| Tutorial | What it demonstrates | Input needed |
| --- | --- | --- |
| [Circular pooling](examples/README.md) | Run the eight-cell package example and inspect its output. | None beyond the installed package. |
| [ClockVAE embeddings](docs/gallery/embedding_story/README.md) | Redraw recorded encoder-state panels. | Bundled figure source table. |
| [Phase benchmark](benchmarks/phase_inference/figures/selected_input_scale/README.md) | Redraw the selected three-panel input-scale figure. | Bundled 16-row source table. |
| [GRN comparisons](benchmarks/grn_inference/plotting/README.md) | Rebuild Global and ZT-resolved comparison figures. | Bundled frozen tables. |

Our [tutorial index](docs/tutorials/README.md) shows example figures, commands,
outputs, and the difference between rendering and model fitting. A complete
real-data training tutorial awaits an accessible input set and a portable liver
adapter; see the [reproducibility plan](docs/REPRODUCIBILITY_PLAN.md).

## Gallery

We show three recorded views here. The ClockVAE encoder-state figure includes
its source table and renderer; the liver panels are previews of our selected
analysis, whose complete inputs are not yet distributed in this repository.
The eight-cell Quick start does not produce these figures.

### ClockVAE encoder states

[<img src="docs/gallery/embedding_story/checkpoint_figure.png" alt="RNA, ATAC and joint encoder embeddings with phase diagnostics" width="760">](docs/gallery/embedding_story/README.md)

We use this synthetic paired-cell figure to inspect RNA, ATAC, and joint
encoder states alongside phase diagnostics. These are precomputed UMAP views of
the high-dimensional encoder representations, not the one-angle circular
latent variable. Redrawing the figure does not refit ClockVAE.

### Liver TF regulatory-activity programs

[<img src="docs/gallery/liver/hep_pv_tf_programs.png" alt="Hep.PV light- and dark-dominant TF regulatory-activity programs" width="900">](docs/gallery/liver/README.md)

We summarize the selected Hep.PV light- and dark-dominant TF programs across
ClockVAE-predicted phase. The curves and tracks describe regulatory activity,
dominant phase, mode contrast, and program strength.

### Liver expression, regulatory activity, and edge dynamics

[<img src="docs/gallery/liver/hep_pv_regulatory_dynamics.png" alt="Hep.PV TF expression, regulatory activity and dynamic edge strength" width="900">](docs/gallery/liver/README.md)

We compare Hep.PV TF expression with inferred regulatory activity and display
selected phase-dependent edge-strength profiles. See the [gallery notes](docs/gallery/README.md)
for the source boundary and interpretation.

## Repository guide

| Goal | Location | Current boundary |
| --- | --- | --- |
| Try a minimal executable example | [Examples](examples/README.md) | Eight invented cells exercise circular pooling only; this is not a model-training demo. |
| Infer phase with ClockVAE | [ClockVAE package](packages/clockvae/README.md) | The generic synthetic-data interface passed a local isolated-wheel check; the selected liver training route is separate. |
| Construct candidate edges | [Skeleton package](packages/skeleton/README.md) | Requires registered inputs and external motif tools for the liver workflow. |
| Infer a continuous GRN | [CircaGRN package](packages/circagrn/README.md) | Component checks passed; a clean CUDA-enabled installation and full scientific reproduction remain open. |
| Compare phase-inference methods | [Phase benchmark](benchmarks/phase_inference/README.md) | Method environments are separate; prior provenance and some portability checks remain open. |
| Compare GRN-inference methods | [GRN benchmark](benchmarks/grn_inference/README.md) | Frozen selected figures are distinct from a complete six-method rerun. |
| Inspect real-liver validation | [Liver analysis](analyses/liver/README.md) | A portable end-to-end adapter and public data access remain open. |
| Report a reproducible issue or propose a change | [GitHub templates](.github/COLLABORATION.md) | Templates guide reports and review; automated clean-clone CI is not yet configured. |

We list the independent installable projects in [packages](packages/README.md).
Shared execution support is in [packages/execution_support](packages/execution_support/README.md);
benchmark resource profiling is in [benchmarks/grn_inference/runtime](benchmarks/grn_inference/runtime/README.md).
We group benchmark scripts, registered figure data, and figures under
[benchmarks](benchmarks/README.md). Our [gallery](docs/gallery/README.md)
distinguishes redrawable figures from liver previews.

See [data availability](docs/DATA_AVAILABILITY.md) for the current input-access limits and [third-party notices](docs/THIRD_PARTY_NOTICES.md) for external method attribution.

The terms Stage1 and Stage2 still describe the scientific order: phase inference precedes GRN inference. They are not repository directories. Historical paths in frozen evidence are preserved; their mapping to this layout remains in the internal provenance record.

Large inputs, trained checkpoints, third-party snapshots, internal review evidence and manuscript working files are not distributed here. Data access, licensing, attribution and a clean end-to-end reproduction check remain release gates. Do not interpret a private upload as approval to publish this repository.

## License

ChronoRegNet's first-party code and accompanying documentation are licensed
under the [MIT License](LICENSE). This does not grant redistribution rights to
third-party methods, reference resources, or source data. See the
[third-party notices](docs/THIRD_PARTY_NOTICES.md) and
[data availability statement](docs/DATA_AVAILABILITY.md) before reusing those
materials. The repository remains private while publication and data-access
checks continue.
