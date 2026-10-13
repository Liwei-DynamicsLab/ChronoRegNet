# ChronoRegNet

<img src="docs/assets/chronoregnet-logo.png" alt="ChronoRegNet logo" align="right" width="220">

[![Status](https://img.shields.io/badge/status-private%20candidate-orange)](#)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](#)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

## Overview

ChronoRegNet combines ClockVAE phase inference from paired single-cell RNA and
gene-activity measurements with CircaGRN inference of continuous circadian
regulatory networks.

This repository is a **private code-release candidate**, not an approved public
release. The selected real-liver analysis uses the target-aligned ClockVAE fit
and its matched five-cell-type GRN results. The older standardized-target fit is
comparison evidence and must not be mixed with that selected chain. See the
[biological-validation selection](docs/BIOLOGICAL_VALIDATION_SELECTION.md).

<br clear="right"/>

## Installation

Clone the repository, open a terminal in its root, and create a Python 3.10 or
3.11 environment. The ClockVAE package declares Python 3.10+, but other Python
versions and a clean CUDA installation have not yet been verified.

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

The last command above runs an eight-cell example with invented counts and
supplied phases. Its first two rows should be:

```text
cell_id  neighbor  pooled_phase_h  gene_1  gene_2
cell_0   cell_1    0.00            3       1
cell_1   cell_0    0.00            3       1
```

The example checks circular neighbors across midnight and raw RNA count
pooling. It does not infer phase, train a model, or reproduce a manuscript
result. See the [illustrated walkthrough](examples/README.md) and the
[tutorial index](docs/tutorials/README.md) for figure regeneration.

## Tutorials

| Tutorial | What it demonstrates | Input needed |
| --- | --- | --- |
| [Circular pooling](examples/README.md) | Run the eight-cell package example and inspect its output. | None beyond the installed package. |
| [ClockVAE embeddings](docs/gallery/embedding_story/README.md) | Redraw recorded encoder-state panels. | Bundled figure source table. |
| [Phase benchmark](benchmarks/phase_inference/figures/selected_input_scale/README.md) | Redraw the selected three-panel input-scale figure. | Bundled 16-row source table. |
| [GRN comparisons](benchmarks/grn_inference/plotting/README.md) | Rebuild Global and ZT-resolved comparison figures. | Bundled frozen tables. |

The [tutorial index](docs/tutorials/README.md) shows example figures, commands,
outputs, and the difference between rendering and model fitting. A complete
real-data training tutorial awaits an accessible input set and a portable liver
adapter; see the [reproducibility plan](docs/REPRODUCIBILITY_PLAN.md).

## Gallery

Each preview links to its source data, renderer, and interpretation. These
figures are recorded results; the eight-cell Quick start does not produce them.

### ClockVAE encoder states

[<img src="docs/gallery/embedding_story/checkpoint_figure.png" alt="RNA, ATAC and joint encoder embeddings with phase diagnostics" width="760">](docs/gallery/embedding_story/README.md)

Synthetic paired-cell encoder embeddings and phase diagnostics. The renderer
uses recorded coordinates and does not refit the model.

### Phase-inference comparison

[<img src="benchmarks/phase_inference/figures/selected_input_scale/visualization/checkpoint_figure.png" alt="Phase error, running time and memory across input sizes" width="700">](benchmarks/phase_inference/figures/selected_input_scale/README.md)

Selected input-scale figure. Its methods differ in supervision and compute
conditions; consult the linked methods before comparing them.

### GRN-inference comparison

[<img src="benchmarks/grn_inference/figures/global/performance_matrix.png" alt="Global GRN performance matrix across three sparsities" width="420">](benchmarks/grn_inference/figures/README.md)

Global performance across three sparsities. The [full gallery](docs/gallery/README.md)
also includes a ZT-resolved view and links to the quantitative source tables.

## Repository guide

| Goal | Location | Current boundary |
| --- | --- | --- |
| Infer phase with ClockVAE | [ClockVAE package](packages/clockvae/README.md) | The generic synthetic-data interface passed a local isolated-wheel check; the selected liver training route is separate. |
| Construct candidate edges | [Skeleton package](packages/skeleton/README.md) | Requires registered inputs and external motif tools for the liver workflow. |
| Infer a continuous GRN | [CircaGRN package](packages/circagrn/README.md) | Component checks passed; a clean CUDA-enabled installation and full scientific reproduction remain open. |
| Compare phase-inference methods | [Phase benchmark](benchmarks/phase_inference/README.md) | Method environments are separate; prior provenance and some portability checks remain open. |
| Compare GRN-inference methods | [GRN benchmark](benchmarks/grn_inference/README.md) | Frozen selected figures are distinct from a complete six-method rerun. |
| Inspect real-liver validation | [Liver analysis](analyses/liver/README.md) | A portable end-to-end adapter and public data access remain open. |

The independent installable projects are listed in [packages](packages/README.md). Shared execution support is in [packages/execution_support](packages/execution_support/README.md); benchmark resource profiling is in [benchmarks/grn_inference/runtime](benchmarks/grn_inference/runtime/README.md). Benchmark scripts, registered figure data and figures are grouped under [benchmarks](benchmarks/README.md). The [figure gallery](docs/gallery/README.md) links selected descriptive figures to their source tables and renderers.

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
