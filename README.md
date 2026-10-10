# ChronoRegNet

<img src="docs/assets/chronoregnet-logo.png" alt="ChronoRegNet logo" align="right" width="220">

<!-- Optional badges -->
[![Status](https://img.shields.io/badge/status-private%20candidate-orange)](#)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](#)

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

The components have separate Python packages and dependency declarations. For the bounded ClockVAE example, use Python 3.10+ in a dedicated environment and install:

```sh
python -m pip install -e packages/clockvae
```

Candidate-skeleton and CircaGRN installations also require the [shared execution-support package](packages/execution_support/README.md); see their package guides for external tools and compute requirements. A full clean dependency installation and CUDA-enabled run are not yet verified.

## Quick start

From the repository root, run:

```sh
python examples/circular_pooling.py
```

The example uses eight invented cells and checks circular neighbor selection across midnight and RNA count pooling. It does not reproduce model training or manuscript results.

## Tutorials

- [Circular pooling walkthrough](examples/README.md): a small example that needs no dataset or checkpoint.
- [GRN benchmark figure reproduction](benchmarks/grn_inference/plotting/README.md): render the bundled comparison tables without refitting methods.
- [Encoder embedding figure](docs/gallery/embedding_story/README.md): redraw the descriptive Stage1 figure from its recorded source table.

A complete real-data training tutorial is pending input access and a portable liver adapter. The [reproducibility plan](docs/REPRODUCIBILITY_PLAN.md) records those limits.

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
