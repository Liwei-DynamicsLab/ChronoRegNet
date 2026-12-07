# ChronoRegNet

<img src="docs/images/chronoregnet-logo.png" alt="ChronoRegNet logo" align="right" width="220">

We link cellular circadian phase to continuous regulatory dynamics in single-cell multiomics.

**ClockVAE** integrates paired RNA and chromatin-derived gene activity for ZT-anchored phase refinement. **CircaGRN** learns continuous periodic TF–target weight functions within a chromatin-supported candidate network.

[Overview](#overview) · [Installation](#installation) · [Quick start](#quick-start) · [Outputs](#outputs) · [Tutorials](#tutorials) · [Paper reproduction](reproduce/README.md)

<br clear="right"/>

## Overview

![ChronoRegNet workflow](docs/images/figure_1_workflow.png)

We use sampling ZT as weak supervision during phase training. ClockVAE supplies cellular phase estimates and fused latent concentration; within-cell-type circular pooling connects these estimates to network inference. Candidate edges combine accessibility, TF motifs and peak–gene links. CircaGRN represents each supported relationship by a periodic weight function that can be queried throughout the 24-hour cycle.

Latent concentration describes the fused circular representation. It is not a calibrated prediction interval. Inferred regulatory weights describe model-supported relationships and require independent biological validation.

## Input requirements and supported modes

We provide two ClockVAE modes through the prepared-array interface:

| Mode | Phase inputs | Training and inference |
| --- | --- | --- |
| Paired RNA and gene activity | Aligned `x_rna.npy` and `x_atac.npy` | Default training mode; inference uses both encoders |
| RNA only | `x_rna.npy`; ATAC arrays can be omitted | Train with `--rna-only`; inference recognizes an RNA-only checkpoint automatically |

The ATAC-derived input is **gene activity**, rather than a raw peak matrix. Preserve the feature selection and preprocessing associated with the model. Match cells by unique identifiers across RNA, gene activity and metadata; equal matrix dimensions alone do not establish alignment.

Our training workflow uses sampling ZT and cell-type metadata. The synthetic array route also retains `theta_true.npy` for reporting; sampling ZT and generating cellular phase have different roles. See [input formats](docs/input_formats.md) for the required arrays, label vocabularies and scales, and the [liver workflow](reproduce/liver/README.md) for the manuscript's real-data preparation.

Circular pooling additionally requires original RNA counts. GRN fitting requires a candidate skeleton with documented provenance and matching TF and target-gene axes. RNA-only phase inference can use a separately prepared skeleton for downstream analysis; it does not reconstruct missing chromatin evidence. Our [pooling and skeleton tutorial](docs/tutorials/pooling_and_skeleton.md) covers this handoff.

## Installation

We install ChronoRegNet from a source checkout. For a CPU installation with our tested dependency versions:

```sh
git clone https://github.com/Liwei-DynamicsLab/ChronoRegNet.git
cd ChronoRegNet
conda env create -f envs/core.yml
conda activate chronoregnet
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -c envs/constraints-cpu.txt .
python -m pip check
python -m chronoregnet --help
```

If you already have a checkout, start with the environment commands from its root. We use Python 3.11 for the tested CPU environment. The [installation guide](INSTALL.md) also covers virtual environments, Windows PowerShell, GPU setup and external motif tools. Use the same Python environment for installation and execution.

The Conda recipe is in [packaging/conda](packaging/conda/README.md). It provides a build configuration; a public Conda channel is not currently our installation route. Comparator environments and the R simulation generator are installed separately under [reproduce](reproduce/README.md).

## Example data

We use example data to demonstrate input preparation, executable commands and interpretable outputs. We provide two routes on the same locally generated 1,000-cell dataset; neither requires private data or downloads.

| Goal | Example | What we check |
| --- | --- | --- |
| Check installation and file handoffs | [Short paired or RNA-only pipeline](examples/tiny_multiome/README.md) | Two-epoch training, inference, pooling and small network exports |
| Learn and evaluate cellular phase | [Full ClockVAE phase example](examples/tiny_multiome/README.md#full-clockvae-phase-example) | Full architecture, up to 150 epochs, validation-loss checkpoint selection and comparison with the sample-ZT baseline |

The short pipeline is a software check. The full phase example assesses learning on simplified artificial data; neither replaces the manuscript benchmarks. We describe the separate [real-liver example and its data requirements](examples/README.md#real-liver-data).

| Property | Small example |
| --- | --- |
| Cells | 1,000; 250 per cell type |
| Cell types | 4: CT1–CT4 |
| Sampling times | ZT0, ZT4, ZT8, ZT12, ZT16 and ZT20 |
| Cells per cell-type/time combination | 41 or 42, in one synthetic condition |
| ClockVAE input features | 2,000 in RNA and, for paired mode, gene activity |
| Network example | 16 genes and 4 candidate TFs |
| Phase reference | Simulated cellular phase, retained for diagnostic reporting |

The generator writes `x_rna.npy`, the paired-mode `x_atac.npy`, raw-count arrays, cell IDs, sample-time arrays, cell-type/condition labels and `cell_metadata.csv`. The CSV contains `cell_id`, `cell_type`, `condition` and `sample_zt_h`. It also creates `rna_counts.h5ad` for the 16-gene pooling example and an explicitly artificial `toy_skeleton.npz` for the GRN step.

The 2,000-feature phase input and the 16-gene network input serve different parts of the short pipeline. The [example description](examples/tiny_multiome/README.md) records the settings for each route. The full phase example uses the 2,000-feature inputs and does not fit a GRN.

## Quick start

From the repository root in the installed environment, choose a new output directory:

```sh
python examples/tiny_multiome/run.py --output results/tiny_multiome --seed 20261203
```

To run the same small workflow without ATAC files, use a different directory:

```sh
python examples/tiny_multiome/run.py --output results/tiny_rna_only --seed 20261203 --rna-only
```

Both commands generate the inputs, train ClockVAE, infer cellular phase, pool counts, fit four small CircaGRN models and export continuous edges. The GRN receives the fitted phase estimates; simulated phase truth is used for diagnostic comparison. The RNA-only example uses the supplied artificial skeleton.

We use these short runs to check software execution and file handoffs. Two training epochs are insufficient to assess phase recovery or regulatory accuracy. For a complete phase-training exercise, follow the [full ClockVAE example](examples/tiny_multiome/README.md#full-clockvae-phase-example), which separates preparation, training and evaluation so that the diagnostic figures can be inspected between steps. The [small-data walkthrough](docs/quickstart.md) explains the short pipeline outputs.

## Core workflow

We connect phase inference to network estimation through explicit cell, gene and TF axes. The small-example runner executes the following steps and records their commands in `commands.json`.

| Step | Entry points | Result and guide |
| --- | --- | --- |
| 1. Fit and infer phase | `chronoregnet phase train`, `chronoregnet phase infer` | Checkpoint, cell-aligned phase and concentration; [phase inference](docs/tutorials/phase_inference.md) |
| 2. Pool raw counts | `chronoregnet pool` | Within-cell-type and condition neighborhoods, count sums and circular summaries; [pooling](docs/tutorials/pooling_and_skeleton.md#circular-pooling) |
| 3. Prepare candidate support | `chronoregnet skeleton preflight`, `chronoregnet skeleton build`, or a supplied skeleton | TF–target candidates from registered chromatin resources; [candidate support](docs/tutorials/pooling_and_skeleton.md#candidate-skeleton). The small example supplies its toy skeleton |
| 4. Prepare and check GRN inputs | `chronoregnet prepare observation`, `chronoregnet grn check` | Observation matrix and verified input identities; [input requirements](docs/input_formats.md#circagrn) |
| 5. Fit continuous regulation | `chronoregnet grn fit` | One model per cell-type/condition unit; [network inference](docs/tutorials/grn_inference.md) |
| 6. Export and inspect | `chronoregnet grn export`, `chronoregnet plot history`, `chronoregnet plot phase` | Named edges, phase-grid curves and diagnostic figures; [visualization](docs/tutorials/visualization.md) |

For your own data, follow the linked preparation guides and the selected task configuration. The generic phase entry point accepts prepared arrays; it does not prepare an arbitrary raw H5AD dataset automatically. Paper-specific simulations, benchmarks and liver analyses are organized under [reproduce](reproduce/README.md).

## Outputs

The example writes the following files beneath its chosen output directory:

| File | Meaning |
| --- | --- |
| `phase/checkpoints/best_model.pt`, `phase/training_history.csv` | Selected ClockVAE checkpoint and per-epoch training/validation losses |
| `inference/stage1_phases.npy` | Predicted cell phase in radians; convert to hours as `24 * (theta % (2 * pi)) / (2 * pi)` |
| `inference/stage1_kappa.npy`, `inference/stage1_mu.npy` | Circular latent concentration and the two-coordinate circular representation |
| `inference/cell_ids.npy`, `inference/stage1_phases_full.csv` | Cell axis and tabular phase results with metadata |
| `pooling/rna_counts_pooled.npy`, `pooling/knn_neighbor_idx_sum.npy` | Raw count sums and the membership of each circular neighborhood |
| `exports/CT*/continuous_edges_all_candidates.csv` | Named TF–target candidates, fitted periodic coefficients and ranking scores |
| `exports/CT*/selected_edge_curves_96.csv` | Selected-edge weights evaluated at 96 points over the inferred phase cycle |
| `exports/CT*/selected_edge_snapshots_ZT00_ZT23.csv` | Hourly phase-grid evaluations; the historical `ZT` column names this grid, rather than independently measured sampling time |
| `commands.json`, `example_manifest.json`, `handoff/manifest.json` | Executed commands, exit codes and code/input/output identity records |

Keep phase arrays with their cell IDs. Concentration describes the circular latent representation; it is not a calibrated prediction interval. The edge exports include `export_meta.json`, which identifies the weight scale and selection rule. Regulatory curves describe fitted relationships within the candidate network.

Training and phase diagnostics are saved under the corresponding `visualization/` directories as PNG and editable SVG, together with source tables, manifests and review records. Open these figures alongside the numerical outputs before using a run in a scientific analysis.

## Tutorials

| Goal | Guide |
| --- | --- |
| Prepare aligned RNA, gene activity and metadata | [Input formats](docs/input_formats.md) |
| Train ClockVAE and interpret phase outputs | [Phase inference](docs/tutorials/phase_inference.md) |
| Pool counts and construct a candidate network | [Pooling and skeleton](docs/tutorials/pooling_and_skeleton.md) |
| Fit and export a continuous GRN | [Network inference](docs/tutorials/grn_inference.md) |
| Redraw recorded results | [Visualization](docs/tutorials/visualization.md) |
| Reproduce the paper's experiments | [Reproduction guide](reproduce/README.md) |

## Main commands

Use `python -m chronoregnet` or `chronoregnet` in the installed environment. Each entry point provides argument help, for example:

```sh
python -m chronoregnet phase train --help
python -m chronoregnet grn check --help
```

| Command | Use |
| --- | --- |
| `phase train`, `phase infer` | Fit ClockVAE and export phase; training and inference support the documented RNA-only mode |
| `pool` | Pool original RNA counts using inferred phase neighborhoods |
| `skeleton preflight`, `skeleton build` | Check and construct motif-based candidate support |
| `prepare observation`, `prepare metadata` | Prepare aligned network observations and metadata |
| `grn check`, `grn fit`, `grn export` | Validate inputs, fit continuous GRNs and export named edges |
| `grn bootstrap` | Run the separate bootstrap workflow with its source-pool membership contract |
| `plot history`, `plot phase` | Create diagnostics from recorded numerical tables |
| `run` | Execute a prepared JSON workflow and record its commands and outputs |

See the [command reference](docs/cli.md) for the complete interface. When applying a paired checkpoint to RNA-only input, explicitly add `--rna-only` to `phase infer`; preserve that checkpoint's RNA feature selection and preprocessing.

## Practical notes and support

- **Compute:** the small example runs on CPU. Larger fits can use a compatible PyTorch CUDA installation. Motif-based candidate construction additionally needs the Linux toolchain and reference resources described in [INSTALL.md](INSTALL.md#motif-based-candidate-construction).
- **Runtime:** the current example uses 1,000 cells and reduced two-epoch fits. Earlier timings from the 96-cell example do not describe this workload. Runtime varies with hardware and environment; retain the per-command logs when checking your installation.
- **Input checks:** resolve missing files and cell/feature-axis mismatches before fitting. Use the selected preprocessing and label vocabularies in [input formats](docs/input_formats.md), and run `grn check` before network training.
- **Output directories:** use a new directory for each run. The example refuses existing output directories; retain its logs and manifests when diagnosing an error.
- **Questions and bugs:** open a [GitHub issue](https://github.com/Liwei-DynamicsLab/ChronoRegNet/issues) with the command, package/dependency versions, error message and a small reproducible input. Our [issue template](.github/ISSUE_TEMPLATE/bug_report.md) lists the useful details.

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

We record dataset access separately from software installation. The generated examples need no external assets; paper workflows require the versioned inputs listed in their manifests. Check current asset availability, size and SHA-256 before selecting a paper workflow. See [data availability](docs/data_availability.md), [third-party notices](docs/third_party_notices.md) and the [reproduction manifest](reproduce/manifest.json).

## Citation and license

Please use [CITATION.cff](CITATION.cff) to cite the software. The manuscript is titled *ChronoRegNet links cellular circadian phase to continuous regulatory dynamics in single-cell multiomics*. A publication DOI will be added when assigned.

Our first-party code and documentation use the [MIT License](LICENSE). Upstream algorithms, reference databases and source datasets retain their respective terms.
