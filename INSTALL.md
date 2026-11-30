# Installation

We install ChronoRegNet as one Python package from a source checkout. The package contains ClockVAE, candidate-skeleton support, CircaGRN and shared execution utilities. Paper comparator environments and the R simulation generator are installed separately.

## Python environment

Use a supported Python interpreter in a fresh environment. The package declares Python 3.10 or later. Our isolated Windows CPU package validation used Python 3.11.4 and PyTorch 2.6.0+cpu. The [environment guide](envs/README.md) provides a Conda interpreter setup and the exact tested CPU constraints; those constraints are not a CUDA environment lock.

On Linux:

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install .
python -m pip check
chronoregnet --help
```

On Windows PowerShell:

```powershell
py -3.11 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install --upgrade pip
& .\.venv\Scripts\python.exe -m pip install .
& .\.venv\Scripts\python.exe -m pip check
& .\.venv\Scripts\chronoregnet.exe --help
```

Run these commands from the repository root. The explicit Windows executable paths avoid requiring a shell activation-policy change. Once installed, `python -m chronoregnet --help` provides the same entry point.

The commands above resolve dependencies within the declared ranges. To reproduce the recorded CPU dependency set, use the explicit PyTorch CPU installation and `-c envs/constraints-cpu.txt` instructions in [envs/README.md](envs/README.md).

## GPU execution

Install the PyTorch build matching the operating system and accelerator before installing ChronoRegNet. Use the [official PyTorch installer](https://pytorch.org/get-started/locally/) for supported combinations. Confirm that `torch.cuda.is_available()` is true in that environment. Successful import and dependency checks alone do not establish GPU workflow correctness.

## Motif-based candidate construction

A motif-based skeleton also needs external tools and resources, including FIMO, bedtools, a reference genome, motifs and peak–gene annotations. Follow the [skeleton tutorial](docs/tutorials/pooling_and_skeleton.md) and its registered input requirements. Use the Linux skeleton environment for this route; installing the Python package does not install a reference genome or validate an external toolchain.

## Conda distribution

[packaging/conda](packaging/conda/README.md) defines how to build and test a ChronoRegNet Conda package. [envs](envs) specifies runtime environments. A package recipe and an environment specification serve different purposes; no public channel installation command is claimed here before a channel release exists.

## Verify the installation

Follow [Quick start](docs/quickstart.md) for the small-data check. Use the same interpreter for installation and execution. Paper-scale fitting additionally requires the dataset and checkpoint records linked from [reproduce](reproduce/README.md). The [reproduction status](docs/reproducibility.md) distinguishes install checks, small fixtures and full scientific reruns.
