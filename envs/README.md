# Environments

We keep the core Python environment separate from the external motif tools and the comparator environments.

| File | Purpose | Verification scope |
|---|---|---|
| `core.yml` | Create a Python 3.11 environment for ChronoRegNet | Interpreter specification; install the package below |
| `constraints-cpu.txt` | Exact dependency versions from the isolated Windows CPU validation | Use with the PyTorch CPU wheel command below |
| `skeleton.yml` | Linux environment with FIMO (MEME Suite) and bedtools | Specification; the external motif pipeline is not covered by the Python smoke test |

From the repository root, create and activate the environment:

```sh
conda env create -f envs/core.yml
conda activate chronoregnet
python -m pip install --upgrade pip
python -m pip install --no-deps torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -c envs/constraints-cpu.txt .
python -m pip check
chronoregnet --help
```

The first install selects only the CPU wheel from PyTorch. The next command resolves the package and its dependencies from the standard Python package index. Run both commands before importing PyTorch. This CPU setup targets Windows and Linux. It does not configure a CUDA environment. For GPU installation, choose a compatible build using the [PyTorch installer](https://pytorch.org/get-started/locally/) and do not apply the CPU-specific constraints file.

The constraints file pins the validation environment; it is not an assertion that every listed version is required by the algorithm. The supported dependency ranges are in `pyproject.toml`. Comparator and R simulation environments are documented under `reproduce/`; they are not installed into this core environment.

See [validation scope](VALIDATION.md) for the additional CUDA, external motif and
bootstrap engineering checks and their limits.
