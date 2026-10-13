# Installation from a source checkout

We do not publish ChronoRegNet as a single package on PyPI yet. Install the
components you need from this repository. Each component has its own
`pyproject.toml`; do not assume that one installation provides the entire
ClockVAE-to-GRN workflow.

## ClockVAE and the small example

Use a 64-bit Python 3.10 or 3.11 interpreter. The package metadata declares
Python 3.10+, but a clean installation on every later version has not been
checked. From a clone of this repository, open a terminal at the root.

On Windows PowerShell:

```powershell
py -3.11 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install --upgrade pip
& .\.venv\Scripts\python.exe -m pip install ./packages/clockvae
& .\.venv\Scripts\python.exe -m pip check
& .\.venv\Scripts\python.exe examples/circular_pooling.py
```

On Linux or macOS:

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install ./packages/clockvae
python -m pip check
python examples/circular_pooling.py
```

Use the path to an installed supported interpreter if `py -3.11` or
`python3.11` is unavailable. The last command should print eight cell rows;
the first two have each other as circular neighbors and a pooled phase of
`0.00` h. See the [walkthrough](../examples/README.md). This checks pooling
only: its input phases are supplied, not inferred.

After installation, the package should also expose `clockvae-train`,
`clockvae-infer`, and `clockvae-pool`. Run each with `--help` before supplying
data. Their registered synthetic-array input contract is in
[input_contract.md](../packages/clockvae/input_contract.md). A full training
example with a redistributable small dataset is a separate release check.

PyTorch is a declared dependency. For a specific CUDA or CPU build, choose
the command for your operating system and compute platform from the
[official PyTorch installer](https://pytorch.org/get-started/locally/) and
install it in the same environment before installing ClockVAE. A successful
`pip check` does not establish GPU compatibility or scientific correctness.

## Candidate skeleton and CircaGRN

Use a separate environment for each workflow. The following paths install
the shared execution-support distribution from this checkout along with the
requested component:

```sh
python -m pip install ./packages/execution_support ./packages/skeleton
```

```sh
python -m pip install ./packages/execution_support ./packages/circagrn
```

Run these commands in different activated environments if both components
are needed. `circagrn-skeleton --help` and `chronoregnet-stage2 --help`
confirm that their command entry points were installed; they do not validate
an input set. The [Skeleton guide](../packages/skeleton/README.md) lists the
registered axes and optional FIMO, bedtools, genome, and motif requirements.
The [CircaGRN guide](../packages/circagrn/README.md) describes its transfer
manifest, skeleton, and training inputs. None of those external resources or
large datasets is bundled here.

## What is and is not verified

The repository includes package tests and render-only figure checks. The
eight-cell example has been executed against the reviewed pooling source.
The instructions above describe the declared installation route, but a fresh
dependency-resolving installation followed by a complete small-data
ClockVAE-to-GRN run has not yet passed. Keep the selected research results
separate from this packaging candidate until that check and input-access
review are complete. See the [reproducibility plan](REPRODUCIBILITY_PLAN.md).
