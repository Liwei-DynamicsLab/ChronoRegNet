# Example data

We provide one [1,000-cell synthetic example](tiny_multiome/README.md) with an
input generator and a model-running script. It requires no external datasets.

| File | Purpose |
| --- | --- |
| `tiny_multiome/generate.py` | Generate aligned RNA, gene activity, metadata and candidate-network inputs |
| `tiny_multiome/run.py` | Run phase training, inference, pooling and a small GRN workflow |
| `tiny_multiome/README.md` | Describe the inputs, commands and example settings |

Install the package using [INSTALL.md](../INSTALL.md), then follow the
[quick start](../docs/quickstart.md). Generated inputs and model outputs are
written to the local output directory selected by the user.
