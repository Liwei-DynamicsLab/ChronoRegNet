# Environment validation scope

We distinguish a working software path from a validated scientific analysis.
The following additional checks use invented inputs and leave the selected paper
results unchanged.

| Check | Executed scope | Boundary |
|---|---|---|
| CUDA tensor operations | PyTorch 2.6.0 with CUDA 12.4: matrix operations, backward pass, synchronization and finite gradients | Existing environment capability; not a clean CUDA installation test |
| CUDA application paths | ClockVAE inference on 96 invented cells; four GRN units with two training epochs each | Not formal training, a performance benchmark, or a CPU/GPU numerical equivalence claim |
| External motif adapters | `filter_meme`, bedtools FASTA extraction, FIMO execution and hit parsing; an invented matching peak and a negative control | bedtools 2.31.1 and FIMO 5.3.0; does not certify a fresh installation of the MEME 5.5 environment specification or a full-genome analysis |
| Bootstrap implementation | Two complete A+B refits, two epochs each, four pooling-disjoint blocks from one invented-cell unit | Exercises resampling and finite outputs; two replicates do not establish statistical stability |

For a formal run, we still require the selected data and reference checksums,
the exact fit configuration, and the corresponding scientific acceptance checks.
Formal bootstrap blocks must respect the pooling source-cell overlap constraint;
the short engineering example does not determine an appropriate replicate count
or biological confidence threshold.

The constructed Conda archive passed a new 148-package Windows CPU installation
with Python 3.11.14 and PyTorch 2.15.0. All 53 installed Python source files matched
the repository. Imports, CLI, numerical checks and the full small example passed;
six diagnostic images were visually reviewed. The original Windows activation
and sandbox wrapper retained exit 1, so we distinguish these successful tests
from an unadapted build-command pass. See [the recipe](../packaging/conda/README.md).
We do not advertise a public Conda channel until an artifact is published there.
