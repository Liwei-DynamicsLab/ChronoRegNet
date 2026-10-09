# Installable components

Each component has its own `pyproject.toml`. Keep their dependencies and execution environments separate until a combined installation has been verified.

| Component | Distribution | Purpose |
| --- | --- | --- |
| [ClockVAE](clockvae/README.md) | `chronoregnet-stage1` | Phase inference, uncertainty and circular pooling |
| [Execution support](execution_support/README.md) | `chronoregnet-runtime` | Output locking, failure records, file hashes and progress for Skeleton and CircaGRN |
| [Skeleton](skeleton/README.md) | `circagrn-skeleton` | Candidate TF-target support |
| [CircaGRN](circagrn/README.md) | `chronoregnet-stage2` | Continuous GRN inference, export and bootstrap |

These directory names describe user-facing functions. Stage1 and Stage2 remain the scientific order and the existing Python package names remain unchanged. See the [GRN component boundaries](../docs/grn_components.md) before using a package with the selected liver or benchmark inputs.
