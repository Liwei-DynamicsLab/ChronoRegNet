# Shared execution runtime

Shared dependency for the selected [Stage2 engine](../../stage2/engine/README.md)
and [candidate-skeleton package](../../stage2/skeleton/README.md).
`progress.py` retains the existing project progress interface. `execution.py`
provides per-output process locks and exception handling; `failure.py` records
operational failure evidence. The packaged `palette.json` is an unchanged copy
of the project color contract.

No Stage1 model import is needed. Installation does not certify a training
environment or a scientific stage transition. Failure figures require attended
inspection. Process termination that prevents Python cleanup requires separate
recovery from retained logs.

The package name is `chronoregnet-runtime`; the import namespace is
`chronoregnet_runtime`. Install it with the consuming component. This runtime
does not expose the historical `circadian_model` model facade.
