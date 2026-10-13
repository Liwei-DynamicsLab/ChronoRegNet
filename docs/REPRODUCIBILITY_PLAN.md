# Reproducibility plan

The intended release has two routes: figure regeneration from frozen results, and end-to-end model inference/training. The selected Stage2 benchmark comparison renderer has reproduced its registered PNGs and quantitative tables in the reviewed local environment. This component check does not promote the complete figure route or the model route.

The Stage1 generic package and Stage2 components have passed local wheel and interface checks. The selected real-liver Stage1 training used a distinct frozen source version, and the portable liver-specific adapter remains incomplete. The registered Stage1, candidate-skeleton, Stage2 and benchmark sources have distinct execution histories. Do not substitute a packaging candidate for the source that produced a frozen result.

Large data and trained models require a separate distribution decision after redistribution review. No DOI, accession or download endpoint has been invented. The first-party code and accompanying documentation use the [MIT License](../LICENSE); [third-party notices](THIRD_PARTY_NOTICES.md) record attribution and separate rights. A small [synthetic circular-pooling example](../examples/README.md) checks one component without private inputs. The [installation guide](INSTALLATION.md) now specifies the local source-install route but does not claim a completed clean dependency installation. Full-input identity checks, portable configuration, clean CUDA-enabled installation and end-to-end model reproduction remain required before public release. Each benchmark method retains its own environment rather than sharing a single dependency lock.

## Final small-data package check

After the repository layout, package dependencies and redistribution decisions
are settled, test from a fresh clone with a small synthetic paired RNA and
ATAC dataset that satisfies the published input contracts. In an isolated
environment, install the packages from this checkout, run ClockVAE training,
phase and uncertainty inference, circular pooling, candidate-skeleton
preflight and construction, CircaGRN input preflight and a bounded fit, then
export edges. Record commands, package versions, seeds, input and output
SHA-256 values, exit states and the required visualization evidence. Repeat
the check on a clean checkout without local research files or implicit path
dependencies. This check has not yet been performed and cannot be replaced by
the eight-cell pooling demonstration or figure rendering alone.
