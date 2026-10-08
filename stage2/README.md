# Stage2: continuous GRN inference

The selected source packages implement candidate-edge construction, technical
correction, periodic GRN inference, edge export and constrained bootstrap refits.
They are release candidates assembled from the reviewed implementation. They
have not replaced the frozen benchmark or liver execution snapshots.

| Directory | Package | Purpose |
|---|---|---|
| [engine](engine/README.md) | `chronoregnet-stage2` | Input checks, Module A correction, Module B fitting, export, bootstrap and interruption recovery |
| [skeleton](skeleton/README.md) | `circagrn-skeleton` | Result-blind TF-target candidate support from motif or registered matrix evidence |
| [../shared/runtime](../shared/runtime/README.md) | `chronoregnet-runtime` | Progress, process locks and operational failure evidence |

Install the runtime together with the required component; dependency declarations
are in each package's `pyproject.toml`. The older `review_candidates` tree remains
internal provenance and is excluded from public staging.

Stage2 training, bootstrap and benchmark evaluation run on Device B. Motif-based
skeleton construction runs on Device A WSL with FIMO and bedtools. Device A CPU
packaging and input-contract checks do not certify a Device B CUDA environment.

The prior source audit recorded 74 passing tests across the Stage2 review scope,
a Device A isolated CPU installation, and a small command chain in the existing
Device B CUDA environment. These counts describe that audit, not a new test run
of this directory. Device B clean CUDA installation remains unverified because
the new isolated Python executable was denied access. The dependency version
bounds are not a fully resolved environment lock.

The current handoff requires registered cell identities, phase concentration
and KNN membership. The audited historical synthetic K=30 input does not satisfy
the current non-overlapping-source block-bootstrap contract. Use the relevant
frozen experiment recipe for historical reproduction; do not silently substitute
this package or reinterpret historical uncertainty fields. See the engine
documentation for these boundaries and the required visual evidence.

Full release acceptance still requires dependency locks, Device B clean CUDA
verification, input/data distribution clearance and final scientific version
selection for the biological-validation workflow.
