# Selected Stage1 benchmark and reproduction status

| Method | Selected result | Reproduction boundary |
|---|---|---|
| ClockVAE | Frozen-checkpoint inference in the historical benchmark; independent per-size refits in Figure S2g | The selected scale figure uses sampled-ZT supervision and fit-plus-inference timing. The assembled public package reproduces the plot from frozen data, not the four training runs. Full method execution remains unvalidated. |
| Tempo | Standardized CPU rerun, identical to the four registered prediction files | Native evidence failed for 60 and 600 cells; their intermediate posterior results are exploratory |
| Cyclum | Author-selected final model refitted for 500 epochs | Current figures use the refit; the original untrained final-model output is historical |
| CYCLOPS | Project PyTorch reimplementation used in the frozen experiment | It is not the original Julia execution route |

`../methods/<method>/configs/selection.json` records the selected version.
The scientific release remains on hold pending the exact-prior provenance and
publication decision described here and in [the prior record](../priors/README.md).
Technical figure QA does not lift that restriction.
Method-specific large inputs and outputs are referenced through the submission
archive rather than duplicated in the Git repository. A public data release
has not yet been assigned.

All three non-ClockVAE adapters use the archived 17-gene table for
post-prediction orientation; Tempo also uses its phase locations during fitting.
The exact phase values and 1/1.5/2 orientation weights have no recoverable
external provenance. See [the prior record](../priors/README.md). These values
must not be presented as an official method prior.

The figure manifest records the selection driver `apply_selection.py` with
SHA-256 `e36c2caf37f6e1d5aaeca0d027d6eb9cbdfa3e86b4358ddc1eb54de6f1689707`.
The currently available script has SHA-256
`414782a1e6b828d8839ac6b58233d30d4f7efc192f4e8990f91d0cce25f50a7c`.
The recorded version has not been recovered, so regeneration from the selection
step is not certified. The selected source table and rendered figure retain
their registered hashes; the frozen manifest is unchanged.

A separately prepared campaign follows the official Tempo, Cyclum and original
Julia CYCLOPS routes with traceable reference tables. It has no accepted result
in this release and does not supersede the selected versions above. New results
require an explicit author comparison and decision before replacement.

The historical adapters and observed environment records are useful for
auditing the frozen experiment. They are not a complete clean-install recipe:
third-party release checks, method dependency installation, data access and the
prior publication decision remain open. Do not infer end-to-end reproducibility
from a successful command-line help check or a small unit fixture.

New full benchmark campaigns require their registered
protocol, input versions and method environments; this documentation does not authorize a rerun.

The selected [Figure S2g package](../figures/selected_input_scale/README.md)
contains the author-selected three-panel plot and 16-row source table. It is
not an equal-supervision comparison: only ClockVAE's new refits used sampled
ZT. Earlier four-panel files and their source table remain historical.
