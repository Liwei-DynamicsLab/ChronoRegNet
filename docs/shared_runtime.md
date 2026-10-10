# Shared components

This directory contains local source candidates and their provenance, not an installed public package. The original `CODE_REVIEW*.tsv` files record the earlier English/syntax screen. Later content reviews and changes are recorded separately; an original hash is not overwritten to disguise a modification.

The `circadian_model` candidate provides configuration descriptions, command construction, source inventories, manifests, and progress reporting. Its model defaults and import layout still require reconciliation with the executed Stage1 and Stage2 versions. Do not use the facade's historical defaults as the paper's final execution recipe.

Source verification, command formatting, symbol classification, and progress validation received local fixes in the root/shared review. These changes are limited to the candidate copy and have not been deployed to the frozen execution environment. Full source assembly, model configuration, and dependency closure remain pending.

The figure-specific scripts under `visualization/` will be reviewed with biological validation or the manuscript figure group. They are not accepted merely because they were initially filed under `shared`.

See [release conventions](RELEASE_CONVENTIONS.md) for current colors, six-method ordering, missing-value handling, evidence, and publication boundaries. Frozen source archives and recorded figure inputs remain unchanged.
