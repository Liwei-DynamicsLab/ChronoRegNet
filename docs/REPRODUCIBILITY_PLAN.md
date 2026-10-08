# Reproducibility plan

The intended release has two routes: figure regeneration from frozen results, and end-to-end model inference/training. The selected Stage2 benchmark comparison renderer has reproduced its registered PNGs and quantitative tables in the reviewed local environment. This component check does not promote the complete figure route or the model route.

The Stage1 generic package and Stage2 components have passed local wheel and interface checks. The selected real-liver Stage1 training used a distinct frozen source version, and the portable liver-specific adapter remains incomplete. Device A supplies Stage1, candidate-skeleton and visualization evidence. Device B supplies Stage2 and benchmark execution authority. Do not substitute a Device A Stage2 copy for the executed Device B source.

Large data and trained models require a separate distribution decision after redistribution review. No DOI, accession or download endpoint has been invented. First-party licensing and third-party notices remain to be finalized. Full-input identity checks, portable configuration, clean Device B CUDA installation and a clone-based minimal reproduction are required before upload. Each benchmark method retains its own environment rather than sharing a single dependency lock.
