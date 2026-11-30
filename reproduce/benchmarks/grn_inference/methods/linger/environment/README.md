# LINGER-scNN environment

The archived comparison used LingerGRN 1.110's mouse/mm10 `scNN` workflow under WSL2/Linux with Python 3.10.20, PyTorch 2.1.2+cu118, and bedtools 2.31.1. The 28 registered tasks ran on CPU. These are observed versions from the historical run, recorded in [observed_environment.json](observed_environment.json); the CUDA-enabled PyTorch build does not imply GPU execution.

The historical task runner applied a task-local compatibility overlay for an upstream missing `seed_value` alias and SHAP background sampling with fewer than 50 pseudobulk profiles. It did not change site-packages. Neither that runner nor the upstream LingerGRN source is included in this tracked repository.

The mm10 workflow requires the official `provide_data.tar.gz` archive, including `genome_map_homer.txt`, `TSS_mm10.txt`, and `Match_TF_motif_Mus_musculus.txt`. Expected sizes and SHA-256 hashes are in [reference_resources.json](../data/reference_resources.json). The archive, raw paired RNA/ATAC inputs, and native results are not distributed here; see the [data manifest](../data/manifest.json). Redistribution rights remain unresolved.

This folder does not provide an installable environment specification or a dependency lock. A clean installation and complete benchmark rerun have not been validated from this checkout.
