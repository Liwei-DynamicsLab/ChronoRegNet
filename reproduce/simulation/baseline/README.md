# Generate the scMultiSim baseline

We generate `baseline.rds` as an intermediate of the Simulation 1 preparation
workflow. It contains the static RNA/ATAC background used before the periodic
mechanism and technical observation models. It is generated data, not an
original experimental dataset, and does not have to be uploaded with the code.

The entry is `stages/01_generate_baseline.R`. It builds a background reference
network, calls `scMultiSim::sim_true_counts`, restores the requested gene axis
and writes the baseline together with its region-to-gene map and signature.
The baseline does not contain the final time-varying regulatory ground truth.

## Required inputs and environment

| Argument | Input and role |
|---|---|
| `--gene_names` | Ordered gene-label text file from the simulation preparation; the loader retains the defined clock genes and fills a short list with synthetic labels |
| `--peak_names` | Ordered peak-label text file from the simulation preparation; labels do not establish a genomic mapping of scMultiSim's synthetic regions |
| `--reference_grn` | SC-MO-GRN-DB `RN004_TextMining_TRRUST_Mouse_Nonspecific.tsv`, with `Source`, `Target` and `Relationship` columns |
| `--tf_list` | SCENIC+ `allTFs_mm.txt`, one transcription factor per line |

The small input files are separate from `baseline.rds`. Their roles and current
reference identities are listed in [reference_inputs.json](reference_inputs.json).
Obtain the reference network from [SC-MO-GRN-DB](https://scmogrndb.psu.edu/)
and consult its [reference-network documentation](https://github.com/UzunLab/SC-MO-GRN-DB).
The mouse TF list is available from the [Aerts lab TF resource](https://resources.aertslab.org/cistarget/tf_lists/allTFs_mm.txt).
Retain the providers' terms and compare downloaded bytes with the registered
identities; a current upstream copy is not proof of historical byte identity.
The ordered gene and peak lists originate in the earlier project simulation
preparation; deriving a replacement list defines a new input selection. The
exact acquisition/export chain for these lists remains to be documented.

Use R with `Matrix`, `ape` and `scMultiSim`. The recorded baseline used
scMultiSim 1.6.0. Our preflight reports actual package versions, verifies the
`sim_true_counts` interface and checks its kinetic-parameter dataset. The
baseline-specific [environment.yml](environment.yml) supplies the general R
dependencies; follow the [official scMultiSim installation instructions](https://github.com/ZhangLabGT/scMultiSim)
to install the simulator separately before running the preflight. Record the
resolved version; the current upstream installer may not select historical
version 1.6.0.
It is not a complete dependency lock or a claim of a freshly tested simulator
installation.

## Run a new baseline

Run the following from the repository root after placing the four inputs in
`data/baseline-reference/`. The preflight does not simulate cells:

```sh
Rscript reproduce/simulation/baseline/stages/00_preflight.R --gene_names data/baseline-reference/gene_names.txt --peak_names data/baseline-reference/peak_names.txt --reference_grn data/baseline-reference/RN004_TextMining_TRRUST_Mouse_Nonspecific.tsv --tf_list data/baseline-reference/allTFs_mm.txt
```

The following is a full-size generation command, not an installation smoke
test. Run it only in a suitably sized environment and use a new output
directory. We have not executed it as part of this source migration.

```sh
Rscript reproduce/simulation/baseline/stages/01_generate_baseline.R --gene_names data/baseline-reference/gene_names.txt --peak_names data/baseline-reference/peak_names.txt --reference_grn data/baseline-reference/RN004_TextMining_TRRUST_Mouse_Nonspecific.tsv --tf_list data/baseline-reference/allTFs_mm.txt --output results/baseline-new --n_cells 20000 --n_genes 20000 --n_cell_types 4 --intrinsic_noise 0.8 --seed 42 --resume true
```

We use a balanced four-population discrete tree, 50 CIFs, CIF differentiation
fraction 0.8, CIF sigma 0.3, ATAC effect 0.6, no velocity and no scMultiSim
dynamic GRN. The maintained entry specifies intrinsic noise 0.8. The historical
manifest confirms seed 42, 20,000 cells, 20,000 genes, four cell types and
scMultiSim 1.6.0, but does not independently record that noise setting.

| Output | Purpose |
|---|---|
| `baseline.rds` | Sparse biological RNA/ATAC counts, axes, cell types and provenance |
| `background_grn.csv` | Background network supplied to scMultiSim |
| `scmultisim_region_to_gene.mtx` | Simulator region-to-gene map with aligned axes |
| `baseline_manifest.json` | Run parameters, package version and input identities |
| `baseline_signature.rds` | Source/input MD5 identities, parameter signature and output MD5 identities |

`--resume true` accepts existing output only when its recorded signature and
output checksums match. Use a new directory for any changed inputs or settings.
Before using newly generated data in downstream stages, inspect its axes and
scientific output and retain the required visualization evidence. This migrated
entry does not itself produce that full visual evidence bundle.

## Relation to the frozen manuscript inputs

This is the current maintained source chain, with executable expressions
preserved and leading host-specific comments removed. Its original-to-portable
identities are recorded in [source_derivation.json](source_derivation.json).
The old baseline manifest is less detailed than the maintained entry, and a
historical baseline source signature was not recovered in this audit. We do
not claim that a new run reproduces the historical RDS bytes.

The parent Simulation 1/2/3 configurations intentionally require the frozen
input hashes and, for the historical unnamed ATAC axis, the registered baseline
identity. A new baseline alone is not interchangeable with the other nine
frozen prerequisites. Prepare its matching mappings and downstream objects and
register a new run before proceeding; do not edit the frozen hashes to force
acceptance or overwrite the selected manuscript results.

## Bounded source tests

```sh
Rscript reproduce/simulation/baseline/tests/run_contracts.R
```

These tests check gene-axis restoration, reference-network handling, progress
instrumentation and signatures using small fixtures. They do not call the
simulator, deserialize the large baseline or certify full scientific generation.
