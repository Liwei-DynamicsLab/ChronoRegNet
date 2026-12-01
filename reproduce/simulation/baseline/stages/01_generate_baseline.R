stage_dir <- local({
  file_arg <- grep("^--file=", commandArgs(FALSE), value = TRUE)
  dirname(normalizePath(sub("^--file=", "", file_arg[1L])))
})
root <- dirname(stage_dir)
for (file in c(
    "cli_utils.R", "json_utils.R", "resume_utils.R",
    "baseline_scmultisim.R", "grn_definition.R",
    "scmultisim_baseline_generation.R")) {
  source(file.path(root, "R", file), encoding = "UTF-8")
}

args <- parse_named_args(
  commandArgs(trailingOnly = TRUE),
  allowed = c(
    "gene_names", "peak_names", "reference_grn", "tf_list", "output",
    "n_cells", "n_genes", "n_cell_types", "intrinsic_noise", "seed", "resume"
  ),
  required = c(
    "gene_names", "peak_names", "reference_grn", "tf_list", "output"
  ),
  defaults = list(
    n_cells = "400", n_genes = "500", n_cell_types = "4",
    intrinsic_noise = "0.8", seed = "42", resume = "true"
  )
)
n_cells <- as.integer(args$n_cells)
n_genes <- as.integer(args$n_genes)
n_cell_types <- as.integer(args$n_cell_types)
seed <- as.integer(args$seed)
intrinsic_noise <- validate_intrinsic_noise(args$intrinsic_noise)
if (anyNA(c(n_cells, n_genes, n_cell_types, seed)) ||
    min(n_cells, n_genes, n_cell_types) < 1L ||
    n_cell_types > n_cells) {
  stop("invalid numeric stage 01 arguments")
}
input_paths <- c(
  gene_names = require_file(args$gene_names, "gene names"),
  peak_names = require_file(args$peak_names, "peak names"),
  reference_grn = require_file(
    args$reference_grn, "SC-MO-GRN-DB TRRUST prior"
  ),
  tf_list = require_file(args$tf_list, "SCENIC+ allTF list")
)
output <- normalizePath(args$output, mustWork = FALSE)
dir.create(output, recursive = TRUE, showWarnings = FALSE)
paths <- list(
  baseline = file.path(output, "baseline.rds"),
  grn = file.path(output, "background_grn.csv"),
  region_to_gene = file.path(output, "scmultisim_region_to_gene.mtx"),
  manifest = file.path(output, "baseline_manifest.json"),
  signature = file.path(output, "baseline_signature.rds")
)
code_paths <- synthetic_code_paths(root, c(
  "stages/01_generate_baseline.R", "R/resume_utils.R",
  "R/baseline_scmultisim.R", "R/grn_definition.R",
  "R/scmultisim_baseline_generation.R"
))
signature <- build_artifact_signature(
  "01_generate_baseline", c(input_paths, code_paths),
  list(
    n_cells = n_cells, n_genes = n_genes,
    n_cell_types = n_cell_types, intrinsic_noise = intrinsic_noise,
    seed = seed, R = R.version.string,
    Matrix = as.character(utils::packageVersion("Matrix")),
    ape = as.character(utils::packageVersion("ape")),
    scMultiSim = as.character(utils::packageVersion("scMultiSim"))
  )
)
primary_outputs <- unlist(
  paths[c("baseline", "grn", "region_to_gene", "manifest")]
)
if (resume_artifact_if_valid(
    primary_outputs, paths$signature, signature, as_flag(args$resume))) {
  validate_scmultisim_baseline(readRDS(paths$baseline))
  message("Stage 01 already complete and checksum-validated: ", output)
  quit(save = "no", status = 0)
}

genes <- load_simulation_gene_names(input_paths[["gene_names"]], n_genes)
peaks <- load_reference_peak_names(input_paths[["peak_names"]])
tf_names <- load_tf_prior_names(input_paths[["tf_list"]])
reference <- read_sc_mo_grn_trrust(
  input_paths[["reference_grn"]], genes, tf_names
)
grn <- build_designed_grn(reference, genes, seed, tf_names = tf_names)
options <- build_scmultisim_options(
  grn_for_scmultisim(grn, genes), n_cells, n_genes, n_cell_types, seed,
  intrinsic_noise
)
simulation <- run_scmultisim_baseline(
  options, genes, peaks, n_cell_types, seed
)
saveRDS(simulation$baseline, paths$baseline, compress = FALSE)
utils::write.csv(
  grn, paths$grn, row.names = FALSE, fileEncoding = "UTF-8"
)
Matrix::writeMM(simulation$peak_gene_map, paths$region_to_gene)
write_json_utf8(list(
  stage = "01_generate_baseline",
  status = "complete",
  seed = seed,
  n_cells = n_cells,
  n_genes = n_genes,
  n_cell_types = n_cell_types,
  intrinsic_noise = intrinsic_noise,
  scMultiSim_version = simulation$package_version,
  dynamic_GRN_enabled = FALSE,
  grn_role = "background_equilibrium_only_not_final_ground_truth",
  internal_region_to_gene_exported = TRUE,
  peak_names_are_external_labels_not_genomic_remapping =
    TRUE,
  reference_prior =
    "SC-MO-GRN-DB:RN004_TextMining_TRRUST_Mouse_Nonspecific",
  tf_universe = "SCENIC+:allTFs_mm",
  input_md5 = input_md5(input_paths)
), paths$manifest)
write_artifact_signature(signature, paths$signature, primary_outputs)
message("Stage 01 complete: ", output)
