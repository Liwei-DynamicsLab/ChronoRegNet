stage_dir <- local({
  file_arg <- grep("^--file=", commandArgs(FALSE), value = TRUE)
  dirname(normalizePath(sub("^--file=", "", file_arg[1L])))
})
root <- dirname(stage_dir)
source(file.path(root, "R", "cli_utils.R"), encoding = "UTF-8")
source(file.path(root, "R", "grn_definition.R"), encoding = "UTF-8")

args <- parse_named_args(
  commandArgs(TRUE),
  allowed = c("gene_names", "peak_names", "reference_grn", "tf_list"),
  required = c("gene_names", "peak_names", "reference_grn", "tf_list")
)
required_packages <- c("Matrix", "ape", "scMultiSim")
available <- vapply(required_packages, requireNamespace, logical(1), quietly = TRUE)
cat("R version: ", R.version.string, "\n", sep = "")
cat("R home: ", R.home(), "\n", sep = "")
cat("Library paths: ", paste(.libPaths(), collapse = " | "), "\n", sep = "")
for (package in required_packages) {
  version <- if (available[[package]]) {
    as.character(utils::packageVersion(package))
  } else {
    "MISSING"
  }
  cat(package, ": ", version, "\n", sep = "")
}

require_file(args$gene_names, "gene names")
require_file(args$peak_names, "peak names")
reference_path <- require_file(args$reference_grn, "SC-MO-GRN-DB TRRUST prior")
tf_path <- require_file(args$tf_list, "SCENIC+ allTF list")
tf_names <- load_tf_prior_names(tf_path)
reference_raw <- utils::read.delim(
  reference_path, header = TRUE, stringsAsFactors = FALSE, check.names = FALSE
)
required_columns <- c("Source", "Target", "Relationship")
missing <- setdiff(required_columns, names(reference_raw))
if (length(missing)) {
  stop("SC-MO-GRN-DB TRRUST file is missing: ", paste(missing, collapse = ", "))
}
if (!nrow(reference_raw)) stop("SC-MO-GRN-DB TRRUST prior is empty")
if (!all(available)) {
  stop("missing required R packages: ",
       paste(names(available)[!available], collapse = ", "))
}
formals_true_counts <- names(formals(scMultiSim::sim_true_counts))
if (!all(c("options", "return_summarized_exp") %in% formals_true_counts)) {
  stop("installed scMultiSim sim_true_counts API is incompatible")
}
scmultisim_data <- new.env(parent = emptyenv())
suppressWarnings(utils::data(
  "param_realdata.zeisel.imputed",
  package = "scMultiSim",
  envir = scmultisim_data
))
if (!exists("match_params", envir = scmultisim_data, inherits = FALSE)) {
  stop(
    "installed scMultiSim is missing the param_realdata.zeisel.imputed ",
    "dataset required by sim_true_counts"
  )
}
match_params <- get("match_params", envir = scmultisim_data, inherits = FALSE)
valid_match_params <- is.matrix(match_params) || is.data.frame(match_params)
valid_match_params <- valid_match_params && ncol(match_params) >= 3L &&
  all(vapply(seq_len(3L), function(index) {
    is.numeric(match_params[, index])
  }, logical(1)))
if (!valid_match_params) {
  stop("installed scMultiSim kinetic-parameter dataset is incompatible")
}
cat("SC-MO-GRN rows: ", nrow(reference_raw), "\n", sep = "")
cat("SCENIC+ TFs: ", length(tf_names), "\n", sep = "")
cat("synthetic generation preflight: PASS\n")