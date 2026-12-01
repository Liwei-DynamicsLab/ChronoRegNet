parse_generation_sources <- function(code) {
  files <- list.files(code, pattern = "\\.R$", recursive = TRUE, full.names = TRUE)
  if (!length(files)) stop("No R source files were found")
  required <- c("mainline_generation.R", "waveform_candidate.R", "run_generation.R",
    file.path("generator", "R", c("baseline_scmultisim.R", "grn_definition.R",
      "periodic_edge_dynamics.R", "technical_count_observation.R", "atac_observation.R",
      "validation.R", "observation_qc.R", "io_utils.R", "export_ground_truth.R", "export_stage2.R")))
  if (any(!file.exists(file.path(code, required)))) stop("A required waveform source module is missing")
  for (file in files) parse(file, keep.source = FALSE)
  files
}

check_source_main <- function(args = commandArgs(TRUE)) {
  if (length(args) != 1L) stop("Usage: check_source.R OUTPUT_ROOT")
  root <- normalizePath(args[[1L]], winslash = "/", mustWork = TRUE)
  script <- sub("^--file=", "", commandArgs(FALSE)[grepl("^--file=", commandArgs(FALSE))])
  code <- dirname(normalizePath(script, winslash = "/", mustWork = TRUE))
  files <- parse_generation_sources(code)
  packages <- c("Matrix", "jsonlite", "digest")
  if (any(!vapply(packages, requireNamespace, logical(1), quietly = TRUE))) stop("A required R package is missing")
  out <- file.path(root, "preflight")
  target <- file.path(out, "source_parse.json")
  if (file.exists(target)) stop("Preserve the existing source parse record")
  dir.create(out, showWarnings = FALSE, recursive = TRUE)
  jsonlite::write_json(list(status = "PASS", scope = "R source parsing and dependency availability only",
    parsed_R_files = length(files), R_version = R.version.string,
    package_versions = setNames(lapply(packages, function(x) as.character(packageVersion(x))), packages),
    full_generation_started = FALSE, model_training_started = FALSE), target,
    auto_unbox = TRUE, pretty = TRUE)
  cat("R_SOURCE_PARSE_PASS\n")
}

if (sys.nframe() == 0L) check_source_main()
