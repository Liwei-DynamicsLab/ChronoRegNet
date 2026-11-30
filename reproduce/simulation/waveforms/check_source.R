args <- commandArgs(TRUE)
if (length(args) != 1L) stop("Usage: check_source.R RUN_ROOT")
root <- normalizePath(args[[1L]], winslash = "/", mustWork = TRUE)
files <- list.files(file.path(root, "code"), pattern = "\\.R$", recursive = TRUE, full.names = TRUE)
for (file in files) parse(file, keep.source = FALSE)
packages <- c("Matrix", "jsonlite", "digest")
if (any(!vapply(packages, requireNamespace, logical(1), quietly = TRUE))) stop("A required R package is missing")
out <- file.path(root, "preflight")
dir.create(out, showWarnings = FALSE, recursive = TRUE)
target <- file.path(out, "source_parse.json")
if (file.exists(target)) stop("Preserve the existing source parse record")
jsonlite::write_json(list(status = "PASS", parsed_R_files = length(files),
  R_version = R.version.string,
  package_versions = setNames(lapply(packages, function(x) as.character(packageVersion(x))), packages),
  full_generation_started = FALSE, model_training_started = FALSE), target,
  auto_unbox = TRUE, pretty = TRUE)
cat("R_SOURCE_PARSE_PASS\n")
