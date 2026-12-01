parse_named_args <- function(args, allowed, required = character(), defaults = list()) {
  result <- defaults
  i <- 1L
  while (i <= length(args)) {
    if (!startsWith(args[i], "--") || i == length(args)) stop("invalid argument: ", args[i])
    key <- sub("^--", "", args[i])
    if (!key %in% allowed) stop("unknown argument: --", key)
    result[[key]] <- args[i + 1L]
    i <- i + 2L
  }
  missing <- required[!vapply(required, function(key) !is.null(result[[key]]), logical(1))]
  if (length(missing)) stop("missing arguments: --", paste(missing, collapse = ", --"))
  result
}

as_flag <- function(value) tolower(as.character(value)) %in% c("1", "true", "yes", "y")

script_directory <- function() {
  source_file <- tryCatch(sys.frame(1L)$ofile, error = function(e) NULL)
  if (!is.null(source_file)) return(dirname(normalizePath(source_file)))
  file_arg <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)
  if (length(file_arg)) return(dirname(normalizePath(sub("^--file=", "", file_arg[1L]))))
  getwd()
}

require_file <- function(path, label) {
  if (!file.exists(path)) stop(label, " not found: ", path)
  normalizePath(path, mustWork = TRUE)
}
