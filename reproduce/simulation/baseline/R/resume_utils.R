object_md5 <- function(value) {
  path <- tempfile("synthetic-signature-", fileext = ".rds")
  on.exit(unlink(path), add = TRUE)
  saveRDS(value, path, version = 3L)
  unname(tools::md5sum(path))
}

content_md5 <- function(paths) {
  labels <- names(paths)
  paths <- as.character(paths)
  if (any(!file.exists(paths))) {
    stop("cannot sign missing inputs: ", paste(paths[!file.exists(paths)], collapse = ", "))
  }
  normalized <- normalizePath(paths, mustWork = TRUE)
  value <- as.list(unname(tools::md5sum(normalized)))
  if (is.null(labels) || any(!nzchar(labels)) || anyDuplicated(labels)) {
    labels <- normalized
  }
  names(value) <- labels
  value
}

input_md5 <- content_md5

synthetic_code_paths <- function(root, relative_paths) {
  paths <- file.path(root, relative_paths)
  names(paths) <- paste0("code:", gsub("\\\\", "/", relative_paths))
  paths
}

build_artifact_signature <- function(
    stage, input_paths, parameters, schema_version = "2.0") {
  list(
    schema_version = schema_version,
    stage = stage,
    input_md5 = input_md5(input_paths),
    parameter_md5 = object_md5(parameters),
    parameters = parameters
  )
}

resume_artifact_if_valid <- function(
    outputs, signature_path, current_signature, resume) {
  if (!isTRUE(resume)) return(FALSE)
  output_labels <- names(outputs)
  outputs <- stats::setNames(as.character(outputs), output_labels)
  present <- file.exists(outputs)
  signature_present <- file.exists(signature_path)
  if (!any(present) && !signature_present) return(FALSE)
  if (!all(present) || !signature_present) {
    stop(
      "partial or unsigned outputs exist; preserve them for audit, then rerun ",
      "with resume=FALSE in an explicit output directory"
    )
  }
  saved <- readRDS(signature_path)
  if (!is.list(saved) || is.null(saved$build_signature) ||
      is.null(saved$output_md5)) {
    stop(
      "legacy or incomplete artifact signature; do not trust these outputs. ",
      "Use a new output directory or explicitly rerun with resume=FALSE"
    )
  }
  if (!identical(saved$build_signature, current_signature)) {
    stop(
      "existing outputs do not match the current inputs/configuration; ",
      "rerun with resume=FALSE or choose a new output directory"
    )
  }
  observed_output_md5 <- content_md5(outputs)
  if (!identical(saved$output_md5, observed_output_md5)) {
    stop(
      "existing output checksum mismatch; at least one artifact is truncated ",
      "or was modified after completion"
    )
  }
  TRUE
}

write_artifact_signature <- function(signature, path, outputs) {
  output_labels <- names(outputs)
  outputs <- stats::setNames(as.character(outputs), output_labels)
  if (!length(outputs) || any(!file.exists(outputs))) {
    stop("all outputs must exist before the completion signature is written")
  }
  envelope <- list(
    build_signature = signature,
    output_md5 = content_md5(outputs),
    completed_at_utc = format(Sys.time(), tz = "UTC", usetz = TRUE)
  )
  saveRDS(envelope, path, version = 3L)
  invisible(path)
}
