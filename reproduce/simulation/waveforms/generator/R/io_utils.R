numpy_dtype_spec <- function(dtype) {
  switch(
    match.arg(dtype, c("float32", "float64", "int32", "bool")),
    float32 = c("'<f4'", 4L),
    float64 = c("'<f8'", 8L),
    int32 = c("'<i4'", 4L),
    bool = c("'|b1'", 1L)
  )
}

write_npy_header <- function(con, dims, dtype) {
  dims <- as.integer(dims)
  if (length(dims) == 1L) {
    shape <- sprintf("(%d,)", dims)
  } else if (length(dims) == 2L) {
    shape <- sprintf("(%d, %d)", dims[1L], dims[2L])
  } else {
    stop("NPY export supports only vectors and matrices")
  }
  spec <- numpy_dtype_spec(dtype)
  header <- sprintf(
    "{'descr': %s, 'fortran_order': False, 'shape': %s, }",
    spec[1L], shape
  )
  padding <- (64L - ((10L + nchar(header, type = "bytes") + 1L) %% 64L)) %% 64L
  header <- paste0(header, strrep(" ", padding), "\n")
  writeBin(as.raw(c(0x93, 0x4e, 0x55, 0x4d, 0x50, 0x59, 1, 0)), con)
  writeBin(as.integer(nchar(header, type = "bytes")), con, size = 2L, endian = "little")
  writeChar(header, con, eos = NULL, useBytes = TRUE)
  invisible(as.integer(spec[2L]))
}

write_npy <- function(x, path, dtype = c("float32", "float64", "int32", "bool")) {
  dtype <- match.arg(dtype)
  dims <- dim(x)
  if (is.null(dims)) {
    dims <- length(x)
    flat <- as.vector(x)
  } else if (length(dims) == 2L) {
    flat <- as.vector(t(x))
  } else {
    stop("write_npy supports only vectors and matrices")
  }
  con <- file(path, "wb")
  on.exit(close(con))
  element_size <- write_npy_header(con, dims, dtype)
  if (dtype == "bool") writeBin(as.raw(as.integer(flat)), con)
  else if (dtype == "int32") writeBin(as.integer(flat), con, size = 4L, endian = "little")
  else writeBin(as.double(flat), con, size = element_size, endian = "little")
  invisible(path)
}

write_npy_features_by_cells <- function(
    x, path, dtype = c("float32", "float64"), chunk_cells = 250L,
    transform = NULL) {
  dtype <- match.arg(dtype)
  if (length(dim(x)) != 2L) stop("x must be a features x cells matrix")
  chunk_cells <- as.integer(chunk_cells)
  if (is.na(chunk_cells) || chunk_cells < 1L) {
    stop("chunk_cells must be a positive integer")
  }
  con <- file(path, "wb")
  on.exit(close(con))
  element_size <- write_npy_header(con, c(ncol(x), nrow(x)), dtype)
  chunks <- split(
    seq_len(ncol(x)),
    ceiling(seq_len(ncol(x)) / chunk_cells)
  )
  for (cells in chunks) {
    block <- as.matrix(x[, cells, drop = FALSE])
    if (!is.null(transform)) block <- transform(block, cells)
    if (!identical(dim(block), c(nrow(x), length(cells))) ||
        any(!is.finite(block))) {
      stop("NPY chunk transform returned an invalid matrix")
    }
    writeBin(
      as.double(as.vector(block)), con, size = element_size,
      endian = "little"
    )
  }
  invisible(path)
}

write_json_utf8 <- function(value, path) {
  if (!requireNamespace("jsonlite", quietly = TRUE)) stop("jsonlite is required")
  jsonlite::write_json(value, path, auto_unbox = TRUE, pretty = TRUE, null = "null")
  invisible(path)
}
