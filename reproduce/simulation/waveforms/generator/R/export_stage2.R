stage2_barcodes <- function(dataset) {
  validate_dataset_dimensions(dataset)
  barcodes <- as.character(dataset$cell_metadata$cell_id)
  if (length(barcodes) != ncol(dataset$rna_counts) || anyNA(barcodes) ||
      any(!nzchar(barcodes)) || anyDuplicated(barcodes)) {
    stop("cell_id must be non-empty, unique, and aligned with the cell axis")
  }
  barcodes
}

stage2_rna_matrix <- function(dataset) {
  matrix <- if (!is.null(dataset$stage2_rna_counts)) {
    dataset$stage2_rna_counts
  } else {
    dataset$rna_counts
  }
  if ((!inherits(matrix, "Matrix") && !is.matrix(matrix)) ||
      !identical(dim(matrix), dim(dataset$rna_counts)) ||
      any(!is.finite(matrix)) || any(matrix < 0)) {
    stop("Stage2 RNA must be finite, non-negative, and axis-aligned")
  }
  matrix
}

stage2_clock_genes <- function(dataset) {
  if (exists("stage1_anchor_genes_definition", mode = "function")) {
    return(stage1_anchor_genes_definition())
  }
  unique(as.character(unlist(
    dataset$generator_metadata$clock_input$genes, use.names = FALSE
  )))
}

stage2_gene_phase_table <- function(dataset) {
  phase_h <- rep(NA_real_, length(dataset$gene_names))
  phase_source <- rep("not_defined", length(dataset$gene_names))
  clock <- dataset$generator_metadata$clock_input
  clock_phase <- as.numeric(unlist(clock$phase_h, use.names = FALSE))
  clock_names <- names(unlist(clock$phase_h))
  clock_genes <- as.character(unlist(clock$genes, use.names = FALSE))
  if (!length(clock_names) && length(clock_genes) == length(clock_phase)) {
    clock_names <- clock_genes
  }
  if (length(clock_names) == length(clock_phase)) {
    index <- match(clock_names, dataset$gene_names)
    valid <- !is.na(index) & is.finite(clock_phase)
    phase_h[index[valid]] <- clock_phase[valid] %% 24
    phase_source[index[valid]] <- "fixed_exogenous_circadian_pacemaker"
  }
  data.frame(
    gene = dataset$gene_names,
    phase_h = phase_h,
    phase_rad = phase_h * 2 * pi / 24,
    phase_source = phase_source,
    is_clock_gene = dataset$gene_names %in% stage2_clock_genes(dataset),
    gene_index_0based = seq_along(dataset$gene_names) - 1L,
    stringsAsFactors = FALSE
  )
}

stage2_peak_table <- function(peak_names) {
  peak_names <- as.character(peak_names)
  parsed <- utils::strcapture(
    "^(.+?)(?:-|:)([0-9]+)-([0-9]+)$", peak_names,
    proto = data.frame(chr = character(), start = integer(), end = integer()),
    perl = TRUE
  )
  missing <- is.na(parsed$chr) | is.na(parsed$start) | is.na(parsed$end)
  if (any(missing)) {
    index <- which(missing)
    parsed$chr[index] <- "chr1"
    parsed$start[index] <- (index - 1L) * 1000L
    parsed$end[index] <- parsed$start[index] + 500L
  }
  data.frame(
    peak_index = seq_along(peak_names),
    peak_index_0based = seq_along(peak_names) - 1L,
    peak_name = peak_names,
    chr = parsed$chr,
    start = as.integer(parsed$start),
    end = as.integer(parsed$end),
    mid = as.integer((parsed$start + parsed$end) / 2),
    stringsAsFactors = FALSE
  )
}

stage2_positive_edge_functions <- function(dataset) {
  gt <- dataset$grn_gt_positive
  required <- c(
    "cell_type", "regulator", "target", "beta0", "beta_cos", "beta_sin"
  )
  missing <- setdiff(required, names(gt))
  if (length(missing)) {
    stop("canonical positive GT is missing: ", paste(missing, collapse = ", "))
  }
  amplitude <- sqrt(gt$beta_cos^2 + gt$beta_sin^2)
  phase_rad <- ifelse(
    amplitude > 1e-12, atan2(gt$beta_sin, gt$beta_cos) %% (2 * pi), NA_real_
  )
  data.frame(
    cell_type = as.character(gt$cell_type),
    regulator_name = as.character(gt$regulator),
    target_name = as.character(gt$target),
    base_weight = as.numeric(gt$beta0),
    amplitude = amplitude,
    phase_h = phase_rad * 24 / (2 * pi),
    beta0 = as.numeric(gt$beta0),
    beta_cos = as.numeric(gt$beta_cos),
    beta_sin = as.numeric(gt$beta_sin),
    is_dynamic_edge = amplitude > 1e-12,
    function_formula = paste0(
      "beta0 + beta_cos*cos(2*pi*time_h/24) + ",
      "beta_sin*sin(2*pi*time_h/24)"
    ),
    stringsAsFactors = FALSE
  )
}

stage2_snapshot_paths <- function(out_dir, time_h = 0:23) {
  setNames(
    file.path(out_dir, sprintf("grn_snapshot_%03d.csv", seq_along(time_h))),
    paste0("grn_snapshot_", sprintf("%03d", seq_along(time_h)))
  )
}

stage2_raw_output_paths <- function(
    out_dir, include_normalized = TRUE, snapshot_time_h = 0:23) {
  core <- c(
    rna_matrix = "rna_matrix.mtx",
    rna_counts_raw = "rna_counts_raw.npy",
    atac_matrix = "atac_matrix.mtx",
    rna_gene_names = "rna_gene_names.csv",
    atac_peak_names = "atac_peak_names.csv",
    peaks_bed = "peaks.bed",
    gene_names_txt = "gene_names.txt",
    gene_names_csv = "gene_names.csv",
    peak_names_txt = "peak_names.txt",
    peak_names_csv = "peak_names.csv",
    rna_barcodes = "rna_barcodes.txt",
    atac_barcodes = "atac_barcodes.txt",
    cell_metadata = "cell_metadata.csv",
    phase_h = "phase_h.npy",
    gene_phase_info = "gene_phase_info.csv",
    clock_gene_phases = "clock_gene_phases.csv",
    grn_dynamic = "grn_dynamic.csv",
    grn_snapshot_index = "grn_snapshot_index.csv",
    simulation_params = "simulation_params.json",
    file_manifest = "file_manifest.csv"
  )
  paths <- c(file.path(out_dir, core), stage2_snapshot_paths(out_dir, snapshot_time_h))
  names(paths)[seq_along(core)] <- names(core)
  if (isTRUE(include_normalized)) {
    paths <- c(
      paths,
      rna_log1p_norm = file.path(out_dir, "rna_log1p_norm.npy"),
      atac_log1p = file.path(out_dir, "atac_log1p.npz")
    )
  }
  paths
}

stage2_sparse_npz_available <- function() {
  nzchar(Sys.which("zip")) || nzchar(Sys.which("powershell"))
}

write_npy_string_scalar <- function(value, path) {
  value <- enc2utf8(as.character(value))
  if (length(value) != 1L || is.na(value) || !nzchar(value)) {
    stop("NPY string scalar must be one non-empty string")
  }
  width <- nchar(value, type = "bytes")
  header <- sprintf(
    "{'descr': '|S%d', 'fortran_order': False, 'shape': (), }", width
  )
  padding <- (64L - ((10L + nchar(header, type = "bytes") + 1L) %% 64L)) %% 64L
  header <- paste0(header, strrep(" ", padding), "\n")
  con <- file(path, "wb")
  on.exit(close(con))
  writeBin(as.raw(c(0x93, 0x4e, 0x55, 0x4d, 0x50, 0x59, 1, 0)), con)
  writeBin(
    as.integer(nchar(header, type = "bytes")), con,
    size = 2L, endian = "little"
  )
  writeChar(header, con, eos = NULL, useBytes = TRUE)
  writeChar(value, con, eos = NULL, useBytes = TRUE)
  invisible(path)
}

archive_npz_members <- function(members, path) {
  zip_command <- Sys.which("zip")
  if (nzchar(zip_command)) {
    if (file.exists(path)) unlink(path)
    status <- utils::zip(
      zipfile = normalizePath(path, winslash = "/", mustWork = FALSE),
      files = normalizePath(members, winslash = "/", mustWork = TRUE),
      flags = "-j9X", zip = zip_command
    )
    if (!identical(status, 0L)) stop("zip failed while creating ATAC NPZ")
    return(invisible(path))
  }
  powershell <- Sys.which("powershell")
  if (!nzchar(powershell)) {
    stop("atac_log1p.npz requires either zip or powershell")
  }
  zip_path <- paste0(path, ".zip")
  escaped_members <- gsub("'", "''", normalizePath(
    members, winslash = "/", mustWork = TRUE
  ), fixed = TRUE)
  escaped_zip <- gsub("'", "''", normalizePath(
    zip_path, winslash = "/", mustWork = FALSE
  ), fixed = TRUE)
  command <- paste0(
    "Compress-Archive -LiteralPath ",
    paste0("'", escaped_members, "'", collapse = ","),
    " -DestinationPath '", escaped_zip,
    "' -CompressionLevel Optimal -Force"
  )
  status <- system2(
    powershell,
    c("-NoProfile", "-NonInteractive", "-Command", shQuote(command)),
    stdout = TRUE, stderr = TRUE
  )
  if (!file.exists(zip_path) || !isTRUE(file.rename(zip_path, path))) {
    stop(
      "PowerShell failed while creating ATAC NPZ: ",
      paste(status, collapse = "\n")
    )
  }
  invisible(path)
}

write_stage2_sparse_npz <- function(x, path) {
  if (!stage2_sparse_npz_available()) {
    stop("atac_log1p.npz requires either zip or powershell")
  }
  csr <- methods::as(x, "RsparseMatrix")
  if (!inherits(csr, "dgRMatrix")) {
    stop("ATAC normalization did not produce a numeric CSR matrix")
  }
  member_dir <- tempfile("scipy-csr-npz-")
  dir.create(member_dir)
  on.exit(unlink(member_dir, recursive = TRUE, force = TRUE), add = TRUE)
  members <- file.path(
    member_dir,
    c("data.npy", "indices.npy", "indptr.npy", "shape.npy", "format.npy")
  )
  write_npy(as.numeric(csr@x), members[[1L]], "float32")
  write_npy(as.integer(csr@j), members[[2L]], "int32")
  write_npy(as.integer(csr@p), members[[3L]], "int32")
  write_npy(as.integer(c(nrow(csr), ncol(csr))), members[[4L]], "int32")
  write_npy_string_scalar("csr", members[[5L]])
  archive_npz_members(members, path)
  if (!file.exists(path) || file.info(path)$size <= 0) {
    stop("R did not create a non-empty ATAC NPZ")
  }
  invisible(path)
}

export_stage2_grn_views <- function(dataset, out_dir, snapshot_time_h = 0:23) {
  edge_functions <- stage2_positive_edge_functions(dataset)
  utils::write.csv(
    edge_functions, file.path(out_dir, "grn_dynamic.csv"),
    row.names = FALSE, fileEncoding = "UTF-8", na = ""
  )
  reg_index <- match(edge_functions$regulator_name, dataset$gene_names) - 1L
  target_index <- match(edge_functions$target_name, dataset$gene_names) - 1L
  if (anyNA(reg_index) || anyNA(target_index)) {
    stop("Stage2 GRN contains genes outside the RNA gene axis")
  }
  snapshot_paths <- stage2_snapshot_paths(out_dir, snapshot_time_h)
  snapshot_index <- data.frame(
    snapshot_index = seq_along(snapshot_time_h),
    snapshot_index_0b = seq_along(snapshot_time_h) - 1L,
    zt_time_h = as.numeric(snapshot_time_h),
    filename = basename(snapshot_paths),
    stringsAsFactors = FALSE
  )
  for (i in seq_along(snapshot_time_h)) {
    time_h <- snapshot_time_h[[i]]
    theta <- 2 * pi * time_h / 24
    snapshot <- data.frame(
      cell_type = edge_functions$cell_type,
      regulator = edge_functions$regulator_name,
      target = edge_functions$target_name,
      regulator_idx_0based = as.integer(reg_index),
      target_idx_0based = as.integer(target_index),
      zt_time_h = time_h,
      effect = edge_functions$beta0 +
        edge_functions$beta_cos * cos(theta) +
        edge_functions$beta_sin * sin(theta),
      stringsAsFactors = FALSE
    )
    utils::write.csv(
      snapshot, snapshot_paths[[i]], row.names = FALSE,
      fileEncoding = "UTF-8"
    )
  }
  utils::write.csv(
    snapshot_index, file.path(out_dir, "grn_snapshot_index.csv"),
    row.names = FALSE, fileEncoding = "UTF-8"
  )
  invisible(c(
    grn_dynamic = file.path(out_dir, "grn_dynamic.csv"),
    grn_snapshot_index = file.path(out_dir, "grn_snapshot_index.csv"),
    snapshot_paths
  ))
}

export_stage2_raw <- function(
    dataset, out_dir, include_normalized = TRUE, chunk_cells = 250L,
    snapshot_time_h = 0:23) {
  barcodes <- stage2_barcodes(dataset)
  include_normalized <- isTRUE(include_normalized)
  chunk_cells <- as.integer(chunk_cells)
  if (include_normalized && !stage2_sparse_npz_available()) {
    stop(paste0(
      "normalized Stage2 compatibility export requires a zip utility or ",
      "Windows PowerShell"
    ))
  }
  dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
  paths <- stage2_raw_output_paths(
    out_dir, include_normalized, snapshot_time_h
  )
  stage2_rna <- stage2_rna_matrix(dataset)
  rna_export <- Matrix::t(stage2_rna)
  atac_export <- Matrix::t(dataset$atac_counts)
  if (nrow(rna_export) != length(barcodes) ||
      nrow(atac_export) != length(barcodes)) {
    stop("RNA, ATAC, and barcode cell axes do not align")
  }
  Matrix::writeMM(rna_export, paths[["rna_matrix"]])
  Matrix::writeMM(atac_export, paths[["atac_matrix"]])
  write_npy_features_by_cells(
    stage2_rna, paths[["rna_counts_raw"]],
    dtype = "float32", chunk_cells = chunk_cells
  )

  gene_table <- data.frame(
    gene_index = seq_along(dataset$gene_names),
    gene_index_0based = seq_along(dataset$gene_names) - 1L,
    gene_name = dataset$gene_names,
    is_clock_gene = dataset$gene_names %in% stage2_clock_genes(dataset),
    stringsAsFactors = FALSE
  )
  peak_table <- stage2_peak_table(dataset$peak_names)
  utils::write.csv(
    gene_table, paths[["rna_gene_names"]], row.names = FALSE,
    fileEncoding = "UTF-8"
  )
  utils::write.csv(
    peak_table, paths[["atac_peak_names"]], row.names = FALSE,
    fileEncoding = "UTF-8"
  )
  utils::write.table(
    peak_table[c("chr", "start", "end", "peak_name")],
    paths[["peaks_bed"]], sep = "\t", quote = FALSE,
    row.names = FALSE, col.names = FALSE, fileEncoding = "UTF-8"
  )
  writeLines(dataset$gene_names, paths[["gene_names_txt"]], useBytes = TRUE)
  writeLines(dataset$peak_names, paths[["peak_names_txt"]], useBytes = TRUE)
  utils::write.csv(
    data.frame(gene_name = dataset$gene_names, stringsAsFactors = FALSE),
    paths[["gene_names_csv"]], row.names = FALSE, fileEncoding = "UTF-8"
  )
  utils::write.csv(
    data.frame(peak_name = dataset$peak_names, stringsAsFactors = FALSE),
    paths[["peak_names_csv"]], row.names = FALSE, fileEncoding = "UTF-8"
  )
  writeLines(barcodes, paths[["rna_barcodes"]], useBytes = TRUE)
  writeLines(barcodes, paths[["atac_barcodes"]], useBytes = TRUE)

  metadata <- dataset$cell_metadata
  metadata$theta_true_h <- metadata$theta_true_rad * 24 / (2 * pi)
  metadata$cell_index_0based <- seq_len(nrow(metadata)) - 1L
  utils::write.csv(
    metadata, paths[["cell_metadata"]], row.names = FALSE,
    fileEncoding = "UTF-8"
  )
  write_npy(metadata$phase_h, paths[["phase_h"]], "float32")
  gene_phase <- stage2_gene_phase_table(dataset)
  utils::write.csv(
    gene_phase, paths[["gene_phase_info"]], row.names = FALSE,
    fileEncoding = "UTF-8", na = ""
  )
  utils::write.csv(
    gene_phase[gene_phase$is_clock_gene, , drop = FALSE],
    paths[["clock_gene_phases"]], row.names = FALSE,
    fileEncoding = "UTF-8", na = ""
  )
  export_stage2_grn_views(dataset, out_dir, snapshot_time_h)

  if (include_normalized) {
    rna_scale <- 1e4 / pmax(as.numeric(Matrix::colSums(stage2_rna)), 1)
    write_npy_features_by_cells(
      stage2_rna, paths[["rna_log1p_norm"]],
      dtype = "float64", chunk_cells = chunk_cells,
      transform = function(block, cells) {
        log1p(sweep(block, 2, rna_scale[cells], "*"))
      }
    )
    atac_scale <- 1e4 / pmax(as.numeric(Matrix::colSums(dataset$atac_counts)), 1)
    atac_log1p <- Matrix::Diagonal(x = atac_scale) %*% atac_export
    atac_log1p <- methods::as(atac_log1p, "dgCMatrix")
    atac_log1p@x <- log1p(atac_log1p@x)
    write_stage2_sparse_npz(atac_log1p, paths[["atac_log1p"]])
  }

  write_json_utf8(
    list(
      schema_version = "stage2-legacy-compatible-v3",
      n_cells = ncol(stage2_rna),
      n_genes = nrow(stage2_rna),
      n_peaks = nrow(dataset$atac_counts),
      rna_source = if (identical(
          dataset$generator_metadata$stage2_rna$source,
          "shared canonical multiome RNA observation"
        )) {
        "shared_phase_preserved_count_rna"
      } else if (!is.null(dataset$stage2_rna_counts)) {
        "explicit_stage2_rna_counts"
      } else {
        "rna_counts_legacy_fallback"
      },
      rna_observation_contract_version =
        dataset$generator_metadata$rna_phase_rescue$
          observation_contract_version,
      period_h = 24,
      matrix_orientation = "cells_by_features",
      rna_counts_raw_dtype = "float32",
      rna_log1p_norm_dtype = if (include_normalized) "float64" else NULL,
      atac_log1p_format = if (include_normalized) "scipy_csr_npz" else NULL,
      snapshot_time_h = as.list(as.numeric(snapshot_time_h)),
      generator = dataset$generator_metadata
    ),
    paths[["simulation_params"]]
  )
  manifest_files <- paths[names(paths) != "file_manifest"]
  manifest <- data.frame(
    filename = basename(manifest_files),
    relative_path = substring(
      normalizePath(manifest_files, winslash = "/", mustWork = TRUE),
      nchar(normalizePath(out_dir, winslash = "/", mustWork = TRUE)) + 2L
    ),
    size_bytes = as.numeric(file.info(manifest_files)$size),
    size_mb = round(as.numeric(file.info(manifest_files)$size) / 1e6, 3),
    stringsAsFactors = FALSE
  )
  manifest <- manifest[order(manifest$relative_path), , drop = FALSE]
  utils::write.csv(
    manifest, paths[["file_manifest"]], row.names = FALSE,
    fileEncoding = "UTF-8"
  )
  invisible(paths)
}

export_stage2 <- function(
    dataset, evaluation_universe, out_dir, include_normalized = FALSE,
    chunk_cells = 250L) {
  export_stage2_raw(
    dataset, out_dir, include_normalized = include_normalized,
    chunk_cells = chunk_cells
  )
  validate_evaluation_universe(evaluation_universe)
  export_ground_truth(
    evaluation_universe, file.path(out_dir, "ground_truth"),
    gene_names = dataset$gene_names
  )
  invisible(out_dir)
}
