
validate_dataset_dimensions <- function(dataset) {
  if (!requireNamespace("Matrix", quietly = TRUE)) stop("Matrix is required")
  required <- c(
    "rna_counts", "atac_counts", "gene_names", "peak_names",
    "cell_metadata"
  )
  missing <- setdiff(required, names(dataset))
  if (length(missing)) {
    stop("canonical dataset is missing: ", paste(missing, collapse = ", "))
  }
  if ((!inherits(dataset$rna_counts, "Matrix") &&
       !is.matrix(dataset$rna_counts)) ||
      (!inherits(dataset$atac_counts, "Matrix") &&
       !is.matrix(dataset$atac_counts))) {
    stop("canonical RNA and ATAC must be matrix-like")
  }
  n <- ncol(dataset$rna_counts)
  if (length(n) != 1L || n < 1L ||
      nrow(dataset$rna_counts) != length(dataset$gene_names) ||
      ncol(dataset$atac_counts) != n ||
      nrow(dataset$atac_counts) != length(dataset$peak_names) ||
      nrow(dataset$cell_metadata) != n) {
    stop("dataset axes do not align")
  }
  if (!is.null(dataset$stage2_rna_counts)) {
    stage2_rna <- dataset$stage2_rna_counts
    if ((!inherits(stage2_rna, "Matrix") && !is.matrix(stage2_rna)) ||
        !identical(dim(stage2_rna), dim(dataset$rna_counts)) ||
        (!is.null(rownames(stage2_rna)) &&
         !identical(
           as.character(rownames(stage2_rna)), as.character(dataset$gene_names)
         ))) {
      stop("Stage2 RNA counts do not align with the canonical RNA axes")
    }
    stage2_values <- if (inherits(stage2_rna, "sparseMatrix")) {
      stage2_rna@x
    } else as.numeric(stage2_rna)
    if (any(!is.finite(stage2_values)) || any(stage2_values < 0) ||
        any(abs(stage2_values - round(stage2_values)) > 1e-8)) {
      stop("Stage2 RNA counts must be finite non-negative integers")
    }
  }
  gene_names <- as.character(dataset$gene_names)
  peak_names <- as.character(dataset$peak_names)
  if (anyNA(gene_names) || any(!nzchar(gene_names)) ||
      anyDuplicated(gene_names) || anyNA(peak_names) ||
      any(!nzchar(peak_names)) || anyDuplicated(peak_names)) {
    stop("gene and peak axes must be non-empty, unique, and non-missing")
  }
  if (!is.null(rownames(dataset$rna_counts)) &&
      !identical(as.character(rownames(dataset$rna_counts)), gene_names)) {
    stop("RNA row names do not match gene_names")
  }
  if (!is.null(rownames(dataset$atac_counts)) &&
      !identical(as.character(rownames(dataset$atac_counts)), peak_names)) {
    stop("ATAC row names do not match peak_names")
  }
  rna_values <- if (inherits(dataset$rna_counts, "sparseMatrix")) {
    dataset$rna_counts@x
  } else as.numeric(dataset$rna_counts)
  atac_values <- if (inherits(dataset$atac_counts, "sparseMatrix")) {
    dataset$atac_counts@x
  } else as.numeric(dataset$atac_counts)
  if (any(!is.finite(rna_values)) || any(rna_values < 0) ||
      any(abs(rna_values - round(rna_values)) > 1e-8) ||
      any(!is.finite(atac_values)) || any(atac_values < 0) ||
      any(abs(atac_values - round(atac_values)) > 1e-8)) {
    stop("canonical counts must be finite non-negative integers")
  }
  metadata <- dataset$cell_metadata
  required_meta <- c(
    "cell_id", "phase_h", "theta_true_rad", "cell_type",
    "condition", "batch", "sample_id"
  )
  missing_meta <- setdiff(required_meta, names(metadata))
  if (length(missing_meta)) {
    stop("cell metadata is missing: ", paste(missing_meta, collapse = ", "))
  }
  categorical <- c("cell_id", "cell_type", "condition", "batch")
  if (any(vapply(metadata[categorical], anyNA, logical(1))) ||
      any(vapply(
        metadata[categorical],
        function(value) any(!nzchar(as.character(value))),
        logical(1)
      )) ||
      anyDuplicated(as.character(metadata$cell_id))) {
    stop("cell metadata identifiers must be non-empty, unique, and non-missing")
  }
  if (any(!is.finite(metadata$phase_h)) ||
      any(metadata$phase_h < 0 | metadata$phase_h >= 24) ||
      any(!is.finite(metadata$theta_true_rad)) ||
      anyNA(metadata$sample_id)) {
    stop("cell metadata contains invalid phase or sample values")
  }
  expected_theta <- metadata$phase_h * 2 * pi / 24
  theta_error <- atan2(
    sin(metadata$theta_true_rad - expected_theta),
    cos(metadata$theta_true_rad - expected_theta)
  )
  if (max(abs(theta_error)) > 1e-8) {
    stop("phase_h and theta_true_rad are inconsistent")
  }
  if ("rna_target_umi" %in% names(metadata) &&
      !identical(
        as.numeric(Matrix::colSums(dataset$rna_counts)),
        as.numeric(metadata$rna_target_umi)
      )) {
    stop("RNA library sizes do not equal rna_target_umi")
  }
  if (!is.null(dataset$stage2_rna_counts) &&
      "rna_target_umi" %in% names(metadata) &&
      !identical(
        as.numeric(Matrix::colSums(dataset$stage2_rna_counts)),
        as.numeric(metadata$rna_target_umi)
      )) {
    stop("Stage2 RNA library sizes do not equal rna_target_umi")
  }
  if ("atac_target_fragments" %in% names(metadata) &&
      !identical(
        as.numeric(Matrix::colSums(dataset$atac_counts)),
        as.numeric(metadata$atac_target_fragments)
      )) {
    stop("ATAC library sizes do not equal atac_target_fragments")
  }
  sample_zt <- dataset$generator_metadata$sample_zt_hours
  if (!is.null(sample_zt) &&
      any(metadata$sample_id < 0 | metadata$sample_id >= length(sample_zt))) {
    stop("sample_id is outside the declared sample_zt_hours axis")
  }
  if (!is.null(dataset$grn_gt_positive)) {
    gt <- dataset$grn_gt_positive
    required_gt <- c(
      "cell_type", "regulator", "target",
      "beta0", "beta_cos", "beta_sin", "amplitude"
    )
    missing_gt <- setdiff(required_gt, names(gt))
    if (length(missing_gt)) {
      stop("positive GT is missing: ", paste(missing_gt, collapse = ", "))
    }
    gt_key <- gt[c("cell_type", "regulator", "target")]
    coefficient <- as.matrix(
      gt[c("beta0", "beta_cos", "beta_sin", "amplitude")]
    )
    if (!nrow(gt) || anyDuplicated(gt_key) ||
        any(!is.finite(coefficient)) || any(gt$amplitude < 0) ||
        any(gt$regulator == gt$target) ||
        !all(gt$regulator %in% gene_names) ||
        !all(gt$target %in% gene_names) ||
        !all(gt$cell_type %in% metadata$cell_type) ||
        max(abs(
          gt$amplitude - sqrt(gt$beta_cos^2 + gt$beta_sin^2)
        )) > 1e-10) {
      stop("positive GT violates coefficient, axis, or uniqueness invariants")
    }
  }
  invisible(dataset)
}

benchmark_claim_status <- function(config) {
  independent_complete <- identical(config$BENCHMARK$INDEPENDENT_GENERATOR_STATUS, "complete")
  list(
    canonical_mechanism_only = isTRUE(config$BENCHMARK$CANONICAL_MECHANISM_ONLY),
    independent_generator_required = isTRUE(config$BENCHMARK$INDEPENDENT_GENERATOR_REQUIRED),
    independent_generator_status = config$BENCHMARK$INDEPENDENT_GENERATOR_STATUS,
    general_comparative_claims_allowed = independent_complete &&
      isTRUE(config$BENCHMARK$ALLOW_GENERAL_COMPARATIVE_CLAIMS),
    required_limitation = if (independent_complete) NA_character_ else
      "Results currently assess performance under a Fourier edge-ODE mechanism aligned with Stage2; general superiority claims are not supported until an independently generated benchmark is completed."
  )
}
