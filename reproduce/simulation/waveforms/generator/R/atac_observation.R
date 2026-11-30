aggregate_atac_gene_activity <- function(
    atac_counts, peak_gene_map, n_genes, gene_indices = NULL) {
  if (!inherits(atac_counts, "Matrix")) {
    atac_counts <- Matrix::Matrix(atac_counts, sparse = TRUE)
  }
  if (!inherits(peak_gene_map, "Matrix")) {
    peak_gene_map <- Matrix::Matrix(peak_gene_map, sparse = TRUE)
  }
  if (nrow(peak_gene_map) != nrow(atac_counts) ||
      ncol(peak_gene_map) != n_genes || any(peak_gene_map < 0)) {
    stop("peak_gene_map must be non-negative peaks x genes and align with ATAC")
  }
  if (is.null(gene_indices)) gene_indices <- seq_len(n_genes)
  gene_indices <- as.integer(gene_indices)
  if (!length(gene_indices) || anyNA(gene_indices) ||
      any(gene_indices < 1L | gene_indices > n_genes) ||
      anyDuplicated(gene_indices)) {
    stop("gene_indices must be unique valid 1-based gene indices")
  }
  selected_map <- peak_gene_map[, gene_indices, drop = FALSE]
  denominator <- as.numeric(Matrix::colSums(selected_map))
  denominator[denominator <= 0] <- 1
  activity <- Matrix::t(selected_map) %*% atac_counts
  methods::as(Matrix::Diagonal(x = 1 / denominator) %*% activity, "dgCMatrix")
}

build_atac_phase_coefficients <- function(
    peak_gene_map, gene_names, grn_dynamic) {
  if (!inherits(peak_gene_map, "Matrix")) {
    peak_gene_map <- Matrix::Matrix(peak_gene_map, sparse = TRUE)
  }
  if (ncol(peak_gene_map) != length(gene_names) || any(peak_gene_map < 0)) {
    stop("peak_gene_map and gene_names do not align")
  }
  if (!"target" %in% names(grn_dynamic)) {
    stop("grn_dynamic is missing target for ATAC phase construction")
  }
  target <- match(grn_dynamic$target, gene_names)
  has_beta <- all(c("beta_cos", "beta_sin") %in% names(grn_dynamic))
  has_design <- all(
    c("base_weight", "amplitude", "phase_rad") %in% names(grn_dynamic)
  )
  if (!has_beta && !has_design) {
    stop("grn_dynamic needs beta_cos/beta_sin or design coefficients")
  }
  if (has_beta) {
    edge_cos_all <- grn_dynamic$beta_cos
    edge_sin_all <- grn_dynamic$beta_sin
  } else {
    strength <- abs(grn_dynamic$base_weight) * grn_dynamic$amplitude
    edge_cos_all <- strength * cos(grn_dynamic$phase_rad)
    edge_sin_all <- strength * sin(grn_dynamic$phase_rad)
  }
  dynamic <- !is.na(target) & is.finite(edge_cos_all) &
    is.finite(edge_sin_all) & sqrt(edge_cos_all^2 + edge_sin_all^2) > 0
  if (!any(dynamic)) stop("no dynamic GT edges are available for ATAC phase")

  target <- target[dynamic]
  edge_cos <- edge_cos_all[dynamic]
  edge_sin <- edge_sin_all[dynamic]
  cosine_sum <- rowsum(edge_cos, group = target, reorder = FALSE)
  sine_sum <- rowsum(edge_sin, group = target, reorder = FALSE)
  gene_cos <- numeric(length(gene_names))
  gene_sin <- numeric(length(gene_names))
  cosine_index <- as.integer(rownames(cosine_sum))
  sine_index <- as.integer(rownames(sine_sum))
  gene_cos[cosine_index] <- cosine_sum[, 1L]
  gene_sin[sine_index] <- sine_sum[, 1L]
  gene_amplitude <- sqrt(gene_cos^2 + gene_sin^2)
  nonzero <- gene_amplitude > 0
  dynamic_gene_index <- which(nonzero)
  if (!length(dynamic_gene_index)) stop("dynamic target coefficients cancelled")
  gene_cos[nonzero] <- gene_cos[nonzero] / gene_amplitude[nonzero]
  gene_sin[nonzero] <- gene_sin[nonzero] / gene_amplitude[nonzero]

  dynamic_map <- peak_gene_map[, dynamic_gene_index, drop = FALSE]
  denominator <- as.numeric(Matrix::rowSums(dynamic_map))
  denominator[denominator <= 0] <- 1
  peak_cos <- as.numeric(dynamic_map %*% gene_cos[dynamic_gene_index]) / denominator
  peak_sin <- as.numeric(dynamic_map %*% gene_sin[dynamic_gene_index]) / denominator
  list(
    cosine = peak_cos,
    sine = peak_sin,
    n_dynamic_targets = length(dynamic_gene_index),
    n_phase_peaks = sum(sqrt(peak_cos^2 + peak_sin^2) > 0),
    dynamic_target_names = gene_names[dynamic_gene_index]
  )
}

build_cell_type_atac_phase_coefficients <- function(
    peak_gene_map, gene_names, gt_positive, cell_type) {
  required <- c("cell_type", "target")
  missing <- setdiff(required, names(gt_positive))
  if (length(missing)) {
    stop("cell-type GT is missing for ATAC phase: ",
         paste(missing, collapse = ", "))
  }
  cell_type <- as.character(cell_type)
  if (!length(cell_type) || anyNA(cell_type)) {
    stop("cell_type must be non-empty and non-missing")
  }
  levels <- unique(cell_type)
  coefficient <- lapply(levels, function(level) {
    edge <- gt_positive[
      as.character(gt_positive$cell_type) == level,
      , drop = FALSE
    ]
    build_atac_phase_coefficients(peak_gene_map, gene_names, edge)
  })
  cosine <- do.call(cbind, lapply(coefficient, function(value) value$cosine))
  sine <- do.call(cbind, lapply(coefficient, function(value) value$sine))
  colnames(cosine) <- levels
  colnames(sine) <- levels
  group_index <- match(cell_type, levels)
  if (anyNA(group_index)) stop("cell-type ATAC phase grouping failed")
  list(
    cosine = cosine,
    sine = sine,
    group_index = group_index,
    cell_type_levels = levels,
    n_dynamic_targets_by_cell_type = setNames(
      vapply(
        coefficient, function(value) value$n_dynamic_targets, integer(1)
      ),
      levels
    ),
    n_phase_peaks_by_cell_type = setNames(
      vapply(coefficient, function(value) value$n_phase_peaks, integer(1)),
      levels
    )
  )
}

validate_primary_atac_role <- function(config) {
  if (isTRUE(config$PRIMARY_ATAC_RNA_COUPLING)) {
    stop("RNA-derived ATAC coupling is forbidden in the primary benchmark")
  }
  invisible(TRUE)
}
