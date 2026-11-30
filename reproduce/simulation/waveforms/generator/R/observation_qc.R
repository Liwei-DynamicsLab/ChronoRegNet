matrix_observation_qc <- function(counts, modality, layer) {
  if (!inherits(counts, "Matrix") && !is.matrix(counts)) {
    stop("counts must be a matrix or Matrix")
  }
  n_features <- nrow(counts); n_cells <- ncol(counts)
  nonzero <- Matrix::nnzero(counts)
  cell_total <- as.numeric(Matrix::colSums(counts))
  cell_detected <- as.numeric(Matrix::colSums(counts != 0))
  feature_detection <- as.numeric(Matrix::rowSums(counts != 0)) / n_cells
  feature_mean <- as.numeric(Matrix::rowMeans(counts))
  feature_mean_sq <- as.numeric(Matrix::rowMeans(counts^2))
  feature_variance <- pmax(feature_mean_sq - feature_mean^2, 0)
  stored_values <- if (inherits(counts, "sparseMatrix")) counts@x else as.numeric(counts)
  integer_fraction <- if (length(stored_values)) {
    mean(abs(stored_values - round(stored_values)) < 1e-8)
  } else 1
  mean_variance_spearman <- suppressWarnings(stats::cor(
    log1p(feature_mean), log1p(feature_variance),
    method = "spearman", use = "complete.obs"
  ))
  q <- function(x, p) as.numeric(stats::quantile(x, p, names = FALSE, type = 7))
  data.frame(
    layer = layer, modality = modality,
    n_features = n_features, n_cells = n_cells, nonzero = nonzero,
    nonzero_fraction = nonzero / (n_features * n_cells),
    cell_total_q25 = q(cell_total, 0.25),
    cell_total_median = stats::median(cell_total),
    cell_total_q75 = q(cell_total, 0.75),
    detected_features_q25 = q(cell_detected, 0.25),
    detected_features_median = stats::median(cell_detected),
    detected_features_q75 = q(cell_detected, 0.75),
    feature_detection_q25 = q(feature_detection, 0.25),
    feature_detection_median = stats::median(feature_detection),
    feature_detection_q75 = q(feature_detection, 0.75),
    stored_value_integer_fraction = integer_fraction,
    mean_variance_spearman = mean_variance_spearman,
    stringsAsFactors = FALSE
  )
}

cell_type_signal_fraction <- function(counts, cell_type) {
  if (length(cell_type) != ncol(counts) || anyNA(cell_type)) {
    stop("cell_type must align with the matrix cell axis")
  }
  library_size <- as.numeric(Matrix::colSums(counts))
  transformed <- log1p(
    counts %*% Matrix::Diagonal(x = 1e4 / pmax(library_size, 1))
  )
  overall_mean <- as.numeric(Matrix::rowMeans(transformed))
  total_ss <- sum(as.numeric(Matrix::rowSums(transformed^2)) -
                    ncol(transformed) * overall_mean^2)
  if (!is.finite(total_ss) || total_ss <= 0) return(NA_real_)
  between_ss <- 0
  for (label in unique(as.character(cell_type))) {
    cells <- which(as.character(cell_type) == label)
    group_mean <- as.numeric(Matrix::rowMeans(transformed[, cells, drop = FALSE]))
    between_ss <- between_ss + length(cells) * sum((group_mean - overall_mean)^2)
  }
  min(max(between_ss / total_ss, 0), 1)
}

summarize_multiome_layers <- function(
    latent_rna, latent_atac, observed_rna, observed_atac, cell_type,
    include_latent = TRUE, include_cell_type_signal = TRUE) {
  items <- list()
  matrices <- list()
  if (isTRUE(include_latent)) {
    items <- c(items, list(
      matrix_observation_qc(latent_rna, "RNA", "latent"),
      matrix_observation_qc(latent_atac, "ATAC", "latent")
    ))
    matrices <- c(matrices, list(latent_rna, latent_atac))
  }
  items <- c(items, list(
    matrix_observation_qc(observed_rna, "RNA", "observed"),
    matrix_observation_qc(observed_atac, "ATAC", "observed")
  ))
  matrices <- c(matrices, list(observed_rna, observed_atac))
  summary <- do.call(rbind, items)
  summary$cell_type_eta_squared <- NA_real_
  if (isTRUE(include_cell_type_signal)) {
    summary$cell_type_eta_squared <- vapply(
      matrices, cell_type_signal_fraction, numeric(1), cell_type = cell_type
    )
  }
  rownames(summary) <- NULL
  summary
}

annotate_observation_qc <- function(summary, cfg) {
  required <- c("ENFORCE_DENSITY", "RNA_NONZERO_MIN", "RNA_NONZERO_MAX",
                "ATAC_NONZERO_MIN", "ATAC_NONZERO_MAX")
  missing <- setdiff(required, names(cfg))
  if (length(missing)) stop("observation QC config is missing: ",
                            paste(missing, collapse = ", "))
  summary$expected_nonzero_min <- NA_real_
  summary$expected_nonzero_max <- NA_real_
  summary$density_pass <- NA
  summary$integer_pass <- NA
  observed <- summary$layer == "observed"
  for (modality in c("RNA", "ATAC")) {
    rows <- observed & summary$modality == modality
    lower <- cfg[[paste0(modality, "_NONZERO_MIN")]]
    upper <- cfg[[paste0(modality, "_NONZERO_MAX")]]
    summary$expected_nonzero_min[rows] <- lower
    summary$expected_nonzero_max[rows] <- upper
    summary$density_pass[rows] <- summary$nonzero_fraction[rows] >= lower &
      summary$nonzero_fraction[rows] <= upper
    summary$integer_pass[rows] <-
      summary$stored_value_integer_fraction[rows] >= 1 - 1e-12
  }
  summary$overall_pass <- NA
  summary$overall_pass[observed] <- summary$integer_pass[observed] &
    (!isTRUE(cfg$ENFORCE_DENSITY) | summary$density_pass[observed])
  summary
}

assert_observation_qc <- function(summary, cfg) {
  annotated <- annotate_observation_qc(summary, cfg)
  failed <- annotated$layer == "observed" &
    !is.na(annotated$overall_pass) & !annotated$overall_pass
  if (any(failed)) {
    details <- paste(paste0(
      annotated$modality[failed], ": density=",
      sprintf("%.6f", annotated$nonzero_fraction[failed]),
      ", integer_fraction=",
      sprintf("%.6f", annotated$stored_value_integer_fraction[failed])
    ), collapse = "; ")
    stop("observed multiome QC failed: ", details)
  }
  annotated
}
