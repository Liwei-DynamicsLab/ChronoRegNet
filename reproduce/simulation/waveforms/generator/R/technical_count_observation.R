validate_technical_observation_config <- function(cfg) {
  required <- c(
    "N_BATCHES", "BATCH_EFFECT_SD",
    "RNA_FEATURE_BATCH_SD", "ATAC_FEATURE_BATCH_SD", "LOG_DEPTH_SD",
    "RNA_MEDIAN_UMI", "RNA_MIN_UMI", "RNA_MAX_UMI",
    "ATAC_LOG_DEPTH_SD", "ATAC_MEDIAN_FRAGMENTS",
    "ATAC_MIN_FRAGMENTS", "ATAC_MAX_FRAGMENTS"
  )
  missing <- setdiff(required, names(cfg))
  if (length(missing)) {
    stop("technical observation config is missing: ", paste(missing, collapse = ", "))
  }
  numeric_values <- unlist(cfg[required], use.names = FALSE)
  if (any(!is.finite(numeric_values)) || cfg$N_BATCHES < 1L ||
      cfg$BATCH_EFFECT_SD < 0 || cfg$RNA_FEATURE_BATCH_SD < 0 ||
      cfg$ATAC_FEATURE_BATCH_SD < 0 || cfg$LOG_DEPTH_SD < 0 ||
      cfg$ATAC_LOG_DEPTH_SD < 0 ||
      cfg$RNA_MIN_UMI < 1L || cfg$RNA_MEDIAN_UMI < cfg$RNA_MIN_UMI ||
      cfg$RNA_MAX_UMI < cfg$RNA_MEDIAN_UMI ||
      cfg$ATAC_MIN_FRAGMENTS < 1L ||
      cfg$ATAC_MEDIAN_FRAGMENTS < cfg$ATAC_MIN_FRAGMENTS ||
      cfg$ATAC_MAX_FRAGMENTS < cfg$ATAC_MEDIAN_FRAGMENTS) {
    stop("invalid technical observation config")
  }
  invisible(cfg)
}

clip_integer_depth <- function(value, lower, upper) {
  as.integer(pmin(pmax(round(value), lower), upper))
}

make_technical_metadata <- function(
    cell_type, cfg, seed, balance_group = NULL) {
  validate_technical_observation_config(cfg)
  n <- length(cell_type)
  if (!n || anyNA(cell_type)) stop("cell_type must be non-empty and non-missing")
  if (is.null(balance_group)) balance_group <- rep("all", n)
  if (length(balance_group) != n || anyNA(balance_group)) {
    stop("balance_group must align with cell_type")
  }
  set.seed(seed)
  batch <- character(n)
  strata <- interaction(
    as.character(cell_type), as.character(balance_group), drop = TRUE
  )
  for (stratum in levels(strata)) {
    cells <- which(strata == stratum)
    batch[cells] <- sample(rep(seq_len(cfg$N_BATCHES), length.out = length(cells)))
  }
  batch <- paste0("B", batch)
  batch_effect <- stats::rnorm(cfg$N_BATCHES, 0, cfg$BATCH_EFFECT_SD)
  names(batch_effect) <- paste0("B", seq_len(cfg$N_BATCHES))
  rna_log_depth <- stats::rnorm(n, 0, cfg$LOG_DEPTH_SD)
  atac_log_depth <- stats::rnorm(n, 0, cfg$ATAC_LOG_DEPTH_SD)
  rna_target <- clip_integer_depth(
    cfg$RNA_MEDIAN_UMI * exp(rna_log_depth + batch_effect[batch]),
    cfg$RNA_MIN_UMI, cfg$RNA_MAX_UMI
  )
  atac_target <- clip_integer_depth(
    cfg$ATAC_MEDIAN_FRAGMENTS * exp(atac_log_depth + batch_effect[batch]),
    cfg$ATAC_MIN_FRAGMENTS, cfg$ATAC_MAX_FRAGMENTS
  )
  data.frame(
    batch = batch,
    designed_log_depth_offset = rna_log_depth,
    applied_observation_scale = rna_target / cfg$RNA_MEDIAN_UMI,
    rna_target_umi = rna_target,
    atac_designed_log_depth_offset = atac_log_depth,
    atac_applied_observation_scale = atac_target / cfg$ATAC_MEDIAN_FRAGMENTS,
    atac_target_fragments = atac_target,
    stringsAsFactors = FALSE
  )
}

make_feature_batch_log_bias <- function(n_features, n_batches, sd, seed) {
  if (n_features < 1L || n_batches < 1L || !is.finite(sd) || sd < 0) {
    stop("invalid feature-level batch-effect dimensions or SD")
  }
  if (n_batches == 1L || sd == 0) {
    return(matrix(0, nrow = n_features, ncol = n_batches))
  }
  set.seed(seed)
  effect <- matrix(
    stats::rnorm(n_features * n_batches, 0, sd),
    nrow = n_features, ncol = n_batches
  )
  effect - rowMeans(effect)
}

draw_fixed_depth_multinomial <- function(
    latent, target_depth, seed, modality, show_progress = TRUE,
    feature_log_bias = NULL, batch_index = NULL,
    phase_cosine = NULL, phase_sine = NULL, theta = NULL,
    phase_log_fold = 0, phase_group_index = NULL) {
  if (!inherits(latent, "Matrix") && !is.matrix(latent)) {
    stop(modality, " latent values must be a matrix or Matrix")
  }
  n_features <- nrow(latent)
  n_cells <- ncol(latent)
  if (n_features < 1L || n_cells < 1L || length(target_depth) != n_cells ||
      any(!is.finite(target_depth)) || any(target_depth < 1) ||
      any(target_depth > .Machine$integer.max)) {
    stop("invalid ", modality, " latent matrix or target depth")
  }
  if (is.null(feature_log_bias)) {
    feature_log_bias <- matrix(0, nrow = n_features, ncol = 1L)
    batch_index <- rep(1L, n_cells)
  }
  if (!is.matrix(feature_log_bias) || nrow(feature_log_bias) != n_features ||
      length(batch_index) != n_cells || anyNA(batch_index) ||
      any(batch_index < 1L | batch_index > ncol(feature_log_bias)) ||
      any(!is.finite(feature_log_bias))) {
    stop(modality, " feature-level batch effects do not align")
  }
  phase_enabled <- !is.null(phase_cosine) || !is.null(phase_sine) ||
    !is.null(theta) || phase_log_fold != 0
  if (phase_enabled) {
    vector_phase <- is.atomic(phase_cosine) && is.null(dim(phase_cosine)) &&
      is.atomic(phase_sine) && is.null(dim(phase_sine))
    matrix_phase <- is.matrix(phase_cosine) && is.matrix(phase_sine)
    vector_valid <- vector_phase && length(phase_cosine) == n_features &&
      length(phase_sine) == n_features && is.null(phase_group_index)
    matrix_valid <- matrix_phase &&
      identical(dim(phase_cosine), dim(phase_sine)) &&
      nrow(phase_cosine) == n_features &&
      length(phase_group_index) == n_cells &&
      all(is.finite(phase_group_index)) &&
      all(phase_group_index == as.integer(phase_group_index)) &&
      all(phase_group_index >= 1L & phase_group_index <= ncol(phase_cosine))
    if ((!vector_valid && !matrix_valid) || length(theta) != n_cells ||
        any(!is.finite(phase_cosine)) || any(!is.finite(phase_sine)) ||
        any(!is.finite(theta)) || !is.finite(phase_log_fold)) {
      stop(modality, " phase modifier does not align")
    }
  }

  target_depth <- as.integer(round(target_depth))
  set.seed(seed)
  row_indices <- vector("list", n_cells)
  observed_values <- vector("list", n_cells)
  report_every <- max(1L, n_cells %/% 20L)
  if (isTRUE(show_progress)) {
    message("[observation] ", modality, " multinomial sampling | features=",
            n_features, " cells=", n_cells)
  }
  for (cell in seq_len(n_cells)) {
    probability <- as.numeric(latent[, cell, drop = FALSE])
    if (any(!is.finite(probability)) || any(probability < 0)) {
      stop(modality, " latent values contain non-finite or negative entries")
    }
    log_modifier <- feature_log_bias[, batch_index[cell]]
    if (phase_enabled) {
      cosine_cell <- if (is.matrix(phase_cosine)) {
        phase_cosine[, phase_group_index[cell]]
      } else {
        phase_cosine
      }
      sine_cell <- if (is.matrix(phase_sine)) {
        phase_sine[, phase_group_index[cell]]
      } else {
        phase_sine
      }
      log_modifier <- log_modifier + phase_log_fold * (
        cosine_cell * cos(theta[cell]) + sine_cell * sin(theta[cell])
      )
    }
    positive <- probability > 0
    if (!any(positive)) {
      stop(modality, " latent column has zero total at cell ", cell)
    }
    log_modifier <- log_modifier - max(log_modifier[positive])
    probability <- probability * exp(log_modifier)
    if (!is.finite(sum(probability)) || sum(probability) <= 0) {
      stop(modality, " modified probability is invalid at cell ", cell)
    }
    draw <- as.vector(stats::rmultinom(
      n = 1L, size = target_depth[cell], prob = probability
    ))
    keep <- which(draw > 0L)
    row_indices[[cell]] <- as.integer(keep - 1L)
    observed_values[[cell]] <- as.numeric(draw[keep])
    if (isTRUE(show_progress) &&
        (cell %% report_every == 0L || cell == n_cells)) {
      message("[observation] ", modality, " ",
              sprintf("%3d%%", floor(100 * cell / n_cells)),
              " (", cell, "/", n_cells, " cells)")
    }
  }
  nnz_by_cell <- lengths(row_indices)
  column_pointer <- c(0, cumsum(nnz_by_cell))
  if (tail(column_pointer, 1L) > .Machine$integer.max) {
    stop(modality, " observed matrix exceeds the dgCMatrix integer index limit")
  }
  output <- methods::new(
    "dgCMatrix",
    i = as.integer(unlist(row_indices, use.names = FALSE)),
    p = as.integer(column_pointer),
    x = as.numeric(unlist(observed_values, use.names = FALSE)),
    Dim = as.integer(c(n_features, n_cells)),
    Dimnames = dimnames(latent)
  )
  methods::validObject(output)
  if (!identical(as.numeric(Matrix::colSums(output)), as.numeric(target_depth))) {
    stop(modality, " observed column totals do not match target depths")
  }
  output
}

build_cell_type_rna_phase_coefficients <- function(
    gene_names, gt_positive, cell_type, clock_phase_h = numeric(),
    background_rhythmic_fraction = 0, seed = 42L) {
  required <- c("cell_type", "target")
  missing <- setdiff(required, names(gt_positive))
  if (length(missing)) {
    stop("cell-type GT is missing for RNA phase rescue: ",
         paste(missing, collapse = ", "))
  }
  has_beta <- all(c("beta_cos", "beta_sin") %in% names(gt_positive))
  has_design <- all(
    c("base_weight", "amplitude", "phase_rad") %in% names(gt_positive)
  )
  if (!has_beta && !has_design) {
    stop("RNA phase rescue needs beta_cos/beta_sin or design coefficients")
  }
  if (!length(gene_names) || anyNA(gene_names) || anyDuplicated(gene_names)) {
    stop("gene_names must be non-empty, unique, and non-missing")
  }
  cell_type <- as.character(cell_type)
  if (!length(cell_type) || anyNA(cell_type)) {
    stop("cell_type must be non-empty and non-missing")
  }
  if (length(clock_phase_h) &&
      (is.null(names(clock_phase_h)) || any(!is.finite(clock_phase_h)))) {
    stop("clock_phase_h must be a finite named vector")
  }
  if (length(background_rhythmic_fraction) != 1L ||
      !is.finite(background_rhythmic_fraction) ||
      background_rhythmic_fraction < 0 ||
      background_rhythmic_fraction > 1 ||
      length(seed) != 1L || is.na(as.integer(seed))) {
    stop("invalid background rhythmic fraction or seed")
  }

  levels <- unique(cell_type)
  cosine <- matrix(0, nrow = length(gene_names), ncol = length(levels))
  sine <- matrix(0, nrow = length(gene_names), ncol = length(levels))
  n_dynamic <- integer(length(levels))
  n_clock <- integer(length(levels))
  clock_index <- match(names(clock_phase_h), gene_names)
  clock_keep <- !is.na(clock_index)
  clock_index <- clock_index[clock_keep]
  clock_phase <- as.numeric(clock_phase_h[clock_keep]) * 2 * pi / 24

  if (has_beta) {
    dynamic_strength <- sqrt(
      as.numeric(gt_positive$beta_cos)^2 +
        as.numeric(gt_positive$beta_sin)^2
    )
  } else {
    dynamic_strength <- abs(
      as.numeric(gt_positive$base_weight) *
        as.numeric(gt_positive$amplitude)
    )
  }
  dynamic_target_index <- unique(na.omit(match(
    as.character(gt_positive$target[
      is.finite(dynamic_strength) & dynamic_strength > 1e-12
    ]),
    gene_names
  )))
  background_candidates <- setdiff(
    seq_along(gene_names), c(clock_index, dynamic_target_index)
  )
  n_background <- min(
    length(background_candidates),
    as.integer(round(
      length(background_candidates) * background_rhythmic_fraction
    ))
  )
  set.seed(as.integer(seed))
  background_index <- if (n_background) {
    sample(background_candidates, n_background, replace = FALSE)
  } else {
    integer()
  }
  background_phase <- stats::runif(length(background_index), 0, 2 * pi)
  if (length(background_index)) {
    cosine[background_index, ] <- cos(background_phase)
    sine[background_index, ] <- sin(background_phase)
  }

  for (column in seq_along(levels)) {
    edge <- gt_positive[
      as.character(gt_positive$cell_type) == levels[[column]],
      , drop = FALSE
    ]
    target <- match(edge$target, gene_names)
    if (has_beta) {
      edge_cos <- as.numeric(edge$beta_cos)
      edge_sin <- as.numeric(edge$beta_sin)
    } else {
      strength <- as.numeric(edge$base_weight) * as.numeric(edge$amplitude)
      edge_cos <- strength * cos(as.numeric(edge$phase_rad))
      edge_sin <- strength * sin(as.numeric(edge$phase_rad))
    }
    dynamic <- !is.na(target) & is.finite(edge_cos) & is.finite(edge_sin) &
      sqrt(edge_cos^2 + edge_sin^2) > 0
    if (any(dynamic)) {
      cos_sum <- rowsum(edge_cos[dynamic], target[dynamic], reorder = FALSE)
      sin_sum <- rowsum(edge_sin[dynamic], target[dynamic], reorder = FALSE)
      cosine[as.integer(rownames(cos_sum)), column] <- cos_sum[, 1L]
      sine[as.integer(rownames(sin_sum)), column] <- sin_sum[, 1L]
    }
    amplitude <- sqrt(cosine[, column]^2 + sine[, column]^2)
    nonzero <- amplitude > 1e-12
    cosine[nonzero, column] <- cosine[nonzero, column] / amplitude[nonzero]
    sine[nonzero, column] <- sine[nonzero, column] / amplitude[nonzero]
    n_dynamic[[column]] <- length(unique(target[dynamic]))
    if (length(clock_index)) {
      cosine[clock_index, column] <- cos(clock_phase)
      sine[clock_index, column] <- sin(clock_phase)
    }
    n_clock[[column]] <- length(clock_index)
  }
  colnames(cosine) <- levels
  colnames(sine) <- levels
  names(n_dynamic) <- levels
  names(n_clock) <- levels
  list(
    cosine = cosine,
    sine = sine,
    group_index = match(cell_type, levels),
    cell_type_levels = levels,
    n_dynamic_targets_by_cell_type = n_dynamic,
    n_clock_genes_by_cell_type = n_clock,
    n_background_rhythmic_genes = length(background_index),
    background_rhythmic_fraction = background_rhythmic_fraction,
    background_rhythmic_gene_names = gene_names[background_index],
    background_phase_rad = background_phase,
    background_phase_seed = as.integer(seed),
    observation_contract_version = "4.1",
    phase_source = paste0(
      "old-Rmd-style shared background-gene phase injection; signed circular ",
      "mean of incoming dynamic GT edges and prescribed core-clock phases ",
      "take precedence"
    )
  )
}

build_stage1_phase_positive_control_coefficients <- function(
    gene_names, cell_type, anchor_phase_h, seed = 42L,
    rhythmic_fraction = 0.45, cell_type_shift_h = NULL) {
  if (!length(gene_names) || anyNA(gene_names) || anyDuplicated(gene_names) ||
      is.null(names(anchor_phase_h)) || any(!is.finite(anchor_phase_h)) ||
      !is.finite(rhythmic_fraction) || rhythmic_fraction <= 0 ||
      rhythmic_fraction > 1) {
    stop("invalid Stage1 phase-positive-control specification")
  }
  cell_type <- as.character(cell_type)
  if (!length(cell_type) || anyNA(cell_type)) {
    stop("cell_type must be non-empty and non-missing")
  }
  levels <- unique(cell_type)
  if (is.null(cell_type_shift_h)) {
    cell_type_shift_h <- seq(0, 2, length.out = length(levels))
  }
  if (length(cell_type_shift_h) != length(levels) ||
      any(!is.finite(cell_type_shift_h))) {
    stop("cell_type_shift_h must align with cell-type levels")
  }

  anchor_index <- match(names(anchor_phase_h), gene_names)
  anchor_keep <- !is.na(anchor_index)
  anchor_index <- anchor_index[anchor_keep]
  anchor_phase <- as.numeric(anchor_phase_h[anchor_keep])
  non_anchor <- setdiff(seq_along(gene_names), anchor_index)
  n_rhythmic <- min(
    length(non_anchor),
    max(1L, as.integer(round(length(non_anchor) * rhythmic_fraction)))
  )
  cosine <- matrix(0, nrow = length(gene_names), ncol = length(levels))
  sine <- matrix(0, nrow = length(gene_names), ncol = length(levels))
  n_non_anchor <- integer(length(levels))
  set.seed(seed)
  for (column in seq_along(levels)) {
    rhythmic <- if (length(non_anchor)) {
      sample(non_anchor, n_rhythmic, replace = FALSE)
    } else {
      integer()
    }
    phase_h <- stats::runif(length(rhythmic), 0, 24)
    if (length(rhythmic)) {
      phase_rad <- (phase_h + cell_type_shift_h[[column]]) * 2 * pi / 24
      cosine[rhythmic, column] <- cos(phase_rad)
      sine[rhythmic, column] <- sin(phase_rad)
    }
    if (length(anchor_index)) {
      anchor_rad <- (anchor_phase + cell_type_shift_h[[column]]) * 2 * pi / 24
      cosine[anchor_index, column] <- cos(anchor_rad)
      sine[anchor_index, column] <- sin(anchor_rad)
    }
    n_non_anchor[[column]] <- length(rhythmic)
  }
  colnames(cosine) <- levels
  colnames(sine) <- levels
  names(n_non_anchor) <- levels
  list(
    cosine = cosine,
    sine = sine,
    group_index = match(cell_type, levels),
    cell_type_levels = levels,
    n_anchor_genes = length(anchor_index),
    n_rhythmic_non_anchor_by_cell_type = n_non_anchor,
    rhythmic_fraction = rhythmic_fraction,
    diagnostic_only = TRUE,
    reference_model = paste0(
      "scRhythmBayes-style direct phase-conditioned count mean; ",
      "not valid as Stage2 GRN ground truth"
    )
  )
}

apply_rna_umi_observation <- function(
    latent_rna, metadata, seed, show_progress = TRUE,
    feature_log_bias = NULL, batch_index = NULL,
    phase_effect = NULL, theta = NULL) {
  if (ncol(latent_rna) != nrow(metadata) ||
      !"rna_target_umi" %in% names(metadata)) {
    stop("RNA latent values and technical metadata do not align")
  }
  if (is.null(phase_effect)) {
    return(draw_fixed_depth_multinomial(
      latent_rna, metadata$rna_target_umi, seed, "RNA", show_progress,
      feature_log_bias = feature_log_bias, batch_index = batch_index
    ))
  }
  draw_fixed_depth_multinomial(
    latent_rna, metadata$rna_target_umi, seed, "RNA", show_progress,
    feature_log_bias = feature_log_bias, batch_index = batch_index,
    phase_cosine = phase_effect$cosine, phase_sine = phase_effect$sine,
    theta = theta, phase_log_fold = phase_effect$log_fold,
    phase_group_index = phase_effect$group_index
  )
}

apply_atac_fragment_observation <- function(
    latent_atac, metadata, seed, show_progress = TRUE,
    feature_log_bias = NULL, batch_index = NULL,
    phase_effect = NULL, theta = NULL) {
  if (ncol(latent_atac) != nrow(metadata) ||
      !"atac_target_fragments" %in% names(metadata)) {
    stop("ATAC latent values and technical metadata do not align")
  }
  if (is.null(phase_effect)) {
    return(draw_fixed_depth_multinomial(
      latent_atac, metadata$atac_target_fragments, seed, "ATAC", show_progress,
      feature_log_bias = feature_log_bias, batch_index = batch_index
    ))
  }
  draw_fixed_depth_multinomial(
    latent_atac, metadata$atac_target_fragments, seed, "ATAC", show_progress,
    feature_log_bias = feature_log_bias, batch_index = batch_index,
    phase_cosine = phase_effect$cosine, phase_sine = phase_effect$sine,
    theta = theta, phase_log_fold = phase_effect$log_fold,
    phase_group_index = phase_effect$group_index
  )
}

apply_multiome_observation <- function(
    latent_rna, latent_atac, cell_type, cfg, seed, show_progress = TRUE,
    balance_group = NULL, theta = NULL, rna_phase = NULL,
    atac_phase = NULL, return_rna_without_phase = FALSE,
    frozen_technical_metadata = NULL) {
  if (ncol(latent_rna) != ncol(latent_atac) ||
      length(cell_type) != ncol(latent_rna)) {
    stop("RNA, ATAC, and cell_type cell axes do not align")
  }
  if (!is.null(rna_phase)) {
    stop("Direct RNA phase rescue is forbidden in the repaired mechanism")
  }
  metadata <- if (is.null(frozen_technical_metadata)) {
    make_technical_metadata(cell_type, cfg, seed, balance_group = balance_group)
  } else {
    frozen_technical_metadata
  }
  required <- c("batch", "rna_target_umi", "atac_target_fragments")
  if (!is.data.frame(metadata) || nrow(metadata) != ncol(latent_rna) ||
      length(setdiff(required, names(metadata))) ||
      anyNA(metadata$batch) ||
      any(!is.finite(metadata$rna_target_umi)) ||
      any(!is.finite(metadata$atac_target_fragments)) ||
      any(metadata$rna_target_umi < 1 | metadata$rna_target_umi %% 1 != 0) ||
      any(metadata$atac_target_fragments < 1 | metadata$atac_target_fragments %% 1 != 0)) {
    stop("Frozen technical observation metadata is invalid")
  }
  batch_levels <- paste0("B", seq_len(cfg$N_BATCHES))
  batch_index <- match(metadata$batch, batch_levels)
  if (anyNA(batch_index)) stop("The technical batch axis differs from the frozen configuration")
  rna_batch <- make_feature_batch_log_bias(
    nrow(latent_rna), cfg$N_BATCHES, cfg$RNA_FEATURE_BATCH_SD, seed + 1L
  )
  atac_batch <- make_feature_batch_log_bias(
    nrow(latent_atac), cfg$N_BATCHES, cfg$ATAC_FEATURE_BATCH_SD, seed + 2L
  )
  rna_counts <- apply_rna_umi_observation(
    latent_rna, metadata, seed + 3L, show_progress,
    feature_log_bias = rna_batch, batch_index = batch_index,
    phase_effect = rna_phase, theta = theta
  )
  rna_counts_without_phase <- NULL
  if (isTRUE(return_rna_without_phase)) {
    rna_counts_without_phase <- if (is.null(rna_phase)) {
      rna_counts
    } else {
      apply_rna_umi_observation(
        latent_rna, metadata, seed + 3L, show_progress,
        feature_log_bias = rna_batch, batch_index = batch_index
      )
    }
  }
  list(
    rna_counts = rna_counts,
    rna_counts_without_phase = rna_counts_without_phase,
    atac_counts = apply_atac_fragment_observation(
      latent_atac, metadata, seed + 4L, show_progress,
      feature_log_bias = atac_batch, batch_index = batch_index,
      phase_effect = atac_phase, theta = theta
    ),
    metadata = metadata,
    model = list(
      rna = paste0(
        "Y_i ~ Multinomial(L_i, p_gi proportional to latent RNA abundance ",
        "times feature-specific batch bias and optional GRN-constrained ",
        "phase-preservation effect)"
      ),
      atac = paste0(
        "Z_i ~ Multinomial(D_i, p_pi proportional to latent accessibility ",
        "times feature-specific batch bias and independent GT-phase effect)"
      ),
      independent_dropout_mask = FALSE,
      direct_rna_to_atac_copy = FALSE,
      phase_conditioned_rna = !is.null(rna_phase),
      paired_rna_without_phase = isTRUE(return_rna_without_phase),
      phase_conditioned_atac = !is.null(atac_phase),
      parameters = cfg
    )
  )
}
