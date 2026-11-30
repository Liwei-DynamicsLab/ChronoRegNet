normalize_candidate_edges <- function(candidate_edges) {
  required <- c("regulator", "target")
  missing <- setdiff(required, names(candidate_edges))
  if (length(missing)) {
    stop("candidate_edges is missing: ", paste(missing, collapse = ", "))
  }
  result <- data.frame(
    regulator = as.character(candidate_edges$regulator),
    target = as.character(candidate_edges$target),
    stringsAsFactors = FALSE
  )
  result$regulator <- trimws(result$regulator)
  result$target <- trimws(result$target)
  if (anyNA(result$regulator) || anyNA(result$target) ||
      any(!nzchar(result$regulator)) || any(!nzchar(result$target)) ||
      any(result$regulator == result$target)) {
    stop("candidate_edges contains missing, empty, or self edges")
  }
  unique(result)
}

build_evaluation_universe <- function(
    gt_positive, candidate_edges, scenario, seed) {
  gt_required <- c(
    "cell_type", "regulator", "target", "beta0", "beta_cos", "beta_sin"
  )
  missing <- setdiff(gt_required, names(gt_positive))
  if (length(missing)) {
    stop("positive GT is missing: ", paste(missing, collapse = ", "))
  }
  gt_key_frame <- gt_positive[c("cell_type", "regulator", "target")]
  if (anyDuplicated(gt_key_frame) ||
      anyNA(gt_positive$cell_type) ||
      anyNA(gt_positive$regulator) ||
      anyNA(gt_positive$target) ||
      any(gt_positive$regulator == gt_positive$target)) {
    stop("positive GT contains duplicate, missing, or self-edge rows")
  }
  candidates <- normalize_candidate_edges(candidate_edges)
  true_edges <- unique(gt_positive[c("regulator", "target")])
  edge_universe <- unique(rbind(candidates, true_edges))
  universe <- merge(
    expand.grid(
      cell_type = unique(as.character(gt_positive$cell_type)),
      edge_row = seq_len(nrow(edge_universe)),
      stringsAsFactors = FALSE
    ),
    cbind(edge_row = seq_len(nrow(edge_universe)), edge_universe),
    by = "edge_row",
    sort = FALSE
  )
  key <- paste(
    universe$cell_type, universe$regulator, universe$target, sep = "\r"
  )
  gt_key <- paste(
    gt_positive$cell_type, gt_positive$regulator,
    gt_positive$target, sep = "\r"
  )
  gt_index <- match(key, gt_key)
  candidate_key <- paste(
    candidates$regulator, candidates$target, sep = "\r"
  )
  universe$is_candidate <- paste(
    universe$regulator, universe$target, sep = "\r"
  ) %in% candidate_key
  universe$is_true_edge <- !is.na(gt_index)
  universe$beta0_gt <- ifelse(
    universe$is_true_edge, gt_positive$beta0[gt_index], 0
  )
  universe$beta_cos_gt <- ifelse(
    universe$is_true_edge, gt_positive$beta_cos[gt_index], 0
  )
  universe$beta_sin_gt <- ifelse(
    universe$is_true_edge, gt_positive$beta_sin[gt_index], 0
  )
  universe$is_dynamic_gt <- universe$is_true_edge &
    sqrt(universe$beta_cos_gt^2 + universe$beta_sin_gt^2) > 1e-12
  universe$amplitude_gt <- sqrt(
    universe$beta_cos_gt^2 + universe$beta_sin_gt^2
  )
  universe$phase_rad_gt <- ifelse(
    universe$is_dynamic_gt,
    atan2(universe$beta_sin_gt, universe$beta_cos_gt),
    NA_real_
  )
  universe$is_skeleton_false_negative <-
    universe$is_true_edge & !universe$is_candidate
  universe$is_skeleton_false_positive <-
    !universe$is_true_edge & universe$is_candidate
  exogenous_target_key <- character()
  if ("target_has_exogenous_clock_input" %in% names(gt_positive)) {
    exogenous <- as.logical(gt_positive$target_has_exogenous_clock_input)
    exogenous[is.na(exogenous)] <- FALSE
    exogenous_target_key <- unique(paste(
      gt_positive$cell_type[exogenous], gt_positive$target[exogenous], sep = "\r"
    ))
  }
  universe$target_has_exogenous_clock_input <- paste(
    universe$cell_type, universe$target, sep = "\r"
  ) %in% exogenous_target_key
  universe$is_primary_evaluation_universe <-
    !universe$target_has_exogenous_clock_input

  optional_gt <- c(
    relationship_class = "relationship_class_gt",
    evidence_source = "evidence_source_gt",
    prior_score = "prior_score_gt",
    target_rank = "target_rank_gt",
    is_within_primary_top_k = "is_within_primary_top_k_gt",
    gt_selection_source = "gt_selection_source",
    is_curated_core_clock = "is_curated_core_clock_gt",
    beta0_design = "beta0_design_gt",
    beta_cos_design = "beta_cos_design_gt",
    beta_sin_design = "beta_sin_design_gt",
    normalization_factor = "normalization_factor_gt",
    edge_contribution_range = "edge_contribution_range_gt",
    edge_contribution_sd = "edge_contribution_sd_gt",
    is_mechanistically_variable = "is_mechanistically_variable_gt",
    is_primary_evaluable = "is_primary_evaluable_edge_gt",
    coefficient_role = "coefficient_role_gt"
  )
  for (source_name in names(optional_gt)) {
    if (source_name %in% names(gt_positive)) {
      values <- gt_positive[[source_name]][gt_index]
      values[!universe$is_true_edge] <- NA
      universe[[optional_gt[[source_name]]]] <- values
    }
  }
  if ("is_primary_evaluable_edge_gt" %in% names(universe)) {
    excluded_true_edge <- universe$is_true_edge &
      !is.na(universe$is_primary_evaluable_edge_gt) &
      !as.logical(universe$is_primary_evaluable_edge_gt)
    universe$is_primary_evaluation_universe[excluded_true_edge] <- FALSE
  }

  universe$scenario <- scenario
  universe$seed <- as.integer(seed)
  universe$edge_row <- NULL
  core_columns <- c(
    "scenario", "seed", "cell_type", "regulator", "target",
    "is_candidate", "is_true_edge", "is_dynamic_gt",
    "is_skeleton_false_negative", "is_skeleton_false_positive",
    "target_has_exogenous_clock_input", "is_primary_evaluation_universe",
    "beta0_gt", "beta_cos_gt", "beta_sin_gt", "amplitude_gt",
    "phase_rad_gt"
  )
  provenance_columns <- intersect(unname(optional_gt), names(universe))
  universe[c(core_columns, provenance_columns)]
}

validate_evaluation_universe <- function(universe) {
  coefficient <- c("beta0_gt", "beta_cos_gt", "beta_sin_gt")
  if (anyDuplicated(
      universe[c("scenario", "seed", "cell_type", "regulator", "target")])) {
    stop("evaluation universe contains duplicate edge rows")
  }
  if (any(!is.finite(as.matrix(universe[coefficient])))) {
    stop("GT coefficients must be finite")
  }
  null <- !universe$is_true_edge
  if (any(as.matrix(universe[null, coefficient, drop = FALSE]) != 0)) {
    stop("non-true edges must have zero GT coefficients")
  }
  invisible(universe)
}

ground_truth_weight_at_time <- function(beta0, beta_cos, beta_sin, time_h) {
  theta <- 2 * pi * as.numeric(time_h) / 24
  as.numeric(beta0) + as.numeric(beta_cos) * cos(theta) +
    as.numeric(beta_sin) * sin(theta)
}

format_ground_truth_function <- function(beta0, beta_cos, beta_sin) {
  coefficient <- list(
    beta0 = as.numeric(beta0),
    beta_cos = as.numeric(beta_cos),
    beta_sin = as.numeric(beta_sin)
  )
  lengths <- vapply(coefficient, length, integer(1))
  if (length(unique(lengths)) != 1L || any(lengths < 1L) ||
      any(!is.finite(unlist(coefficient, use.names = FALSE)))) {
    stop("ground-truth function coefficients must be aligned and finite")
  }
  format_number <- function(value) {
    value[value == 0] <- 0
    sprintf("%.15g", value)
  }
  paste0(
    "W(t) = ", format_number(coefficient$beta0),
    ifelse(coefficient$beta_cos < 0, " - ", " + "),
    format_number(abs(coefficient$beta_cos)), "*cos(2*pi*t/24)",
    ifelse(coefficient$beta_sin < 0, " - ", " + "),
    format_number(abs(coefficient$beta_sin)), "*sin(2*pi*t/24); ",
    "t_unit=hours"
  )
}

build_edge_function_gt <- function(universe) {
  validate_evaluation_universe(universe)
  functions <- universe[universe$is_true_edge, , drop = FALSE]
  functions$absolute_amplitude_gt <- sqrt(
    functions$beta_cos_gt^2 + functions$beta_sin_gt^2
  )
  functions$relative_amplitude_gt <- ifelse(
    abs(functions$beta0_gt) > 1e-12,
    functions$absolute_amplitude_gt / abs(functions$beta0_gt),
    NA_real_
  )
  functions$phase_rad_gt <- ifelse(
    functions$absolute_amplitude_gt > 1e-12,
    atan2(functions$beta_sin_gt, functions$beta_cos_gt) %% (2 * pi),
    NA_real_
  )
  functions$phase_h_gt <- functions$phase_rad_gt * 24 / (2 * pi)
  functions$period_h <- 24
  functions[["function"]] <- format_ground_truth_function(
    functions$beta0_gt, functions$beta_cos_gt, functions$beta_sin_gt
  )
  functions
}

build_ground_truth_snapshots <- function(
    edge_functions, time_h = 0:23) {
  time_h <- as.numeric(time_h)
  if (!nrow(edge_functions) || !length(time_h) || any(!is.finite(time_h)) ||
      any(time_h < 0) || any(time_h >= 24) || anyDuplicated(time_h)) {
    stop("ground-truth snapshot times must be unique finite values in [0, 24)")
  }
  keep <- c(
    "scenario", "seed", "cell_type", "regulator", "target",
    "is_dynamic_gt", "beta0_gt", "beta_cos_gt", "beta_sin_gt"
  )
  missing <- setdiff(keep, names(edge_functions))
  if (length(missing)) {
    stop("edge function GT is missing: ", paste(missing, collapse = ", "))
  }
  index <- rep(seq_len(nrow(edge_functions)), times = length(time_h))
  snapshots <- edge_functions[index, keep, drop = FALSE]
  snapshots$time_h <- rep(time_h, each = nrow(edge_functions))
  snapshots$theta_rad <- 2 * pi * snapshots$time_h / 24
  snapshots$weight_gt <- ground_truth_weight_at_time(
    snapshots$beta0_gt, snapshots$beta_cos_gt,
    snapshots$beta_sin_gt, snapshots$time_h
  )
  rownames(snapshots) <- NULL
  snapshots
}

validate_ground_truth_function_exports <- function(
    edge_functions, snapshots, tolerance = 1e-12) {
  key_columns <- c("scenario", "seed", "cell_type", "regulator", "target")
  if (anyDuplicated(edge_functions[key_columns]) ||
      anyDuplicated(snapshots[c(key_columns, "time_h")])) {
    stop("ground-truth functions or snapshots contain duplicate rows")
  }
  expected_function <- format_ground_truth_function(
    edge_functions$beta0_gt, edge_functions$beta_cos_gt,
    edge_functions$beta_sin_gt
  )
  if (!identical(tail(names(edge_functions), 1L), "function") ||
      !identical(edge_functions[["function"]], expected_function)) {
    stop("ground-truth function must be the final column with numeric coefficients")
  }
  reconstructed <- ground_truth_weight_at_time(
    snapshots$beta0_gt, snapshots$beta_cos_gt,
    snapshots$beta_sin_gt, snapshots$time_h
  )
  if (any(!is.finite(reconstructed)) ||
      max(abs(reconstructed - snapshots$weight_gt)) > tolerance) {
    stop("ground-truth snapshots do not match W(t) coefficients")
  }
  at_zero <- ground_truth_weight_at_time(
    edge_functions$beta0_gt, edge_functions$beta_cos_gt,
    edge_functions$beta_sin_gt, 0
  )
  at_24 <- ground_truth_weight_at_time(
    edge_functions$beta0_gt, edge_functions$beta_cos_gt,
    edge_functions$beta_sin_gt, 24
  )
  if (max(abs(at_zero - at_24)) > tolerance) {
    stop("ground-truth edge functions are not exactly 24-hour periodic")
  }
  edge_key <- do.call(paste, c(edge_functions[key_columns], sep = "\r"))
  snapshot_key <- do.call(paste, c(snapshots[key_columns], sep = "\r"))
  split_weight <- split(snapshots$weight_gt, snapshot_key)
  weight_range_by_key <- vapply(
    split_weight, function(value) diff(range(value)), numeric(1)
  )
  weight_range <- unname(weight_range_by_key[edge_key])
  if (anyNA(weight_range)) {
    stop("ground-truth snapshots do not cover every edge function")
  }
  dynamic <- edge_functions$is_dynamic_gt
  if (any(weight_range[!dynamic] > tolerance) ||
      any(weight_range[dynamic] <= tolerance)) {
    stop("static/dynamic GT labels disagree with W(t) snapshots")
  }
  invisible(TRUE)
}

ground_truth_output_paths <- function(out_dir, time_h = 0:23) {
  snapshot_dir <- file.path(out_dir, "snapshots")
  snapshot_names <- sprintf("grn_snapshot_t%02d.csv", as.integer(time_h))
  c(
    evaluation_universe = file.path(out_dir, "evaluation_universe.csv"),
    edge_functions = file.path(out_dir, "edge_functions.csv"),
    snapshot_index = file.path(snapshot_dir, "snapshot_index.csv"),
    zt_snapshots_long = file.path(out_dir, "zt_snapshots_long.csv"),
    setNames(file.path(snapshot_dir, snapshot_names), paste0("snapshot_t", time_h))
  )
}

legacy_ground_truth_filenames <- function() c(
  "gt_L1_edge_existence.csv", "gt_L2_edge_direction.csv",
  "gt_L3_edge_rhythmicity.csv", "gt_L4_edge_amplitude.csv",
  "gt_L5_edge_phase.csv", "gt_L6_temporal_weights.csv",
  "gt_edges_summary.csv", "gt_manifest.json"
)

legacy_ground_truth_output_paths <- function(out_dir, cell_types) {
  cell_types <- sort(unique(as.character(cell_types)))
  if (!length(cell_types) || any(!grepl("^[A-Za-z0-9_.-]+$", cell_types))) {
    stop("cell types are invalid for legacy ground-truth directories")
  }
  paths <- c(
    legacy_index = file.path(out_dir, "legacy", "legacy_manifest.csv"),
    gt_manifest = file.path(out_dir, "gt_manifest.json")
  )
  for (cell_type in cell_types) {
    ct_paths <- file.path(
      out_dir, "legacy", cell_type, legacy_ground_truth_filenames()
    )
    names(ct_paths) <- paste0("legacy_", cell_type, ":", basename(ct_paths))
    paths <- c(paths, ct_paths)
  }
  paths
}

build_legacy_ground_truth_tables <- function(
    edge_functions, gene_names, snapshot_time_h = 0:23,
    rhythmic_threshold = 1e-12) {
  gene_names <- as.character(gene_names)
  reg_index <- match(edge_functions$regulator, gene_names) - 1L
  target_index <- match(edge_functions$target, gene_names) - 1L
  if (anyNA(reg_index) || anyNA(target_index)) {
    stop("legacy ground truth contains genes outside the exported gene axis")
  }
  amplitude <- edge_functions$absolute_amplitude_gt
  rhythmic <- amplitude > rhythmic_threshold
  edge_type <- ifelse(
    edge_functions$beta0_gt > 0, "activation",
    ifelse(edge_functions$beta0_gt < 0, "repression", "none")
  )
  base <- list(
    regulator_name = edge_functions$regulator,
    target_name = edge_functions$target,
    regulator_idx_0based = as.integer(reg_index),
    target_idx_0based = as.integer(target_index)
  )
  l1 <- data.frame(base, edge_exists = 1L, stringsAsFactors = FALSE)
  l2 <- data.frame(
    base, base_weight = edge_functions$beta0_gt,
    edge_direction = as.integer(sign(edge_functions$beta0_gt)),
    edge_type = edge_type, stringsAsFactors = FALSE
  )
  l3 <- data.frame(
    base, amplitude = amplitude, rhythmic_threshold = rhythmic_threshold,
    is_rhythmic_edge = as.integer(rhythmic), stringsAsFactors = FALSE
  )
  l4 <- data.frame(base, amplitude = amplitude, stringsAsFactors = FALSE)
  l5 <- data.frame(
    base, amplitude = amplitude, phase_h = edge_functions$phase_h_gt,
    is_rhythmic_edge = as.integer(rhythmic),
    phase_h_masked = ifelse(rhythmic, edge_functions$phase_h_gt, NA_real_),
    stringsAsFactors = FALSE
  )
  snapshots <- build_ground_truth_snapshots(edge_functions, snapshot_time_h)
  l6 <- data.frame(
    snapshot_id = match(snapshots$time_h, snapshot_time_h),
    zt_time_h = snapshots$time_h,
    regulator_idx_0based = match(snapshots$regulator, gene_names) - 1L,
    target_idx_0based = match(snapshots$target, gene_names) - 1L,
    regulator_name = snapshots$regulator,
    target_name = snapshots$target,
    instantaneous_weight = snapshots$weight_gt,
    stringsAsFactors = FALSE
  )
  summary <- data.frame(
    base, edge_exists = 1L, base_weight = edge_functions$beta0_gt,
    edge_direction = as.integer(sign(edge_functions$beta0_gt)),
    edge_type = edge_type, is_rhythmic_edge = as.integer(rhythmic),
    amplitude = amplitude, phase_h = edge_functions$phase_h_gt,
    phase_h_masked = ifelse(rhythmic, edge_functions$phase_h_gt, NA_real_),
    stringsAsFactors = FALSE
  )
  summary[["function"]] <- edge_functions[["function"]]
  list(l1 = l1, l2 = l2, l3 = l3, l4 = l4, l5 = l5, l6 = l6,
       summary = summary)
}

export_legacy_ground_truth <- function(
    edge_functions, gene_names, out_dir, snapshot_time_h = 0:23,
    rhythmic_threshold = 1e-12) {
  cell_types <- sort(unique(as.character(edge_functions$cell_type)))
  paths <- legacy_ground_truth_output_paths(out_dir, cell_types)
  index <- data.frame(
    cell_type = cell_types,
    relative_directory = file.path("legacy", cell_types),
    n_edges = integer(length(cell_types)),
    n_dynamic_edges = integer(length(cell_types)),
    rhythmic_threshold = rhythmic_threshold,
    stringsAsFactors = FALSE
  )
  filenames <- legacy_ground_truth_filenames()
  for (i in seq_along(cell_types)) {
    cell_type <- cell_types[[i]]
    ct_dir <- file.path(out_dir, "legacy", cell_type)
    dir.create(ct_dir, recursive = TRUE, showWarnings = FALSE)
    ct_functions <- edge_functions[
      edge_functions$cell_type == cell_type, , drop = FALSE
    ]
    tables <- build_legacy_ground_truth_tables(
      ct_functions, gene_names, snapshot_time_h, rhythmic_threshold
    )
    csv_tables <- tables[c("l1", "l2", "l3", "l4", "l5", "l6", "summary")]
    csv_names <- filenames[seq_along(csv_tables)]
    for (j in seq_along(csv_tables)) {
      utils::write.csv(
        csv_tables[[j]], file.path(ct_dir, csv_names[[j]]),
        row.names = FALSE, fileEncoding = "UTF-8", na = ""
      )
    }
    index$n_edges[[i]] <- nrow(ct_functions)
    index$n_dynamic_edges[[i]] <- sum(ct_functions$is_dynamic_gt)
    jsonlite::write_json(
      list(
        schema_version = "legacy-cell-type-gt-v1",
        cell_type = cell_type, period_h = 24,
        rhythmic_threshold = rhythmic_threshold,
        n_edges = nrow(ct_functions),
        n_dynamic_edges = sum(ct_functions$is_dynamic_gt),
        files = as.list(setNames(
          filenames[1:7],
          c(paste0("gt_L", 1:6), "gt_summary")
        )),
        coefficient_source = "ground_truth/edge_functions.csv",
        summary_function_column = "function",
        weight_formula = paste0(
          "beta0_gt + beta_cos_gt*cos(2*pi*time_h/24) + ",
          "beta_sin_gt*sin(2*pi*time_h/24)"
        )
      ),
      file.path(ct_dir, "gt_manifest.json"), auto_unbox = TRUE,
      pretty = TRUE, null = "null"
    )
  }
  dir.create(dirname(paths[["legacy_index"]]), recursive = TRUE,
             showWarnings = FALSE)
  utils::write.csv(
    index, paths[["legacy_index"]], row.names = FALSE,
    fileEncoding = "UTF-8"
  )
  jsonlite::write_json(
    list(
      schema_version = "continuous-edge-gt-with-legacy-views-v2",
      authoritative_files = list(
        evaluation_universe = "evaluation_universe.csv",
        edge_functions = "edge_functions.csv",
        snapshots = "snapshots/",
        zt_snapshots_long = "zt_snapshots_long.csv"
      ),
      edge_function_column = "function",
      edge_function_time_unit = "hours",
      legacy_layout = "legacy/<cell_type>/",
      legacy_cell_types = as.list(cell_types),
      legacy_index = "legacy/legacy_manifest.csv"
    ),
    paths[["gt_manifest"]], auto_unbox = TRUE, pretty = TRUE, null = "null"
  )
  invisible(paths)
}

export_ground_truth <- function(
    universe, out_dir, snapshot_time_h = 0:23,
    zt_time_h = c(0, 4, 8, 12, 16, 20), gene_names = NULL) {
  validate_evaluation_universe(universe)
  dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
  paths <- ground_truth_output_paths(out_dir, snapshot_time_h)
  dir.create(dirname(paths[["snapshot_index"]]), recursive = TRUE,
             showWarnings = FALSE)
  utils::write.csv(
    universe, paths[["evaluation_universe"]], row.names = FALSE,
    fileEncoding = "UTF-8"
  )
  functions <- build_edge_function_gt(universe)
  snapshots <- build_ground_truth_snapshots(functions, snapshot_time_h)
  validate_ground_truth_function_exports(functions, snapshots)
  utils::write.csv(
    functions, paths[["edge_functions"]], row.names = FALSE,
    fileEncoding = "UTF-8"
  )
  snapshot_index <- data.frame(
    snapshot_index = seq_along(snapshot_time_h),
    snapshot_index_0b = seq_along(snapshot_time_h) - 1L,
    time_h = as.numeric(snapshot_time_h),
    theta_rad = 2 * pi * as.numeric(snapshot_time_h) / 24,
    filename = basename(paths[paste0("snapshot_t", snapshot_time_h)]),
    stringsAsFactors = FALSE
  )
  utils::write.csv(
    snapshot_index, paths[["snapshot_index"]], row.names = FALSE,
    fileEncoding = "UTF-8"
  )
  for (time in snapshot_time_h) {
    rows <- snapshots$time_h == time
    utils::write.csv(
      snapshots[rows, , drop = FALSE], paths[[paste0("snapshot_t", time)]],
      row.names = FALSE, fileEncoding = "UTF-8"
    )
  }
  if (any(!zt_time_h %in% snapshot_time_h)) {
    stop("all requested ZT snapshots must be present in snapshot_time_h")
  }
  utils::write.csv(
    snapshots[snapshots$time_h %in% zt_time_h, , drop = FALSE],
    paths[["zt_snapshots_long"]], row.names = FALSE,
    fileEncoding = "UTF-8"
  )
  if (!is.null(gene_names)) {
    if (!requireNamespace("jsonlite", quietly = TRUE)) {
      stop("jsonlite is required for legacy ground-truth export")
    }
    legacy_paths <- export_legacy_ground_truth(
      functions, gene_names, out_dir, snapshot_time_h
    )
    paths <- c(paths, legacy_paths)
  }
  invisible(paths)
}
