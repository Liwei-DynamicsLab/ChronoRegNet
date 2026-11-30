validate_waveform_settings <- function(settings) {
  if (!is.list(settings) || !settings$arm %in% c("random_phase_h1", "periodic_spline") ||
      !identical(as.numeric(settings$phi_seed), 42) ||
      !identical(as.numeric(settings$dense_grid_points), 384)) {
    stop("Waveform pilot settings are not the prespecified seed-42 protocol")
  }
  invisible(settings)
}

candidate_spline_shape <- local({
  cached <- NULL
  function() {
    if (!is.null(cached)) return(cached)
    knot_x <- 2 * pi * (0:8) / 8
    knot_y <- c(1, 0.5, -0.5, -1, -0.25, 0.2, 0.5, 0.25, 1)
    raw <- stats::splinefun(knot_x, knot_y, method = "periodic")
    mean <- stats::integrate(raw, 0, 2 * pi, rel.tol = 1e-11)$value / (2 * pi)
    rms <- sqrt(stats::integrate(function(x) (raw(x) - mean)^2,
      0, 2 * pi, rel.tol = 1e-11)$value / (2 * pi))
    scale <- (1 / sqrt(2)) / rms
    value <- function(x) (raw(x %% (2 * pi)) - mean) * scale
    hc <- stats::integrate(function(x) value(x) * cos(x), 0, 2 * pi,
      rel.tol = 1e-10)$value / pi
    hs <- stats::integrate(function(x) value(x) * sin(x), 0, 2 * pi,
      rel.tol = 1e-10)$value / pi
    cached <<- list(value = value, raw = raw, mean = mean, scale = scale,
      knot_x = knot_x, knot_y = knot_y, h1_cos = hc, h1_sin = hs)
    cached
  }
})

prepare_candidate_waveform <- function(effective, phi, settings) {
  validate_waveform_settings(settings)
  effective$waveform_arm <- settings$arm
  effective$waveform_phi <- phi
  effective$beta_cos_frozen_atac <- effective$beta_cos
  effective$beta_sin_frozen_atac <- effective$beta_sin
  effective$waveform_scale <- sqrt(effective$beta_cos^2 + effective$beta_sin^2)
  if (settings$arm == "random_phase_h1") {
    effective$beta_cos <- effective$waveform_scale * cos(phi)
    effective$beta_sin <- effective$waveform_scale * sin(phi)
  } else {
    shape <- candidate_spline_shape()
    effective$beta_cos <- effective$waveform_scale *
      (shape$h1_cos * cos(phi) - shape$h1_sin * sin(phi))
    effective$beta_sin <- effective$waveform_scale *
      (shape$h1_cos * sin(phi) + shape$h1_sin * cos(phi))
  }
  effective
}

waveform_weight <- function(coefficients, theta) {
  if (is.null(coefficients$waveform_arm)) stop("Waveform object lacks its arm identity")
  shifted <- theta - coefficients$waveform_phi
  shape <- if (coefficients$waveform_arm == "random_phase_h1") cos(shifted) else
    candidate_spline_shape()$value(shifted)
  coefficients$beta0 + coefficients$waveform_scale * shape
}

waveform_gt_weights <- function(gt, theta) {
  shifted <- theta - gt$waveform_phi_rad
  shape <- if (unique(gt$waveform_arm) == "random_phase_h1") cos(shifted) else
    candidate_spline_shape()$value(shifted)
  gt$beta0 + gt$waveform_scale * shape
}

export_waveform_ground_truth <- function(gt, candidate_edges, out_dir, settings) {
  validate_waveform_settings(settings)
  dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
  universe <- build_evaluation_universe(gt, candidate_edges, settings$arm, 42L)
  names(universe)[names(universe) == "beta_cos_gt"] <- "beta_cos_h1_projection_reference"
  names(universe)[names(universe) == "beta_sin_gt"] <- "beta_sin_h1_projection_reference"
  names(universe)[names(universe) == "amplitude_gt"] <- "amplitude_h1_projection_reference"
  names(universe)[names(universe) == "phase_rad_gt"] <- "phase_h1_projection_reference"
  key <- function(x) paste(x$cell_type, x$regulator, x$target, sep = "\r")
  index <- match(key(universe), key(gt))
  universe$waveform_arm <- settings$arm
  universe$waveform_scale_gt <- ifelse(universe$is_true_edge, gt$waveform_scale[index], 0)
  universe$waveform_phi_rad_gt <- ifelse(universe$is_true_edge, gt$waveform_phi_rad[index], NA_real_)
  universe$is_dynamic_gt <- universe$is_true_edge & universe$waveform_scale_gt > 1e-12
  write.csv(universe, file.path(out_dir, "evaluation_universe.csv"), row.names = FALSE)
  functions <- gt
  names(functions)[names(functions) == "beta_cos"] <- "beta_cos_h1_projection_reference"
  names(functions)[names(functions) == "beta_sin"] <- "beta_sin_h1_projection_reference"
  functions$function_definition <- if (settings$arm == "random_phase_h1")
    "W(theta)=beta0+waveform_scale*cos(theta-waveform_phi_rad)" else
    "W(theta)=beta0+waveform_scale*(periodic_cubic_spline((theta-waveform_phi_rad) mod 2pi)-shape_mean)*shape_scale"
  functions$dynamic_rms_gt <- functions$waveform_scale / sqrt(2)
  functions$coefficient_role <- "effective_full_waveform_multiplying_latent_log_state"
  write.csv(functions, file.path(out_dir, "edge_functions_full_waveform.csv"), row.names = FALSE)
  spline <- candidate_spline_shape()
  write.csv(data.frame(theta_rad = spline$knot_x, raw_value = spline$knot_y),
    file.path(out_dir, "periodic_spline_knots.csv"), row.names = FALSE)
  grid <- 2 * pi * (0:(settings$dense_grid_points - 1L)) / settings$dense_grid_points
  write.csv(data.frame(grid_index_0based = 0:(length(grid) - 1L),
    theta_rad = grid, time_h = grid * 24 / (2 * pi)),
    file.path(out_dir, "dense_grid.csv"), row.names = FALSE)
  dense_dir <- file.path(out_dir, "dense_grid_full_waveform")
  dir.create(dense_dir)
  for (ct in sort(unique(gt$cell_type))) {
    edges <- gt[gt$cell_type == ct, , drop = FALSE]
    values <- vapply(grid, function(t) waveform_gt_weights(edges, t), numeric(nrow(edges)))
    colnames(values) <- sprintf("w%03d", 0:(length(grid) - 1L))
    connection <- gzfile(file.path(dense_dir, paste0(ct, ".csv.gz")), "wt")
    write.csv(cbind(edges[c("cell_type", "regulator", "target")], values),
      connection, row.names = FALSE)
    close(connection)
  }
  zt <- c(0, 4, 8, 12, 16, 20)
  snapshot <- do.call(rbind, lapply(zt, function(t) {
    rows <- gt[c("cell_type", "regulator", "target")]
    rows$time_h <- t
    rows$weight_gt <- waveform_gt_weights(gt, t * 2 * pi / 24)
    rows
  }))
  write.csv(snapshot, file.path(out_dir, "zt_snapshots_full_waveform.csv"), row.names = FALSE)
  write_json_utf8(list(schema_version = "full-waveform-ground-truth-v1",
    arm = settings$arm, exact_ODE_and_GT_weight_function = TRUE,
    primary_truth = "edge_functions_full_waveform.csv + periodic_spline_knots.csv",
    dense_truth = "dense_grid_full_waveform/<CT>.csv.gz",
    dense_grid_points = settings$dense_grid_points, period_h = 24,
    shape_mean = spline$mean, shape_scale = spline$scale,
    dynamic_rms = "waveform_scale/sqrt(2)",
    first_harmonic_columns_role = "projection_reference_only_never_spline_truth",
    non_true_edge_truth = 0, phi_seed = settings$phi_seed,
    original_beta0_and_dynamic_RMS_preserved = TRUE,
    ATAC_observation = "frozen_original_independent_H1_observation_shared_between_arms"),
    file.path(out_dir, "gt_manifest.json"))
  invisible(out_dir)
}
