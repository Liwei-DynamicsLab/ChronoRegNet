weighted_target_sum <- function(target_index, values, n_genes) {
  out <- numeric(n_genes)
  if (!length(values)) return(out)
  sums <- rowsum(values, group = target_index, reorder = FALSE)
  out[as.integer(rownames(sums))] <- sums[, 1L]
  out
}

effective_periodic_edge_coefficients <- function(
    beta0, beta_cos, beta_sin, base_weight, amplitude,
    regulator_index, target_index, equilibrium, state_floor,
    degradation, is_active, n_genes, normalize_drive) {
  n_edges <- length(beta0)
  aligned <- vapply(list(beta_cos, beta_sin, base_weight, amplitude,
                         regulator_index, target_index, is_active), length, integer(1))
  if (!n_edges || any(aligned != n_edges) || length(equilibrium) != n_genes ||
      any(!is.finite(c(beta0, beta_cos, beta_sin, base_weight, amplitude, equilibrium))) ||
      !is.finite(state_floor) || state_floor <= 0 ||
      !is.finite(degradation) || degradation <= 0 ||
      any(regulator_index < 1L | regulator_index > n_genes) ||
      any(target_index < 1L | target_index > n_genes)) {
    stop("Invalid periodic-edge coefficient inputs")
  }
  is_active <- as.logical(is_active)
  if (anyNA(is_active)) stop("Edge activity contains missing values")
  factor <- as.numeric(is_active)
  capacity <- rep(NA_real_, n_genes)
  if (isTRUE(normalize_drive)) {
    capacity <- weighted_target_sum(target_index,
      abs(base_weight) * (1 + abs(amplitude)) * factor, n_genes)
    regulator_reference <- pmax(equilibrium[regulator_index], state_floor)
    target_reference <- pmax(equilibrium[target_index], state_floor)
    valid <- is_active & capacity[target_index] > 1e-12
    factor[] <- 0
    factor[valid] <- degradation * target_reference[valid] /
      (capacity[target_index[valid]] * regulator_reference[valid])
  }
  result <- list(beta0 = beta0 * factor, beta_cos = beta_cos * factor,
                 beta_sin = beta_sin * factor, normalization_factor = factor,
                 target_capacity = capacity)
  result$static_reference_drive <- weighted_target_sum(target_index,
    result$beta0 * equilibrium[regulator_index], n_genes)
  result
}

validate_periodic_ode_config <- function(cfg) {
  required <- c("N_PHASE_STEPS", "BURN_IN_CYCLES", "DEGRADATION", "EDGE_STRENGTH",
                "LATENT_CELL_SD", "CT_EDGE_SD", "CT_SPECIFIC_EDGE_FRACTION",
                "CT_SPECIFIC_ACTIVE_FRACTION", "CELL_CHUNK_SIZE")
  if (length(setdiff(required, names(cfg)))) stop("Periodic ODE configuration is incomplete")
  if (cfg$N_PHASE_STEPS < 8L || cfg$N_PHASE_STEPS %% 1 ||
      cfg$BURN_IN_CYCLES < 2L || cfg$BURN_IN_CYCLES %% 1 ||
      cfg$DEGRADATION <= 0 || cfg$EDGE_STRENGTH < 0 ||
      cfg$LATENT_CELL_SD < 0 || cfg$CT_EDGE_SD < 0 ||
      cfg$CT_SPECIFIC_EDGE_FRACTION < 0 || cfg$CT_SPECIFIC_EDGE_FRACTION > 1 ||
      cfg$CT_SPECIFIC_ACTIVE_FRACTION <= 0 || cfg$CT_SPECIFIC_ACTIVE_FRACTION > 1 ||
      cfg$CELL_CHUNK_SIZE < 1L) stop("Invalid periodic ODE configuration")
  if (isTRUE(cfg$PHASE_SIGNAL_STABILIZATION$ENABLED)) {
    stop("Post-hoc latent trajectory stabilization is forbidden")
  }
  if (!is.null(cfg$CLOCK_INPUT_AMPLITUDE) &&
      (!is.finite(cfg$CLOCK_INPUT_AMPLITUDE) || cfg$CLOCK_INPUT_AMPLITUDE < 0 ||
       cfg$CLOCK_INPUT_AMPLITUDE > 1)) stop("Invalid exogenous clock amplitude")
  invisible(cfg)
}

make_cell_type_edge_activity <- function(edge, cell_type, cfg, seed) {
  levels <- sort(unique(as.character(cell_type)))
  core <- if ("is_curated_core_clock" %in% names(edge)) {
    as.logical(edge$is_curated_core_clock)
  } else rep(FALSE, nrow(edge))
  if (anyNA(core)) stop("Core-edge identity contains missing values")
  set.seed(seed)
  variable <- !core & runif(nrow(edge)) < cfg$CT_SPECIFIC_EDGE_FRACTION
  active <- matrix(TRUE, nrow(edge), length(levels), dimnames = list(NULL, levels))
  if (length(levels) > 1L && any(variable)) {
    n_active <- min(length(levels) - 1L,
                    max(1L, ceiling(length(levels) * cfg$CT_SPECIFIC_ACTIVE_FRACTION)))
    active[variable, ] <- FALSE
    for (i in which(variable)) active[i, sample.int(length(levels), n_active)] <- TRUE
  }
  list(active = active, variable = variable, cell_types = levels,
       n_shared = sum(!variable), n_variable = sum(variable))
}

periodic_drift <- function(state, theta, coefficients, regulator_index,
                           target_index, basal, degradation, clock_index,
                           clock_phase, clock_scale) {
  weight <- waveform_weight(coefficients, theta)
  regulation <- weighted_target_sum(target_index, weight * state[regulator_index],
                                    length(state))
  forcing <- numeric(length(state))
  if (length(clock_index)) forcing[clock_index] <- clock_scale * cos(theta - clock_phase)
  basal + forcing + regulation - degradation * state
}

integrate_periodic_state <- function(equilibrium, coefficients, regulator_index,
                                     target_index, basal, cfg, clock_index,
                                     clock_phase, clock_scale) {
  n_steps <- as.integer(cfg$N_PHASE_STEPS)
  grid <- 2 * pi * (0:(n_steps - 1L)) / n_steps
  step_size <- 2 * pi / n_steps
  state <- as.numeric(equilibrium)
  last <- previous <- matrix(0, n_steps, length(state))
  drift <- matrix(0, n_steps, length(state))
  minimum <- min(state)
  maximum <- max(state)
  derivative <- function(value, theta) periodic_drift(value, theta, coefficients,
    regulator_index, target_index, basal, cfg$DEGRADATION,
    clock_index, clock_phase, clock_scale)
  for (cycle in seq_len(cfg$BURN_IN_CYCLES)) {
    for (j in seq_len(n_steps)) {
      theta <- grid[j]
      k1 <- derivative(state, theta)
      if (cycle == cfg$BURN_IN_CYCLES - 1L) previous[j, ] <- state
      if (cycle == cfg$BURN_IN_CYCLES) {
        last[j, ] <- state
        drift[j, ] <- k1
      }
      k2 <- derivative(state + step_size * k1 / 2, theta + step_size / 2)
      k3 <- derivative(state + step_size * k2 / 2, theta + step_size / 2)
      k4 <- derivative(state + step_size * k3, theta + step_size)
      state <- state + step_size * (k1 + 2 * k2 + 2 * k3 + k4) / 6
      minimum <- min(minimum, state)
      maximum <- max(maximum, state)
      if (any(!is.finite(state)) || maximum > 30) stop("Periodic integration is unstable")
      if (minimum < -1e-10) {
        ids <- which(state < -1e-10)
        condition <- simpleError(paste0("The unprojected state became negative: ",
          format(minimum), "; no clipping or trajectory rescue was applied"))
        condition$diagnostic <- data.frame(gene_index = ids, cycle = cycle,
          theta = theta + step_size, state = state[ids],
          equilibrium = equilibrium[ids], basal = basal[ids])
        stop(condition)
      }
    }
  }
  closure <- sqrt(mean((state - last[1L, ])^2))
  cycle_rmse <- sqrt(mean((last - previous)^2))
  list(theta = grid, state = last, drift = drift, cycle_end_state = state,
       diagnostics = list(integrator = "RK4", phase_label = "state_before_update",
         state_min = minimum, state_max = maximum, state_clip_count = 0L,
         last_two_cycle_rmse = cycle_rmse,
         last_two_cycle_relative_rmse = cycle_rmse / max(sqrt(mean(last^2)), 1e-12),
         periodic_closure_rmse = closure))
}

interpolate_periodic_trajectory <- function(trajectory, theta) {
  n_steps <- nrow(trajectory)
  position <- (theta %% (2 * pi)) * n_steps / (2 * pi)
  lower <- floor(position)
  fraction <- position - lower
  first <- lower + 1L
  second <- (lower + 1L) %% n_steps + 1L
  trajectory[first, , drop = FALSE] * (1 - fraction) +
    trajectory[second, , drop = FALSE] * fraction
}

validate_multitrajectory_config <- function(cfg) {
  settings <- cfg$MULTI_TRAJECTORY
  if (is.null(settings) || !isTRUE(settings$ENABLED)) return(NULL)
  if (length(settings$N_TRAJECTORIES) != 1L ||
      !is.finite(settings$N_TRAJECTORIES) || settings$N_TRAJECTORIES < 2L ||
      settings$N_TRAJECTORIES %% 1 || length(settings$INITIAL_LOG_SD) != 1L ||
      !is.finite(settings$INITIAL_LOG_SD) || settings$INITIAL_LOG_SD <= 0) {
    stop("Invalid multi-trajectory configuration")
  }
  settings
}

integrate_open_trajectory <- function(initial, coefficients, regulator_index,
                                      target_index, basal, cfg, clock_index,
                                      clock_phase, clock_scale) {
  n_steps <- as.integer(cfg$N_PHASE_STEPS)
  grid <- seq(0, 2 * pi, length.out = n_steps + 1L)
  h <- 2 * pi / n_steps
  state <- as.numeric(initial)
  values <- drift <- matrix(0, length(grid), length(state))
  derivative <- function(value, phase) periodic_drift(value, phase, coefficients,
    regulator_index, target_index, basal, cfg$DEGRADATION,
    clock_index, clock_phase, clock_scale)
  for (j in seq_along(grid)) {
    if (any(!is.finite(state)) || min(state) < -1e-10 || max(state) > 30) {
      stop("An open trajectory left the permitted unprojected state domain")
    }
    values[j, ] <- state
    k1 <- derivative(state, grid[j])
    drift[j, ] <- k1
    if (j == length(grid)) break
    k2 <- derivative(state + h * k1 / 2, grid[j] + h / 2)
    k3 <- derivative(state + h * k2 / 2, grid[j] + h / 2)
    k4 <- derivative(state + h * k3, grid[j] + h)
    state <- state + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
  }
  list(theta = grid, state = values, drift = drift)
}

integrate_initial_condition_ensemble <- function(reference, coefficients,
    regulator_index, target_index, basal, cfg, clock_index, clock_phase,
    clock_scale, seed) {
  settings <- validate_multitrajectory_config(cfg)
  if (is.null(settings)) stop("Multi-trajectory integration is not enabled")
  n <- as.integer(settings$N_TRAJECTORIES)
  initial <- matrix(reference$state[1L, ], n, ncol(reference$state), byrow = TRUE)
  set.seed(seed)
  for (i in seq.int(2L, n)) {
    initial[i, ] <- initial[i, ] * exp(rnorm(ncol(initial), 0, settings$INITIAL_LOG_SD))
  }
  traces <- lapply(seq_len(n), function(i) integrate_open_trajectory(initial[i, ],
    coefficients, regulator_index, target_index, basal, cfg,
    clock_index, clock_phase, clock_scale))
  rows <- seq_len(cfg$N_PHASE_STEPS)
  list(theta = rep(reference$theta, n),
    state = do.call(rbind, lapply(traces, function(x) x$state[rows, , drop = FALSE])),
    drift = do.call(rbind, lapply(traces, function(x) x$drift[rows, , drop = FALSE])),
    trajectory_id = rep(seq_len(n), each = length(rows)),
    traces = traces, initial_states = initial,
    diagnostics = list(integrator = "RK4", state_clip_count = 0L,
      state_min = min(vapply(traces, function(x) min(x$state), numeric(1))),
      state_max = max(vapply(traces, function(x) max(x$state), numeric(1))),
      n_trajectories = n, initial_log_sd = settings$INITIAL_LOG_SD,
      initial_seed = seed, burn_in_after_perturbation = 0L,
      periodic_wrap_transitions_permitted = FALSE,
      reference_cycle = reference$diagnostics))
}

interpolate_open_trajectory <- function(trajectory, elapsed_phase) {
  if (any(!is.finite(elapsed_phase)) || any(elapsed_phase < 0 | elapsed_phase > 2 * pi)) {
    stop("Elapsed phase is outside the recorded open trajectory")
  }
  n_steps <- nrow(trajectory) - 1L
  position <- elapsed_phase * n_steps / (2 * pi)
  lower <- pmin(floor(position), n_steps - 1L)
  fraction <- position - lower
  trajectory[lower + 1L, , drop = FALSE] * (1 - fraction) +
    trajectory[lower + 2L, , drop = FALSE] * fraction
}

assign_trajectory_ids <- function(stratum, n_trajectories, seed) {
  if (anyNA(stratum) || length(stratum) < n_trajectories) {
    stop("Cell strata cannot support the requested trajectories")
  }
  assignment <- integer(length(stratum))
  set.seed(seed)
  for (group in sort(unique(as.character(stratum)))) {
    rows <- which(as.character(stratum) == group)
    ids <- rep(seq_len(n_trajectories), length.out = length(rows))
    assignment[rows] <- ids[sample.int(length(rows))]
  }
  if (length(unique(assignment)) != n_trajectories) stop("A trajectory has no cells")
  assignment
}

simulate_periodic_edge_ode_rna <- function(
    baseline_counts, theta, cell_type, batch, gene_names, grn_dynamic,
    cfg, seed = 42L, progress_callback = NULL, frozen_design = NULL,
    frozen_equilibrium = NULL, sample_group = NULL) {
  validate_periodic_ode_config(cfg)
  multi <- validate_multitrajectory_config(cfg)
  n_genes <- nrow(baseline_counts)
  n_cells <- ncol(baseline_counts)
  if (length(theta) != n_cells || length(cell_type) != n_cells ||
      length(batch) != n_cells || length(gene_names) != n_genes ||
      any(!is.finite(theta)) || anyNA(cell_type) || anyNA(gene_names) ||
      anyDuplicated(gene_names)) stop("Invalid RNA or metadata axes")
  if (is.null(sample_group)) sample_group <- rep("all", n_cells)
  if (length(sample_group) != n_cells || anyNA(sample_group)) stop("Invalid sample-group axis")
  cell_trajectory <- integer(n_cells)
  required <- c("regulator", "target", "base_weight", "amplitude", "phase_rad")
  if (length(setdiff(required, names(grn_dynamic)))) stop("Design edge fields are incomplete")
  edge <- grn_dynamic
  reg <- match(edge$regulator, gene_names)
  tgt <- match(edge$target, gene_names)
  if (anyNA(reg) || anyNA(tgt) || any(reg == tgt) ||
      anyDuplicated(edge[c("regulator", "target")]) ||
      any(!is.finite(as.matrix(edge[c("base_weight", "amplitude", "phase_rad")])))) {
    stop("Design edges do not match the declared gene axis")
  }
  levels <- sort(unique(as.character(cell_type)))
  keys <- paste(edge$regulator, edge$target, sep = "\r")
  validate_waveform_settings(cfg$WAVEFORM)
  set.seed(cfg$WAVEFORM$phi_seed)
  waveform_phi <- stats::runif(nrow(edge), 0, 2 * pi)
  if (!is.null(frozen_design)) {
    required <- c("cell_type", "regulator", "target", "beta0", "beta_cos", "beta_sin")
    if (length(setdiff(required, names(frozen_design))) ||
        anyDuplicated(frozen_design[c("cell_type", "regulator", "target")])) {
      stop("Frozen CT design is invalid")
    }
    if (any(!paste(frozen_design$regulator, frozen_design$target, sep = "\r") %in% keys)) {
      stop("Frozen CT design contains an unknown edge")
    }
  }
  if (!is.null(frozen_equilibrium) &&
      (!identical(rownames(frozen_equilibrium), as.character(gene_names)) ||
       !all(levels %in% colnames(frozen_equilibrium)))) stop("Frozen equilibrium axis differs")
  activity <- make_cell_type_edge_activity(edge, cell_type, cfg, seed + 17L)
  phase <- clock_phase_hours() * 2 * pi / 24
  clock_index <- match(names(phase), gene_names)
  keep <- !is.na(clock_index)
  clock_names <- names(phase)[keep]
  clock_index <- clock_index[keep]
  clock_phase <- as.numeric(phase[keep])
  amplitude <- if (is.null(cfg$CLOCK_INPUT_AMPLITUDE)) 0 else cfg$CLOCK_INPUT_AMPLITUDE
  state_floor <- if (is.null(cfg$STATE_FLOOR)) log1p(1) else cfg$STATE_FLOOR
  output <- Matrix::Matrix(0, n_genes, n_cells, sparse = TRUE)
  dimnames(output) <- dimnames(baseline_counts)
  all_gt <- mechanisms <- diagnostics <- list()
  emit <- function(fraction, stage, detail) {
    if (is.function(progress_callback)) progress_callback(fraction, stage, detail)
  }
  for (ct in levels) {
    ct_number <- match(ct, levels)
    cells <- which(as.character(cell_type) == ct)
    equilibrium <- if (is.null(frozen_equilibrium)) {
      as.numeric(Matrix::rowMeans(log1p(baseline_counts[, cells, drop = FALSE])))
    } else as.numeric(frozen_equilibrium[, ct])
    if (any(!is.finite(equilibrium)) || any(equilibrium < 0)) stop("Invalid equilibrium state")
    set.seed(seed + 100003L * ct_number)
    if (is.null(frozen_design)) {
      scale <- exp(rnorm(nrow(edge), 0, cfg$CT_EDGE_SD))
      active <- activity$active[, ct]
      b0_design <- cfg$EDGE_STRENGTH * edge$base_weight * scale
      bc_design <- b0_design * edge$amplitude * cos(edge$phase_rad)
      bs_design <- b0_design * edge$amplitude * sin(edge$phase_rad)
    } else {
      selected <- frozen_design[as.character(frozen_design$cell_type) == ct, , drop = FALSE]
      index <- match(keys, paste(selected$regulator, selected$target, sep = "\r"))
      active <- !is.na(index)
      if (!any(active)) stop("Frozen CT design is empty")
      design_columns <- if (all(c("beta0_design", "beta_cos_design", "beta_sin_design") %in% names(selected))) {
        c("beta0_design", "beta_cos_design", "beta_sin_design")
      } else c("beta0", "beta_cos", "beta_sin")
      coefficients <- matrix(0, nrow(edge), 3L)
      coefficients[active, ] <- as.matrix(selected[index[active], design_columns])
      if (any(!is.finite(coefficients))) stop("Frozen CT design coefficients are non-finite")
      b0_design <- coefficients[, 1L]
      bc_design <- coefficients[, 2L]
      bs_design <- coefficients[, 3L]
    }
    effective <- effective_periodic_edge_coefficients(
      b0_design, bc_design, bs_design, edge$base_weight, edge$amplitude,
      reg, tgt, equilibrium, state_floor, cfg$DEGRADATION, active,
      n_genes, isTRUE(cfg$NORMALIZE_DYNAMIC_DRIVE))
    effective <- prepare_candidate_waveform(effective, waveform_phi, cfg$WAVEFORM)
    basal <- cfg$DEGRADATION * equilibrium - effective$static_reference_drive
    clock_scale <- cfg$DEGRADATION * pmax(equilibrium[clock_index], state_floor) * amplitude
    emit((ct_number - 1L) / length(levels), "ODE_START", ct)
    reference <- integrate_periodic_state(equilibrium, effective, reg, tgt, basal,
      cfg, clock_index, clock_phase, clock_scale)
    trajectory <- if (is.null(multi)) reference else integrate_initial_condition_ensemble(
      reference, effective, reg, tgt, basal, cfg, clock_index, clock_phase,
      clock_scale, seed + 300007L * ct_number)
    cell_trajectory[cells] <- if (is.null(multi)) 1L else assign_trajectory_ids(
      sample_group[cells], multi$N_TRAJECTORIES, seed + 400009L * ct_number)
    diagnostics[[ct]] <- trajectory$diagnostics
    mechanisms[[ct]] <- list(theta = trajectory$theta, state = trajectory$state,
      drift = trajectory$drift, cycle_end_state = reference$cycle_end_state,
      reference_cycle = reference,
      trajectory_id = if (is.null(multi)) rep(1L, nrow(trajectory$state)) else trajectory$trajectory_id,
      traces = if (is.null(multi)) NULL else trajectory$traces,
      initial_states = if (is.null(multi)) NULL else trajectory$initial_states,
      equilibrium = equilibrium, basal = basal, degradation = cfg$DEGRADATION,
      clock_index = clock_index, clock_phase = clock_phase, clock_scale = clock_scale,
      regulator_index = reg, target_index = tgt, active = active,
      coefficients = effective, gene_names = gene_names)
    chunks <- split(seq_along(cells), ceiling(seq_along(cells) / cfg$CELL_CHUNK_SIZE))
    set.seed(seed + 200003L * ct_number)
    for (rows in chunks) {
      positions <- cells[rows]
      if (is.null(multi)) {
        eta <- t(interpolate_periodic_trajectory(trajectory$state, theta[positions]))
      } else {
        eta <- matrix(0, n_genes, length(positions))
        for (id in unique(cell_trajectory[positions])) {
          selected <- which(cell_trajectory[positions] == id)
          eta[, selected] <- t(interpolate_open_trajectory(
            trajectory$traces[[id]]$state, theta[positions[selected]] %% (2 * pi)))
        }
      }
      eta <- eta + matrix(rnorm(length(eta), 0, cfg$LATENT_CELL_SD), nrow = n_genes)
      lambda <- pmin(pmax(expm1(eta), 0), 1e6)
      output[, positions] <- Matrix::Matrix(
        matrix(rpois(length(lambda), lambda), nrow = n_genes), sparse = TRUE)
    }
    ids <- which(active)
    weights <- t(vapply(trajectory$theta, function(t) waveform_weight(effective, t)[ids],
      numeric(length(ids))))
    contribution <- weights * trajectory$state[, reg[ids], drop = FALSE]
    ranges <- apply(contribution, 2L, function(value) diff(range(value)))
    forcing_target <- amplitude > 0 & edge$target[ids] %in% clock_names
    gt <- data.frame(cell_type = ct, regulator = edge$regulator[ids], target = edge$target[ids],
      beta0 = effective$beta0[ids], beta_cos = effective$beta_cos[ids],
      beta_sin = effective$beta_sin[ids],
      amplitude = sqrt(effective$beta_cos[ids]^2 + effective$beta_sin[ids]^2),
      phase_rad = atan2(effective$beta_sin[ids], effective$beta_cos[ids]),
      beta0_design = b0_design[ids], beta_cos_design = bc_design[ids],
      beta_sin_design = bs_design[ids], normalization_factor = effective$normalization_factor[ids],
      target_has_exogenous_clock_input = forcing_target,
      edge_contribution_range = ranges, edge_contribution_sd = apply(contribution, 2L, sd),
      is_mechanistically_variable = ranges > 1e-8,
      is_primary_evaluable = !forcing_target,
      coefficient_role = "effective_coefficient_multiplying_latent_log_state",
      stringsAsFactors = FALSE)
    gt$waveform_arm <- cfg$WAVEFORM$arm
    gt$waveform_phi_rad <- effective$waveform_phi[ids]
    gt$waveform_scale <- effective$waveform_scale[ids]
    gt$amplitude <- effective$waveform_scale[ids]
    gt$beta_cos_frozen_atac <- effective$beta_cos_frozen_atac[ids]
    gt$beta_sin_frozen_atac <- effective$beta_sin_frozen_atac[ids]
    gt$coefficient_role <- "effective_full_waveform_multiplying_latent_log_state"
    provenance <- intersect(c("relationship_class", "evidence_source", "prior_score", "target_rank",
                              "is_within_primary_top_k", "gt_selection_source", "is_curated_core_clock"),
                            names(edge))
    for (column in provenance) gt[[column]] <- edge[[column]][ids]
    all_gt[[ct]] <- gt
    emit(ct_number / length(levels), "CT_COMPLETE", ct)
  }
  emit(1, "ODE_COMPLETE", "Mechanistic RNA generation complete")
  list(rna_counts = methods::as(output, "dgCMatrix"),
       grn_gt_cell_type_continuous = do.call(rbind, all_gt),
       mechanism = mechanisms,
       cell_trajectory = data.frame(cell_index = seq_len(n_cells),
         cell_type = as.character(cell_type), trajectory_id = cell_trajectory,
         elapsed_phase_rad = theta %% (2 * pi),
         trajectory_role = "generation_and_audit_only_not_an_inference_input"),
       metadata = list(model = "cell_type_resolved_periodic_edge_ode",
         model_version = "waveform_robustness_seed42_candidate", state_unit = "latent_log_state", time_unit = "radians",
         transition_topology = if (is.null(multi)) "circular" else "open",
         trajectory_assignment = "balanced_within_CT_and_sample_group; audit_only",
         state_equation = "dx/dtheta=basal+clock_input(theta)+sum_k[W(theta)*x_k]-degradation*x_g",
         coefficient_contract = "One effective coefficient array is used by integration and GT export",
         latent_phase_stabilization = FALSE, rna_phase_rescue = FALSE,
         integrator = "RK4", ct_design_source = if (is.null(frozen_design)) "seeded_design" else "frozen_historical_design",
         ode_convergence = list(by_cell_type = diagnostics),
         parameters = cfg, stochasticity = "Cell-level observation variability and Poisson counts; no SDE diffusion"))
}
