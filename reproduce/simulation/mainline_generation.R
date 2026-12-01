source_generation_modules <- function(code_dir) {
  names <- c("baseline_scmultisim.R", "grn_definition.R", "periodic_edge_dynamics.R",
    "technical_count_observation.R", "atac_observation.R", "validation.R",
    "observation_qc.R", "io_utils.R", "export_ground_truth.R", "export_stage2.R")
  files <- file.path(code_dir, "waveforms", "generator", "R", names)
  files[names == "periodic_edge_dynamics.R"] <- file.path(code_dir, "R", "periodic_edge_dynamics.R")
  if (any(!file.exists(files))) stop("A required Simulation1 source module is missing")
  for (file in files) source(file, local = FALSE)
  invisible(files)
}

validate_generation_config <- function(config, require_ready = FALSE) {
  if (!identical(config$schema_version, "full_pipeline_generation_v1") ||
      !identical(as.numeric(config$seed), 42) ||
      !identical(as.numeric(config$initial_log_sd), 0.05) ||
      !is.logical(config$production_frozen) || length(config$production_frozen) != 1L ||
      is.na(config$production_frozen)) stop("Invalid production identity or frozen settings")
  required <- c("baseline", "canonical", "canonical_manifest", "historical_records", "equilibrium", "design",
                "peak_gene", "candidate_edges")
  if (length(setdiff(required, names(config$sources)))) stop("Registered sources are incomplete")
  for (record in config$sources) {
    if (!is.character(record$path) || length(record$path) != 1L || !nzchar(record$path) ||
        length(record$bytes) != 1L || !is.finite(record$bytes) || record$bytes <= 0 ||
        length(record$sha256) != 1L || !grepl("^[a-f0-9]{64}$", record$sha256) ||
        length(record$md5) != 1L || !grepl("^[a-f0-9]{32}$", record$md5)) {
      stop("A source record lacks its path, size, or identity")
    }
  }
  e <- config$expected
  dimensions <- unlist(e[c("n_cells", "n_genes", "n_peaks", "n_cell_types")])
  if (length(dimensions) != 4L || any(!is.finite(dimensions)) ||
      any(dimensions < 1 | dimensions %% 1 != 0) ||
      !identical(as.numeric(unlist(e$sample_zt_hours)), c(0, 4, 8, 12, 16, 20))) {
    stop("Invalid expected production axes")
  }
  blockers <- character()
  n <- config$trajectory_count
  if (is.null(n)) blockers <- c(blockers, "trajectory_count_requires_author_selection")
  else if (length(n) != 1L || !is.numeric(n) || !is.finite(n) || n < 2 || n %% 1 != 0) {
    stop("trajectory_count must be an explicitly selected integer of at least two")
  }
  if (isTRUE(config$phase_signal_stabilization) || isTRUE(config$rna_phase_rescue)) {
    stop("Post-hoc trajectory stabilization and direct RNA phase rescue are forbidden")
  }
  if (!isTRUE(config$production_frozen)) blockers <- c(blockers, "production_configuration_not_frozen")
  for (name in c("cell_axis_contract", "peak_gene_axis_contract")) {
    contract <- config[[name]]
    if (is.null(contract) || !identical(contract$status, "VERIFIED")) {
      blockers <- c(blockers, paste0(name, "_evidence_unresolved"))
    } else if (!length(contract$evidence_source_keys) ||
               any(!unlist(contract$evidence_source_keys) %in% names(config$sources))) {
      stop("Axis provenance references an unregistered source")
    }
  }
  result <- list(ready = !length(blockers), blockers = as.list(blockers))
  if (isTRUE(require_ready) && !result$ready) stop(paste(blockers, collapse = "; "))
  result
}

generation_file_record <- function(path) {
  if (!file.exists(path) || dir.exists(path)) stop("A registered source is not a file: ", path)
  list(path = normalizePath(path, winslash = "/", mustWork = TRUE),
       bytes = as.numeric(file.info(path)$size),
       sha256 = digest::digest(file = path, algo = "sha256", serialize = FALSE),
       md5 = unname(tools::md5sum(path)))
}

inspect_registered_sources <- function(config) {
  records <- lapply(config$sources, function(expected) {
    actual <- generation_file_record(expected$path)
    if (actual$bytes != expected$bytes || actual$sha256 != expected$sha256 || actual$md5 != expected$md5) {
      stop("Registered source identity mismatch: ", expected$path)
    }
    actual
  })
  records
}

validate_historical_registration <- function(config, canonical_manifest) {
  registered <- canonical_manifest$input_md5
  if (!identical(registered$baseline, config$sources$baseline$md5) ||
      !identical(registered$peak_gene_map, config$sources$peak_gene$md5)) {
    stop("Historical canonical registration does not bind the current baseline and peak-gene map")
  }
  list(baseline_md5 = registered$baseline, peak_gene_map_md5 = registered$peak_gene_map,
       basis = "reuse_of_the_same_historically_registered_axes_and_indices_not_independent_sidecar_validation",
       historical_exact_source_reproduction = FALSE)
}

validate_generation_cell_axis <- function(baseline, metadata, config) {
  rna_names <- colnames(baseline$rna_counts)
  atac_names <- colnames(baseline$atac_counts)
  policy <- config$cell_axis_contract$policy
  anonymous <- identical(policy, "registered_named_RNA_unnamed_ATAC")
  registered_sha256 <- "f3e99c4dcc48a26ac0e121ca27dbbba068aa3084838a6bc319df6b44d35c96fa"
  allowed_policy <- is.null(policy) || identical(policy, "exact_shared_column_names") || anonymous
  checks <- list(cell_axis_policy_supported = allowed_policy,
    rna_cell_dimension = ncol(baseline$rna_counts) == nrow(metadata),
    atac_cell_dimension = ncol(baseline$atac_counts) == nrow(metadata),
    historical_CT_position = identical(as.character(baseline$cell_type), as.character(metadata$cell_type)))
  if (anonymous) {
    checks$anonymous_ATAC_registered_baseline <- identical(config$sources$baseline$sha256, registered_sha256)
    checks$registered_RNA_cell_name_order <- identical(rna_names, paste0("cell", seq_len(nrow(metadata))))
    checks$registered_ATAC_columns_unnamed <- is.null(atac_names)
  } else {
    checks$both_modalities_have_column_names <- !is.null(rna_names) && !is.null(atac_names)
    checks$named_RNA_ATAC_exact_column_order <- identical(rna_names, atac_names)
  }
  if (!all(unlist(checks))) {
    condition <- simpleError("Baseline cell-axis naming policy or registered positional identity failed")
    condition$diagnostic <- data.frame(check = names(checks), pass = as.logical(unlist(checks)),
      stringsAsFactors = FALSE)
    stop(condition)
  }
  if (is.null(atac_names)) atac_names <- rep(NA_character_, nrow(metadata))
  basis <- if (anonymous) {
    "same_registered_baseline_preserved_positional_indices_unnamed_ATAC_not_independent_cross_modality_cell_ID_validation"
  } else "exact_shared_baseline_column_names_with_historical_canonical_positional_mapping"
  list(checks = checks, naming_policy = if (anonymous) policy else "exact_shared_column_names",
    identity_basis = basis, independent_cross_modality_cell_id_validation = !anonymous,
    mapping = data.frame(cell_index_0b = seq_len(nrow(metadata)) - 1L,
      baseline_rna_column_name = rna_names, baseline_atac_column_name = atac_names,
      historical_cell_id = as.character(metadata$cell_id), cell_type = as.character(metadata$cell_type),
      mapping_basis = basis, stringsAsFactors = FALSE))
}

validate_generation_inputs <- function(baseline, historical, equilibrium, design,
                                       peak_gene, candidate_edges, config, canonical = NULL,
                                       canonical_manifest = NULL) {
  validate_scmultisim_baseline(baseline)
  e <- config$expected
  metadata <- historical$cell_metadata
  genes <- as.character(historical$gene_names)
  peaks <- as.character(historical$peak_names)
  required <- c("cell_id", "cell_type", "phase_h", "theta_true_rad", "sample_id",
                "condition", "batch", "rna_target_umi", "atac_target_fragments")
  if (!is.data.frame(metadata) || length(setdiff(required, names(metadata))) ||
      nrow(metadata) != e$n_cells || length(genes) != e$n_genes || length(peaks) != e$n_peaks ||
      ncol(baseline$rna_counts) != e$n_cells || nrow(baseline$rna_counts) != e$n_genes ||
      nrow(baseline$atac_counts) != e$n_peaks ||
      length(unique(as.character(metadata$cell_type))) != e$n_cell_types ||
      anyDuplicated(metadata$cell_id) || anyNA(metadata[required]) ||
      any(!nzchar(as.character(metadata$cell_id)))) stop("Historical full-scale metadata is invalid")
  if (is.null(canonical) || !identical(canonical$cell_metadata, metadata) ||
      !identical(as.character(canonical$gene_names), genes) ||
      !identical(as.character(canonical$peak_names), peaks) ||
      !identical(canonical$grn_gt_positive, historical$design_coefficients)) {
    stop("Historical records differ from their registered canonical source")
  }
  if (!identical(historical$source$sha256, config$sources$canonical$sha256)) {
    stop("Historical records do not identify the registered canonical source")
  }
  if (is.null(canonical_manifest)) {
    canonical_manifest <- jsonlite::read_json(config$sources$canonical_manifest$path, simplifyVector = TRUE)
  }
  historical_registration <- validate_historical_registration(config, canonical_manifest)
  for (name in c("gene_axis", "peak_axis")) {
    if (!is.null(config$sources[[name]])) {
      expected_axis <- if (identical(name, "gene_axis")) genes else peaks
      if (!identical(readLines(config$sources[[name]]$path, warn = FALSE, encoding = "UTF-8"), expected_axis)) {
        stop("Optional registered axis sidecar differs from the historical axis: ", name)
      }
    }
  }
  if (!identical(as.character(metadata$cell_id), paste0("cell_", seq_len(nrow(metadata))))) {
    stop("Historical canonical cell IDs do not follow its recorded positional assignment")
  }
  cell_axis <- validate_generation_cell_axis(baseline, metadata, config)
  axis_checks <- c(list(
    gene_order = identical(as.character(baseline$gene_names), genes),
    peak_order = identical(as.character(baseline$peak_names), peaks),
    cell_type_order = identical(as.character(baseline$cell_type), as.character(metadata$cell_type)),
    canonical_derived_metadata_identity = TRUE), cell_axis$checks)
  if (!all(unlist(axis_checks))) {
    condition <- simpleError("Baseline and historical cell/gene/peak identities differ")
    condition$diagnostic <- data.frame(check = names(axis_checks), pass = as.logical(unlist(axis_checks)),
      stringsAsFactors = FALSE)
    stop(condition)
  }
  sample_zt <- as.numeric(unlist(historical$generator_metadata$sample_zt_hours))
  if (!identical(sample_zt, as.numeric(unlist(e$sample_zt_hours))) ||
      any(metadata$sample_id %% 1 != 0 | metadata$sample_id < 0 | metadata$sample_id >= length(sample_zt)) ||
      any(!is.finite(metadata$phase_h)) || any(metadata$phase_h < 0 | metadata$phase_h >= 24) ||
      any(!is.finite(metadata$theta_true_rad)) ||
      max(abs(atan2(sin(metadata$theta_true_rad - metadata$phase_h * pi / 12),
                    cos(metadata$theta_true_rad - metadata$phase_h * pi / 12)))) > 1e-8) {
    stop("Historical true phase or sample-ZT axis is invalid")
  }
  if (!is.matrix(equilibrium) || !identical(rownames(equilibrium), genes) ||
      !identical(colnames(equilibrium), sort(unique(as.character(metadata$cell_type)))) ||
      any(!is.finite(equilibrium)) || any(equilibrium < 0)) stop("Frozen equilibrium differs from the declared axes")
  if (!inherits(peak_gene, "Matrix") || !identical(dim(peak_gene), c(as.integer(e$n_peaks), as.integer(e$n_genes))) ||
      any(!is.finite(peak_gene@x)) || any(peak_gene@x < 0)) stop("Peak-gene map has invalid dimensions or weights")
  if ((!is.null(rownames(peak_gene)) && !identical(as.character(rownames(peak_gene)), peaks)) ||
      (!is.null(colnames(peak_gene)) && !identical(as.character(colnames(peak_gene)), genes))) {
    stop("Named peak-gene map axes differ from the historical axes")
  }
  edge_required <- c("regulator", "target", "base_weight", "amplitude", "phase_rad")
  if (!is.data.frame(design) || length(setdiff(edge_required, names(design))) ||
      anyDuplicated(design[c("regulator", "target")]) ||
      any(!design$regulator %in% genes) || any(!design$target %in% genes) ||
      any(design$regulator == design$target) ||
      any(!is.finite(as.matrix(design[c("base_weight", "amplitude", "phase_rad")])))) {
    stop("Registered original edge design is invalid")
  }
  gt <- historical$design_coefficients
  coefficient <- c("cell_type", "regulator", "target", "beta0", "beta_cos", "beta_sin")
  if (!is.data.frame(gt) || length(setdiff(coefficient, names(gt))) ||
      anyDuplicated(gt[c("cell_type", "regulator", "target")]) ||
      any(!gt$cell_type %in% metadata$cell_type) ||
      !setequal(unique(as.character(gt$cell_type)), unique(as.character(metadata$cell_type))) ||
      any(!is.finite(as.matrix(gt[c("beta0", "beta_cos", "beta_sin")])))) stop("Historical per-CT edge design is invalid")
  key <- function(x) paste(x$regulator, x$target, sep = "\r")
  if (any(!key(gt) %in% key(design))) stop("A historical true edge is absent from the original design")
  candidates <- normalize_candidate_edges(candidate_edges)
  if (any(!candidates$regulator %in% genes) || any(!candidates$target %in% genes) ||
      nrow(candidates) != nrow(candidate_edges)) stop("Candidate axes or unique edge identities are invalid")
  depth <- c(metadata$rna_target_umi, metadata$atac_target_fragments)
  if (any(!is.finite(depth)) || any(depth < 1 | depth %% 1 != 0)) stop("Historical technical depths are invalid")
  cfg <- resolve_generation_parameters(historical, config)
  batches <- paste0("B", seq_len(cfg$TECHNICAL$N_BATCHES))
  if (any(!metadata$batch %in% batches)) stop("Historical batch labels differ from the frozen technical configuration")
  if (!is.null(config$trajectory_count)) {
    strata <- table(interaction(metadata$cell_type, metadata$sample_id, drop = TRUE))
    if (any(strata < config$trajectory_count)) stop("A CT-by-sample stratum cannot support the requested trajectories")
  }
  outside <- vapply(sort(unique(as.character(gt$cell_type))), function(ct) {
    sum(!key(gt[as.character(gt$cell_type) == ct, , drop = FALSE]) %in% key(candidates))
  }, integer(1))
  if (!is.null(config$cell_axis_contract) && !identical(config$cell_axis_contract$mode, "canonical_positional_order")) {
    stop("Unsupported historical cell-axis contract")
  }
  if (!is.null(config$peak_gene_axis_contract) &&
      !identical(config$peak_gene_axis_contract$mode, "registered_export_provenance")) {
    stop("Unsupported peak-gene map-axis contract")
  }
  list(axis_checks = axis_checks, n_cells = nrow(metadata), n_genes = length(genes), n_peaks = length(peaks),
       baseline_fields = as.list(names(baseline)), historical_fields = as.list(names(historical)),
       metadata_fields = as.list(names(metadata)), technical_metadata_source = "historical_records.cell_metadata",
       technical_cell_id_alignment = TRUE, cell_identity_basis = cell_axis$identity_basis,
       cell_axis_naming_policy = cell_axis$naming_policy,
       independent_cross_modality_cell_id_validation = cell_axis$independent_cross_modality_cell_id_validation,
       historical_registration = historical_registration,
       cell_axis_contract = config$cell_axis_contract, peak_gene_axis_contract = config$peak_gene_axis_contract,
       cell_mapping = cell_axis$mapping,
       cell_ids_sha256 = digest::digest(as.character(metadata$cell_id), algo = "sha256"),
       sample_zt_hours = as.list(sample_zt), cells_by_CT_sample = as.data.frame(table(metadata$cell_type, metadata$sample_id)),
       true_edges_by_CT = as.list(table(gt$cell_type)), candidate_edges = nrow(candidates),
       true_edges_outside_candidates_by_CT = as.list(outside), resolved_configuration = cfg)
}

reconcile_historical_clock_input <- function(clock_input, expected_clock = clock_phase_hours()) {
  phase <- unlist(clock_input$phase_h, use.names = TRUE)
  genes <- unlist(clock_input$genes, use.names = FALSE)
  if (!is.numeric(phase) || !length(phase) || any(!is.finite(phase))) {
    stop("Historical clock phases must be finite numeric values")
  }
  if (!is.null(genes) && (!is.character(genes) || anyNA(genes) ||
      any(!nzchar(trimws(genes))) || anyDuplicated(genes))) {
    stop("Historical clock genes must be explicit, unique, non-empty names")
  }
  named <- !is.null(names(phase))
  if (named) {
    phase_names <- names(phase)
    if (anyNA(phase_names) || any(!nzchar(trimws(phase_names))) || anyDuplicated(phase_names)) {
      stop("Named historical clock phases contain invalid or duplicate gene names")
    }
    if (!is.null(genes) && !identical(genes, phase_names)) {
      stop("Recorded clock genes conflict with the named phase axis")
    }
  } else {
    if (is.null(genes) || length(genes) != length(phase)) {
      stop("Unnamed historical clock phases require an explicit equal-length gene axis")
    }
    names(phase) <- genes
  }
  if (!setequal(names(phase), names(expected_clock)) ||
      !identical(as.numeric(phase[names(expected_clock)]), as.numeric(expected_clock))) {
    stop("Frozen clock forcing phases differ from the registered generator helper")
  }
  list(phases = phase[names(expected_clock)], proof = list(
    historical_representation = if (named) "named_phase_vector" else "unnamed_phase_vector_with_recorded_gene_axis",
    gene_axis_source = if (is.null(genes)) "phase_names" else "recorded_clock_input_genes",
    n_genes = length(phase), matched_by_gene_name = TRUE,
    values_exactly_equal_to_frozen_helper = TRUE, scientific_values_modified = FALSE,
    input_gene_order = as.list(names(phase)), helper_gene_order = as.list(names(expected_clock)),
    reconciled_phase_h = as.list(phase[names(expected_clock)])))
}

resolve_generation_parameters <- function(historical, config) {
  metadata <- historical$generator_metadata
  periodic <- metadata$parameters
  technical <- metadata$observation_model$parameters
  atac <- metadata$atac_phase
  if (!is.list(periodic) || !is.list(technical) || !is.list(atac) ||
      !is.logical(atac$enabled) || length(atac$enabled) != 1L ||
      length(atac$log_fold) != 1L || !is.finite(atac$log_fold)) stop("Historical scientific parameter records are incomplete")
  clock <- reconcile_historical_clock_input(metadata$clock_input)
  periodic$PHASE_SIGNAL_STABILIZATION <- list(ENABLED = FALSE)
  periodic$MULTI_TRAJECTORY <- list(ENABLED = TRUE, N_TRAJECTORIES = config$trajectory_count,
                                    INITIAL_LOG_SD = config$initial_log_sd)
  validate_periodic_ode_config(periodic)
  validate_technical_observation_config(technical)
  list(SEED = as.integer(config$seed), PERIODIC_ODE = periodic, TECHNICAL = technical,
       ATAC_PHASE = list(ENABLED = atac$enabled, LOG_FOLD = atac$log_fold),
       RNA_PHASE_RESCUE = list(ENABLED = FALSE),
       SAMPLE_ZT_HOURS = as.numeric(unlist(metadata$sample_zt_hours)),
       PRIMARY_ATAC_RNA_COUPLING = FALSE,
       clock_input_reconciliation = clock$proof,
       parameter_source = "registered_historical_generator_metadata_with_explicit_repair_overrides")
}

generation_input_inventory <- function(baseline, historical, equilibrium, peak_gene) {
  axis <- function(value) list(length = length(value), head = as.list(head(value, 3)), tail = as.list(tail(value, 3)))
  list(baseline_fields = as.list(names(baseline)), historical_fields = as.list(names(historical)),
       metadata_fields = as.list(names(historical$cell_metadata)),
       baseline_rna_dimension = as.list(dim(baseline$rna_counts)), baseline_atac_dimension = as.list(dim(baseline$atac_counts)),
       baseline_rna_cells = axis(colnames(baseline$rna_counts)), baseline_atac_cells = axis(colnames(baseline$atac_counts)),
       historical_cells = axis(historical$cell_metadata$cell_id), equilibrium_dimension = as.list(dim(equilibrium)),
       peak_gene_dimension = as.list(dim(peak_gene)),
       technical_metadata_columns = as.list(intersect(names(historical$cell_metadata),
         c("cell_id", "batch", "rna_target_umi", "atac_target_fragments", "designed_log_depth_offset",
           "applied_observation_scale", "atac_designed_log_depth_offset", "atac_applied_observation_scale"))))
}

generate_candidate_dataset <- function(baseline, historical, equilibrium, design,
                                       peak_gene, candidate_edges, config, out_dir,
                                       progress_callback = NULL, canonical = NULL,
                                       canonical_manifest = NULL) {
  validate_generation_config(config, require_ready = TRUE)
  checks <- validate_generation_inputs(baseline, historical, equilibrium, design, peak_gene, candidate_edges,
                                       config, canonical, canonical_manifest)
  cfg <- checks$resolved_configuration
  metadata <- historical$cell_metadata
  periodic <- simulate_periodic_edge_ode_rna(baseline$rna_counts, metadata$theta_true_rad,
    metadata$cell_type, metadata$batch, historical$gene_names, design, cfg$PERIODIC_ODE,
    seed = cfg$SEED + 3L, progress_callback = progress_callback,
    frozen_design = historical$design_coefficients, frozen_equilibrium = equilibrium,
    sample_group = metadata$sample_id)
  if (!identical(periodic$metadata$latent_phase_stabilization, FALSE) ||
      !identical(periodic$metadata$rna_phase_rescue, FALSE)) stop("The generated mechanism applied a forbidden enhancement")
  dimnames(periodic$rna_counts) <- list(historical$gene_names, metadata$cell_id)
  atac_phase <- if (isTRUE(cfg$ATAC_PHASE$ENABLED)) build_cell_type_atac_phase_coefficients(
    peak_gene, historical$gene_names, periodic$grn_gt_cell_type_continuous, metadata$cell_type) else NULL
  if (!is.null(atac_phase)) atac_phase$log_fold <- cfg$ATAC_PHASE$LOG_FOLD
  latent_atac <- baseline$atac_counts
  colnames(latent_atac) <- as.character(metadata$cell_id)
  observed <- apply_multiome_observation(periodic$rna_counts, latent_atac,
    metadata$cell_type, cfg$TECHNICAL, seed = cfg$SEED + 4L, show_progress = TRUE,
    balance_group = metadata$sample_id, theta = metadata$theta_true_rad,
    rna_phase = NULL, atac_phase = atac_phase, frozen_technical_metadata = metadata)
  if (!identical(observed$metadata$cell_id, metadata$cell_id) ||
      !identical(colnames(observed$rna_counts), colnames(observed$atac_counts)) ||
      isTRUE(observed$model$phase_conditioned_rna)) stop("Observed technical records or no-rescue contract changed")
  gt <- periodic$grn_gt_cell_type_continuous
  edge_key <- function(x) paste(x$cell_type, x$regulator, x$target, sep = "\r")
  if (!setequal(edge_key(gt), edge_key(historical$design_coefficients))) stop("Generation dropped or added a historical true edge")
  generator <- periodic$metadata
  generator$sample_zt_hours <- cfg$SAMPLE_ZT_HOURS
  generator$clock_input <- historical$generator_metadata$clock_input
  generator$atac_phase <- list(enabled = !is.null(atac_phase), log_fold = cfg$ATAC_PHASE$LOG_FOLD,
    role = "independent_GT_conditioned_ATAC_observation_not_TF_to_chromatin_causal_dynamics")
  generator$observation_model <- observed$model
  generator$rna_phase_rescue <- list(enabled = FALSE, observation_contract_version = "edge_repair_full_pipeline_v1")
  generator$stage2_rna <- list(source = "shared mechanism-derived observed RNA", phase_rescue_applied = FALSE)
  generator$configuration <- cfg
  generator$model_input_exclusions <- c("true_phase", "true_trajectory_id", "true_state", "true_drift", "ground_truth")
  dataset <- list(rna_counts = observed$rna_counts, atac_counts = observed$atac_counts,
    gene_names = historical$gene_names, peak_names = historical$peak_names,
    cell_metadata = metadata, grn_gt_positive = gt, generator_metadata = generator)
  validate_dataset_dimensions(dataset)
  dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
  audit <- file.path(out_dir, "audit")
  model <- file.path(out_dir, "model_inputs", "full_axis")
  dir.create(audit, recursive = TRUE)
  dir.create(model, recursive = TRUE)
  saveRDS(dataset, file.path(out_dir, "candidate_dataset.rds"), compress = FALSE)
  saveRDS(periodic$mechanism, file.path(audit, "mechanism.rds"), compress = FALSE)
  write.csv(periodic$cell_trajectory, file.path(audit, "trajectory_assignment.csv"), row.names = FALSE)
  write.csv(metadata, file.path(audit, "historical_cell_metadata.csv"), row.names = FALSE)
  Matrix::writeMM(Matrix::t(dataset$rna_counts), file.path(model, "rna_counts.mtx"))
  Matrix::writeMM(Matrix::t(dataset$atac_counts), file.path(model, "atac_counts.mtx"))
  activity <- aggregate_atac_gene_activity(dataset$atac_counts, peak_gene, length(dataset$gene_names))
  Matrix::writeMM(Matrix::t(activity), file.path(model, "atac_gene_activity.mtx"))
  writeLines(dataset$gene_names, file.path(model, "gene_names.txt"), useBytes = TRUE)
  writeLines(dataset$peak_names, file.path(model, "peak_names.txt"), useBytes = TRUE)
  model_metadata <- metadata[c("cell_id", "cell_type", "condition", "batch", "sample_id")]
  model_metadata$sample_zt_h <- cfg$SAMPLE_ZT_HOURS[metadata$sample_id + 1L]
  write.csv(model_metadata, file.path(model, "cell_metadata.csv"), row.names = FALSE)
  write_json_utf8(list(matrix_orientation = "cells_by_features", seed_selection = "not_run",
    n_input_features = "not_selected", total_stage1_features_after_selection = 2000L,
    true_phase_available = FALSE, true_trajectory_available = FALSE,
    stage2_ready = FALSE, next_stage = "training_only_seed_screen_then_ClockVAE_retraining"),
    file.path(model, "input_contract.json"))
  universe <- build_evaluation_universe(gt, candidate_edges, "effective_edge_multitrajectory_repair", cfg$SEED)
  export_ground_truth(universe, file.path(out_dir, "ground_truth"), gene_names = dataset$gene_names)
  qc <- summarize_multiome_layers(periodic$rna_counts, baseline$atac_counts,
    dataset$rna_counts, dataset$atac_counts, metadata$cell_type,
    include_latent = TRUE, include_cell_type_signal = FALSE)
  write.csv(qc, file.path(out_dir, "observation_qc.csv"), row.names = FALSE)
  list(status = "NUMERIC_COMPLETE_PENDING_VISUAL_ACCEPTANCE", full_generation_started = TRUE,
       authoritative_results_modified = FALSE, stage1_training_started = FALSE, stage2_training_started = FALSE,
       scientific_performance_gate = "not_applied", source_inputs = checks,
       true_edges_by_CT = as.list(table(gt$cell_type)),
       no_rna_phase_rescue = !isTRUE(observed$model$phase_conditioned_rna),
       no_latent_phase_stabilization = !isTRUE(periodic$metadata$latent_phase_stabilization),
       latent_state_clip_count = sum(vapply(periodic$mechanism, function(m) m$reference_cycle$diagnostics$state_clip_count, integer(1))),
       observation_intensity_floor_scope = "expm1(noisy_log_state) floored at zero in the frozen count observation; not latent-trajectory clipping",
       observation_intensity_floor_count = "not_recorded_by_frozen_generator",
       resolved_configuration = cfg)
}
