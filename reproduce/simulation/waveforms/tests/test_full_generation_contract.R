args <- commandArgs(TRUE)
if (length(args) != 1L) stop("Usage: test_full_generation_contract.R RUN_ROOT")
root <- normalizePath(args[[1L]], winslash = "/", mustWork = TRUE)
script <- normalizePath(sub("^--file=", "", commandArgs(FALSE)[grepl("^--file=", commandArgs(FALSE))]))
code <- dirname(dirname(dirname(script)))
library(Matrix)
library(jsonlite)
for (name in c("periodic_edge_dynamics.R", "technical_count_observation.R",
               "export_ground_truth.R")) {
  source(if (name == "periodic_edge_dynamics.R") file.path(code, "R", name) else file.path(code, "waveforms/generator/R", name))
}

out <- file.path(root, "preflight/unit_contracts")
if (file.exists(out)) stop("Refusing to overwrite unit contract evidence")
dir.create(out, recursive = TRUE)
checks <- list()
check <- function(name, expression) {
  result <- tryCatch(force(expression), error = identity)
  passed <- isTRUE(result)
  detail <- if (inherits(result, "error")) conditionMessage(result) else NULL
  checks[[name]] <<- list(pass = passed, detail = detail)
  invisible(passed)
}
rejects <- function(expression, pattern) {
  result <- tryCatch({ force(expression); NULL }, error = identity)
  inherits(result, "error") && grepl(pattern, conditionMessage(result), fixed = TRUE)
}

equilibrium <- c(1, 2, 3)
effective <- effective_periodic_edge_coefficients(
  c(0.4, 0.6), c(0.2, 0.1), c(-0.1, 0.3),
  c(0.5, 0.25), c(0.2, 0.4), c(1L, 2L), c(2L, 3L),
  equilibrium, log1p(1), 0.5, c(TRUE, FALSE), 3L, TRUE)
expected_factor <- c(0.5 * 2 / (0.5 * 1.2 * 1), 0)
check("effective_coefficients_apply_one_common_normalization",
  isTRUE(all.equal(effective$beta0, c(0.4, 0.6) * expected_factor)) &&
  isTRUE(all.equal(effective$beta_cos, c(0.2, 0.1) * expected_factor)) &&
  isTRUE(all.equal(effective$beta_sin, c(-0.1, 0.3) * expected_factor)))
check("inactive_edges_have_zero_effective_coefficients",
  identical(c(effective$beta0[2L], effective$beta_cos[2L], effective$beta_sin[2L]),
            c(0, 0, 0)))
state <- c(2, 3, 4)
theta <- 0.7
basal <- c(0.8, 1.0, 1.2)
weights <- effective$beta0 + effective$beta_cos * cos(theta) +
  effective$beta_sin * sin(theta)
expected_drift <- basal - 0.5 * state
expected_drift[2L] <- expected_drift[2L] + weights[1L] * state[1L]
expected_drift[3L] <- expected_drift[3L] + weights[2L] * state[2L]
check("drift_uses_effective_coefficients_without_a_second_normalization",
  isTRUE(all.equal(periodic_drift(state, theta, effective, c(1L, 2L),
    c(2L, 3L), basal, 0.5, integer(), numeric(), numeric()), expected_drift)))

trace <- matrix(c(1, 2, 4, 5, 8, 13), nrow = 3L)
endpoint <- interpolate_open_trajectory(trace, 2 * pi)
check("open_endpoint_is_not_wrapped",
  identical(as.numeric(endpoint), as.numeric(trace[3L, ])) &&
  !identical(as.numeric(endpoint), as.numeric(trace[1L, ])))
check("open_interpolation_rejects_outside_window",
  rejects(interpolate_open_trajectory(trace, -0.01), "outside"))

cfg <- list(N_PHASE_STEPS = 96L, BURN_IN_CYCLES = 8L, DEGRADATION = 0.5,
  EDGE_STRENGTH = 0.1, LATENT_CELL_SD = 0.05, CT_EDGE_SD = 0.15,
  CT_SPECIFIC_EDGE_FRACTION = 0.3, CT_SPECIFIC_ACTIVE_FRACTION = 0.5,
  CELL_CHUNK_SIZE = 250L,
  PHASE_SIGNAL_STABILIZATION = list(ENABLED = TRUE))
check("latent_trajectory_stabilization_is_rejected",
  rejects(validate_periodic_ode_config(cfg), "stabilization is forbidden"))
check("direct_rna_phase_rescue_is_rejected",
  rejects(apply_multiome_observation(matrix(1, 1L, 2L), matrix(1, 1L, 2L),
    c("CT1", "CT1"), list(), 42L, rna_phase = list(cosine = 1)),
    "Direct RNA phase rescue is forbidden"))

truth <- data.frame(cell_type = c("CT1", "CT2"), regulator = c("TFa", "TFb"),
  target = c("g1", "g2"), beta0 = c(0.2, 0.4), beta_cos = c(0.1, 0.2),
  beta_sin = c(-0.03, 0.07), beta0_design = c(0.8, 1.6),
  beta_cos_design = c(0.4, 0.8), beta_sin_design = c(-0.12, 0.28))
candidates <- data.frame(regulator = c("TFa", "TFa"), target = c("g1", "g2"))
universe <- build_evaluation_universe(truth, candidates, "unit_contract", 42L)
key <- paste(universe$cell_type, universe$regulator, universe$target)
truth_key <- paste(truth$cell_type, truth$regulator, truth$target)
truth_rows <- match(truth_key, key)
outside <- universe[universe$cell_type == "CT2" & universe$regulator == "TFb" &
                    universe$target == "g2", , drop = FALSE]
check("candidate_union_retains_outside_true_edges",
  nrow(universe) == 6L && nrow(outside) == 1L &&
  isTRUE(outside$is_true_edge) && !isTRUE(outside$is_candidate) &&
  isTRUE(outside$is_skeleton_false_negative))
check("truth_coefficients_are_effective_not_historical_design",
  identical(universe$beta0_gt[truth_rows], truth$beta0) &&
  identical(universe$beta0_design_gt[truth_rows], truth$beta0_design) &&
  all(universe$beta0_gt[truth_rows] != universe$beta0_design_gt[truth_rows]))
check("null_edges_have_exact_zero_ground_truth",
  all(as.matrix(universe[!universe$is_true_edge,
    c("beta0_gt", "beta_cos_gt", "beta_sin_gt"), drop = FALSE]) == 0))
check("universe_contract_accepts_the_complete_union",
  !inherits(tryCatch(validate_evaluation_universe(universe), error = identity), "error"))

driver <- file.path(code, "mainline_generation.R")
if (!file.exists(driver)) stop("The source-safe generation driver is missing")
source(driver)
source_generation_modules(code)

source_record <- list(path = "unit_contract_source", bytes = 1,
  sha256 = paste(rep("0", 64L), collapse = ""),
  md5 = paste(rep("0", 32L), collapse = ""))
config <- list(schema_version = "full_pipeline_generation_v1",
  seed = 42L, initial_log_sd = 0.05, trajectory_count = 2L,
  production_frozen = TRUE, phase_signal_stabilization = FALSE, rna_phase_rescue = FALSE,
  expected = list(n_cells = 24L, n_genes = 4L, n_peaks = 2L, n_cell_types = 2L,
                  sample_zt_hours = c(0, 4, 8, 12, 16, 20)),
  cell_axis_contract = list(mode = "canonical_positional_order", status = "VERIFIED",
    evidence_source_keys = list("canonical", "baseline")),
  peak_gene_axis_contract = list(mode = "registered_export_provenance", status = "VERIFIED",
    evidence_source_keys = list("peak_gene")),
  sources = setNames(rep(list(source_record), 8L),
    c("baseline", "canonical", "canonical_manifest", "historical_records", "equilibrium", "design", "peak_gene", "candidate_edges")))
check("explicit_valid_configuration_is_ready", validate_generation_config(config)$ready)
pending <- config
pending$trajectory_count <- NULL
pending$production_frozen <- FALSE
readiness <- validate_generation_config(pending)
check("unselected_production_configuration_is_hold",
  !readiness$ready && length(readiness$blockers) == 2L)
check("configuration_hold_cannot_start_production",
  rejects(validate_generation_config(pending, require_ready = TRUE),
    "trajectory_count_requires_author_selection"))
bad_config <- config
bad_config$trajectory_count <- 1L
check("single_trajectory_cannot_satisfy_the_multitrajectory_contract",
  rejects(validate_generation_config(bad_config), "at least two"))
bad_config <- config
bad_config$seed <- 43L
check("unapproved_seed_is_rejected",
  rejects(validate_generation_config(bad_config), "Invalid production identity"))
bad_config <- config
bad_config$rna_phase_rescue <- TRUE
check("driver_configuration_cannot_enable_rna_rescue",
  rejects(validate_generation_config(bad_config), "forbidden"))
bad_config <- config
bad_config$cell_axis_contract$status <- "UNRESOLVED"
check("unresolved_positional_identity_evidence_is_hold",
  !validate_generation_config(bad_config)$ready &&
  rejects(validate_generation_config(bad_config, require_ready = TRUE),
    "cell_axis_contract_evidence_unresolved"))
bad_config <- config
bad_config$peak_gene_axis_contract$status <- "UNRESOLVED"
check("unresolved_peak_gene_identity_evidence_is_hold",
  !validate_generation_config(bad_config)$ready)
bad_config <- config
bad_config$cell_axis_contract$evidence_source_keys <- list("unregistered_source")
check("axis_identity_evidence_must_be_a_registered_source",
  rejects(validate_generation_config(bad_config), "unregistered source"))

genes <- c("TFa", "TFb", "g1", "g2")
peaks <- c("p1", "p2")
ids <- paste0("cell_", seq_len(24L))
sample_id <- rep(rep(0:5, each = 2L), 2L)
cell_type <- rep(c("CT1", "CT2"), each = 12L)
phase_h <- config$expected$sample_zt_hours[sample_id + 1L] + 0.25
metadata <- data.frame(cell_id = ids, cell_type = cell_type,
  phase_h = phase_h, theta_true_rad = phase_h * pi / 12,
  sample_id = sample_id, condition = "unit", batch = "B1",
  rna_target_umi = 4L, atac_target_fragments = 2L)
baseline <- list(rna_counts = Matrix(matrix(1, 4L, 24L,
    dimnames = list(genes, ids)), sparse = TRUE),
  atac_counts = Matrix(matrix(1, 2L, 24L, dimnames = list(peaks, ids)), sparse = TRUE),
  cell_type = cell_type, gene_names = genes, peak_names = peaks)
cfg$PHASE_SIGNAL_STABILIZATION$ENABLED <- FALSE
technical <- list(N_BATCHES = 1L, BATCH_EFFECT_SD = 0.15,
  RNA_FEATURE_BATCH_SD = 0.1, ATAC_FEATURE_BATCH_SD = 0.1, LOG_DEPTH_SD = 0.4,
  RNA_MEDIAN_UMI = 4L, RNA_MIN_UMI = 1L, RNA_MAX_UMI = 10L,
  ATAC_LOG_DEPTH_SD = 0.5, ATAC_MEDIAN_FRAGMENTS = 2L,
  ATAC_MIN_FRAGMENTS = 1L, ATAC_MAX_FRAGMENTS = 10L)
historical <- list(cell_metadata = metadata, gene_names = genes, peak_names = peaks,
  design_coefficients = truth,
  source = list(sha256 = source_record$sha256),
  generator_metadata = list(sample_zt_hours = config$expected$sample_zt_hours,
    parameters = cfg, observation_model = list(parameters = technical),
    atac_phase = list(enabled = TRUE, log_fold = 0.6),
    clock_input = list(phase_h = as.list(clock_phase_hours()))))
design <- data.frame(regulator = c("TFa", "TFb"), target = c("g1", "g2"),
  base_weight = c(0.5, 0.6), amplitude = c(0.2, 0.3), phase_rad = c(0.1, 0.2))
equilibrium <- matrix(3, 4L, 2L, dimnames = list(genes, c("CT1", "CT2")))
peak_gene <- methods::as(Matrix(matrix(c(1, 0, 0, 1, 1, 0, 0, 1), 2L),
  sparse = TRUE), "dgCMatrix")
make_canonical <- function(h) list(cell_metadata = h$cell_metadata,
  gene_names = h$gene_names, peak_names = h$peak_names,
  grn_gt_positive = h$design_coefficients)
canonical <- make_canonical(historical)
canonical_manifest <- list(input_md5 = list(baseline = config$sources$baseline$md5,
  peak_gene_map = config$sources$peak_gene$md5))
validate_fixture <- function(h = historical, b = baseline, eq = equilibrium,
                             d = design, map = peak_gene, candidate = candidates,
                             configuration = config, canonical_source = canonical,
                             registration = canonical_manifest) {
  validate_generation_inputs(b, h, eq, d, map, candidate, configuration, canonical_source,
    registration)
}
input_check <- validate_fixture()
check("aligned_small_input_contract_is_valid",
  all(unlist(input_check$axis_checks)) && input_check$n_cells == 24L)
check("input_audit_reports_outside_candidate_truth_without_dropping_it",
  identical(unname(unlist(input_check$true_edges_outside_candidates_by_CT)), c(0L, 1L)))
bad_baseline <- baseline
colnames(bad_baseline$atac_counts)[1:2] <- rev(colnames(bad_baseline$atac_counts)[1:2])
check("rna_atac_original_column_reordering_is_rejected",
  rejects(validate_fixture(b = bad_baseline), "cell-axis naming policy"))
old_enhanced <- historical
old_enhanced$generator_metadata$parameters$PHASE_SIGNAL_STABILIZATION$ENABLED <- TRUE
overridden <- validate_fixture(h = old_enhanced)$resolved_configuration
check("registered_latent_enhancement_is_explicitly_disabled_in_resolved_settings",
  identical(overridden$PERIODIC_ODE$PHASE_SIGNAL_STABILIZATION$ENABLED, FALSE) &&
  identical(overridden$RNA_PHASE_RESCUE$ENABLED, FALSE) &&
  identical(overridden$TECHNICAL, technical) &&
  identical(overridden$ATAC_PHASE$LOG_FOLD, 0.6))
bad_history <- historical
bad_history$cell_metadata$cell_id[1:2] <- rev(bad_history$cell_metadata$cell_id[1:2])
check("cell_identity_reordering_is_rejected",
  rejects(validate_fixture(h = bad_history), "canonical source"))
bad_history <- historical
bad_history$cell_metadata$cell_type[c(1L, 13L)] <- rev(bad_history$cell_metadata$cell_type[c(1L, 13L)])
check("cell_type_reordering_is_rejected",
  rejects(validate_fixture(h = bad_history), "canonical source"))
bad_history <- historical
bad_history$gene_names <- rev(genes)
check("gene_reordering_is_rejected",
  rejects(validate_fixture(h = bad_history), "canonical source"))
bad_history <- historical
bad_history$peak_names <- rev(peaks)
check("peak_reordering_is_rejected",
  rejects(validate_fixture(h = bad_history), "canonical source"))
bad_history <- historical
bad_history$cell_metadata$theta_true_rad[1L] <- bad_history$cell_metadata$theta_true_rad[1L] + 0.1
check("inconsistent_true_phase_identity_is_rejected",
  rejects(validate_fixture(h = bad_history, canonical_source = make_canonical(bad_history)),
    "true phase or sample-ZT"))
bad_history <- historical
bad_history$cell_metadata$sample_id[1L] <- 6L
check("sample_index_outside_registered_zt_is_rejected",
  rejects(validate_fixture(h = bad_history, canonical_source = make_canonical(bad_history)),
    "true phase or sample-ZT"))
bad_history <- historical
bad_history$cell_metadata$cell_id[2L] <- bad_history$cell_metadata$cell_id[1L]
check("duplicate_cells_are_rejected",
  rejects(validate_fixture(h = bad_history), "metadata is invalid"))
bad_equilibrium <- equilibrium
rownames(bad_equilibrium) <- rev(genes)
check("equilibrium_gene_reordering_is_rejected",
  rejects(validate_fixture(eq = bad_equilibrium), "Frozen equilibrium differs"))
check("peak_gene_dimension_mismatch_is_rejected",
  rejects(validate_fixture(map = peak_gene[, 1:3, drop = FALSE]), "Peak-gene map"))
bad_design <- rbind(design, design[1L, , drop = FALSE])
check("duplicate_design_edges_are_rejected",
  rejects(validate_fixture(d = bad_design), "original edge design is invalid"))
bad_history <- historical
bad_history$design_coefficients <- rbind(truth, truth[1L, , drop = FALSE])
check("duplicate_historical_truth_is_rejected",
  rejects(validate_fixture(h = bad_history, canonical_source = make_canonical(bad_history)),
    "per-CT edge design is invalid"))
check("a_missing_historical_true_edge_is_rejected",
  rejects(validate_fixture(d = design[1L, , drop = FALSE]), "true edge is absent"))
bad_history <- historical
bad_history$cell_metadata$rna_target_umi[1L] <- 1.5
check("noninteger_technical_depth_is_rejected",
  rejects(validate_fixture(h = bad_history, canonical_source = make_canonical(bad_history)),
    "technical depths are invalid"))
bad_config <- config
bad_config$trajectory_count <- 3L
check("insufficient_cells_per_ct_sample_stratum_is_rejected",
  rejects(validate_fixture(configuration = bad_config), "cannot support"))
check("canonical_source_is_mandatory_for_historical_identity",
  rejects(validate_fixture(canonical_source = NULL), "canonical source"))
bad_history <- historical
bad_history$source$sha256 <- paste(rep("1", 64L), collapse = "")
check("historical_source_hash_must_match_registered_canonical",
  rejects(validate_fixture(h = bad_history), "registered canonical source"))
bad_registration <- canonical_manifest
bad_registration$input_md5$peak_gene_map <- paste(rep("1", 32L), collapse = "")
check("historical_registration_rejects_a_different_peak_gene_map",
  rejects(validate_fixture(registration = bad_registration), "does not bind"))

anonymous_baseline <- baseline
colnames(anonymous_baseline$rna_counts) <- paste0("cell", seq_len(nrow(metadata)))
colnames(anonymous_baseline$atac_counts) <- NULL
anonymous_config <- config
anonymous_config$cell_axis_contract$policy <- "registered_named_RNA_unnamed_ATAC"
anonymous_config$sources$baseline$sha256 <-
  "f3e99c4dcc48a26ac0e121ca27dbbba068aa3084838a6bc319df6b44d35c96fa"
anonymous_axis <- validate_generation_cell_axis(anonymous_baseline, metadata, anonymous_config)
check("registered_unnamed_atac_policy_preserves_original_positions",
  all(unlist(anonymous_axis$checks)) &&
  identical(anonymous_axis$independent_cross_modality_cell_id_validation, FALSE) &&
  identical(anonymous_axis$mapping$cell_index_0b, seq_len(nrow(metadata)) - 1L) &&
  identical(anonymous_axis$mapping$historical_cell_id, metadata$cell_id))
without_policy <- anonymous_config
without_policy$cell_axis_contract$policy <- NULL
check("unnamed_atac_requires_the_explicit_registered_policy",
  rejects(validate_generation_cell_axis(anonymous_baseline, metadata, without_policy),
    "cell-axis naming policy"))
wrong_baseline <- anonymous_config
wrong_baseline$sources$baseline$sha256 <- paste(rep("1", 64L), collapse = "")
check("unnamed_atac_policy_rejects_a_different_baseline_sha256",
  rejects(validate_generation_cell_axis(anonymous_baseline, metadata, wrong_baseline),
    "cell-axis naming policy"))
wrong_order <- anonymous_baseline
colnames(wrong_order$rna_counts)[1:2] <- rev(colnames(wrong_order$rna_counts)[1:2])
check("registered_unnamed_atac_policy_rejects_rna_reordering",
  rejects(validate_generation_cell_axis(wrong_order, metadata, anonymous_config),
    "cell-axis naming policy"))
unexpected_named <- anonymous_baseline
colnames(unexpected_named$atac_counts) <- colnames(unexpected_named$rna_counts)
check("registered_unnamed_atac_policy_rejects_unexpected_atac_names",
  rejects(validate_generation_cell_axis(unexpected_named, metadata, anonymous_config),
    "cell-axis naming policy"))
ordinary_axis <- validate_generation_cell_axis(baseline, metadata, config)
check("ordinary_exact_named_axes_keep_their_strict_contract",
  all(unlist(ordinary_axis$checks)) &&
  identical(ordinary_axis$naming_policy, "exact_shared_column_names") &&
  identical(ordinary_axis$independent_cross_modality_cell_id_validation, TRUE))

expected_clock <- clock_phase_hours()
recorded_clock <- list(genes = unname(names(expected_clock)),
  phase_h = unname(as.numeric(expected_clock)))
reconciled_clock <- reconcile_historical_clock_input(recorded_clock)
check("unnamed_clock_values_use_the_explicit_recorded_gene_axis_without_changes",
  identical(reconciled_clock$phases, expected_clock) &&
  identical(as.numeric(reconciled_clock$phases), recorded_clock$phase_h))
named_clock <- list(phase_h = as.list(expected_clock))
check("already_named_clock_values_remain_strictly_accepted",
  identical(reconcile_historical_clock_input(named_clock)$phases, expected_clock))
missing_clock_genes <- recorded_clock
missing_clock_genes$genes <- NULL
duplicate_clock_genes <- recorded_clock
duplicate_clock_genes$genes[2L] <- duplicate_clock_genes$genes[1L]
check("unnamed_clock_values_require_explicit_unique_gene_identity",
  rejects(reconcile_historical_clock_input(missing_clock_genes), "clock") &&
  rejects(reconcile_historical_clock_input(duplicate_clock_genes), "clock"))
changed_clock <- recorded_clock
changed_clock$phase_h[1L] <- changed_clock$phase_h[1L] + 0.25
changed_named_clock <- named_clock
changed_named_clock$phase_h[[1L]] <- changed_named_clock$phase_h[[1L]] + 0.25
conflicting_named_clock <- named_clock
conflicting_named_clock$genes <- rev(names(expected_clock))
nonfinite_clock <- recorded_clock
nonfinite_clock$phase_h[1L] <- NA_real_
check("clock_values_and_named_gene_identity_conflicts_are_rejected",
  rejects(reconcile_historical_clock_input(changed_clock), "clock") &&
  rejects(reconcile_historical_clock_input(changed_named_clock), "clock") &&
  rejects(reconcile_historical_clock_input(conflicting_named_clock), "clock") &&
  rejects(reconcile_historical_clock_input(nonfinite_clock), "clock"))

passed <- vapply(checks, function(value) isTRUE(value$pass), logical(1))
report <- list(status = if (all(passed)) "PASS" else "FAIL",
  scope = "Small deterministic function contracts, not full-source production preflight",
  seed = 42L, checks = checks, test_count = length(checks),
  full_generation_started = FALSE, model_training_started = FALSE,
  optimizer_executed = FALSE, numerical_integration_executed = FALSE,
  stochastic_observation_executed = FALSE)
write_json(report, file.path(out, "unit_report.json"), auto_unbox = TRUE,
  pretty = TRUE, digits = 16, null = "null")
if (!all(passed)) stop("A generation unit contract failed")
cat("GENERATION_UNIT_CONTRACT_PASS\n")
