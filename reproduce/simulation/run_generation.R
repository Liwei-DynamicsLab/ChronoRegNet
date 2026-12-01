run_generation_main <- function(args = commandArgs(TRUE)) {
  if (length(args) != 2L || !args[2L] %in% c("--check-identities", "--check-only", "--run")) {
    stop("Usage: run_generation.R RUN_ROOT --check-identities|--check-only|--run")
  }
  root <- normalizePath(args[1L], winslash = "/", mustWork = TRUE)
  code <- dirname(normalizePath(sub("^--file=", "", commandArgs(FALSE)[grepl("^--file=", commandArgs(FALSE))])))
  for (package in c("Matrix", "jsonlite", "digest")) {
    if (!requireNamespace(package, quietly = TRUE)) stop("Missing required package: ", package)
  }
  source(file.path(code, "mainline_generation.R"), local = FALSE)
  source_files <- source_generation_modules(code)
  config <- jsonlite::read_json(file.path(root, "generation_config.json"), simplifyVector = TRUE)
  for (key in names(config$sources)) {
    source_path <- config$sources[[key]]$path
    if (!grepl("^(/|[A-Za-z]:)", source_path)) source_path <- file.path(root, source_path)
    config$sources[[key]]$path <- normalizePath(source_path, winslash = "/", mustWork = TRUE)
  }
  readiness <- validate_generation_config(config)
  actual <- as.numeric(unlist(config$expected[c("n_cells", "n_genes", "n_peaks", "n_cell_types")]))
  if (!identical(actual, c(20000, 20000, 60000, 4))) stop("Production CLI requires the registered full-scale axes")
  if (identical(args[2L], "--check-identities")) {
    output <- file.path(root, "preflight", "source_identity")
    if (file.exists(output)) stop("Refusing to overwrite a prior source-identity check")
    records <- inspect_registered_sources(config)
    report <- list(status = "SOURCE_IDENTITY_CHECK_PASS", scope = "Source, configuration and file identities only",
      configuration_ready = readiness$ready, blockers = readiness$blockers,
      input_records = records, source_records = lapply(c(file.path(code, "mainline_generation.R"),
        file.path(code, "run_generation.R"), source_files), generation_file_record),
      config_sha256 = generation_file_record(file.path(root, "generation_config.json"))$sha256,
      R_objects_deserialized = FALSE, full_scale_input_contract_checked = FALSE,
      full_generation_started = FALSE, model_training_started = FALSE,
      next_step = "Complete the separate full-object --check-only and visual acceptance before generation")
    dir.create(output, recursive = TRUE)
    write_json_utf8(report, file.path(output, "numeric_report.json"))
    cat(report$status, "\n")
    return(invisible(report))
  }
  is_run <- identical(args[2L], "--run")
  if (is_run) {
    previous_path <- file.path(root, "preflight", "check_only", "numeric_report.json")
    if (!file.exists(previous_path)) stop("Complete and visually review the check-only preflight first")
    previous <- jsonlite::read_json(previous_path, simplifyVector = TRUE)
    if (!identical(previous$status, "INPUT_CHECK_PASS_PENDING_VISUAL") ||
        !identical(previous$config_sha256, generation_file_record(file.path(root, "generation_config.json"))$sha256)) {
      stop("The check-only record does not certify this complete production configuration")
    }
  }
  preflight <- if (is_run) file.path(root, "control", "run_preflight") else file.path(root, "preflight", "check_only")
  if (dir.exists(preflight)) stop("Refusing to overwrite a prior input preflight")
  dir.create(preflight, recursive = TRUE)
  status_path <- file.path(preflight, "status.json")
  generation_started <- FALSE
  write_status <- function(status, detail) {
    jsonlite::write_json(list(status = status, detail = detail, process_id = Sys.getpid(),
      updated_at = format(Sys.time(), tz = "UTC", usetz = TRUE), mode = args[2L],
      full_generation_started = generation_started, model_training_started = FALSE), status_path,
      auto_unbox = TRUE, pretty = TRUE, null = "null")
  }
  tryCatch({
    write_status("RUNNING", "Verifying registered full-scale source identities")
    records <- inspect_registered_sources(config)
    write_json_utf8(records, file.path(preflight, "input_records.json"))
    write_status("RUNNING", "Reading complete baseline and historical axes; no integration or count draw")
    baseline <- readRDS(config$sources$baseline$path)
    historical <- readRDS(config$sources$historical_records$path)
    canonical <- readRDS(config$sources$canonical$path)
    canonical <- canonical[c("cell_metadata", "gene_names", "peak_names", "grn_gt_positive")]
    canonical_manifest <- jsonlite::read_json(config$sources$canonical_manifest$path, simplifyVector = TRUE)
    gc()
    equilibrium <- readRDS(config$sources$equilibrium$path)
    design <- read.csv(config$sources$design$path, stringsAsFactors = FALSE, check.names = FALSE)
    peak_gene <- methods::as(Matrix::readMM(config$sources$peak_gene$path), "dgCMatrix")
    candidates <- read.csv(config$sources$candidate_edges$path, stringsAsFactors = FALSE, check.names = FALSE)
    inventory <- generation_input_inventory(baseline, historical, equilibrium, peak_gene)
    write_json_utf8(inventory, file.path(preflight, "object_inventory.json"))
    checks <- validate_generation_inputs(baseline, historical, equilibrium, design, peak_gene, candidates,
                                         config, canonical, canonical_manifest)
    write.csv(checks$cell_mapping, file.path(preflight, "cell_axis_mapping.csv"), row.names = FALSE)
    checks$cell_mapping <- NULL
    write_json_utf8(checks, file.path(preflight, "input_contract.json"))
    write_json_utf8(checks$resolved_configuration, file.path(preflight, "resolved_configuration.json"))
    after <- inspect_registered_sources(config)
    if (!identical(records, after)) stop("A registered source changed during preflight")
    report <- list(status = if (readiness$ready) "INPUT_CHECK_PASS_PENDING_VISUAL" else "HOLD_CONFIGURATION_PENDING",
      full_scale_input_contract = "PASS", configuration_ready = readiness$ready,
      blockers = readiness$blockers, full_generation_started = FALSE, model_training_started = FALSE,
      unit_fixture_used = FALSE, sources_before = records, sources_after = after,
      config_sha256 = generation_file_record(file.path(root, "generation_config.json"))$sha256,
      source_inputs_modified = FALSE, actual_configuration = checks$resolved_configuration,
      object_inventory = inventory, input_checks = checks,
      next_step = "complete_visual_preflight_and_author_selected_production_configuration")
    write_json_utf8(report, file.path(preflight, "numeric_report.json"))
    write_status(report$status, "Complete full-scale input inspection; no new data or model fit")
    if (identical(args[2L], "--check-only")) {
      cat(report$status, "\n")
      return(invisible(report))
    }
    validate_generation_config(config, require_ready = TRUE)
    gate_path <- file.path(root, "control", "generation_authorization.json")
    if (!file.exists(gate_path)) stop("A production-specific authorization record is required")
    gate <- jsonlite::read_json(gate_path, simplifyVector = TRUE)
    if (!identical(gate$status, "AUTHORIZED_AFTER_VISUAL_PREFLIGHT") ||
        !identical(gate$config_sha256, generation_file_record(file.path(root, "generation_config.json"))$sha256) ||
        !isTRUE(gate$actual_visual_inspection_passed)) stop("Production authorization or actual preflight figure review is incomplete")
    output <- file.path(root, "result")
    if (dir.exists(output) || file.exists(output)) stop("Refusing to overwrite an existing candidate result")
    generation_started <- TRUE
    result <- generate_candidate_dataset(baseline, historical, equilibrium, design, peak_gene, candidates,
      config, output, progress_callback = function(fraction, stage, detail) {
        write_status(stage, paste(format(fraction), detail))
      }, canonical = canonical, canonical_manifest = canonical_manifest)
    final_sources <- inspect_registered_sources(config)
    if (!identical(records, final_sources)) stop("A registered source changed during generation")
    result$sources_before <- records
    result$sources_after <- final_sources
    result$config_sha256 <- generation_file_record(file.path(root, "generation_config.json"))$sha256
    write_json_utf8(result, file.path(output, "numeric_report.json"))
    write_status("NUMERIC_COMPLETE_PENDING_VISUAL_ACCEPTANCE", "Candidate observations and complete truth exported; training not started")
    result
  }, error = function(condition) {
    write_status("FAILED", conditionMessage(condition))
    if (!is.null(condition$diagnostic) && is.data.frame(condition$diagnostic)) {
      write.csv(condition$diagnostic, file.path(preflight, "failure_diagnostic.csv"), row.names = FALSE)
    }
    write_json_utf8(list(status = "FAIL", reason = conditionMessage(condition), mode = args[2L],
      full_generation_started = generation_started, model_training_started = FALSE,
      authoritative_results_modified = FALSE), file.path(preflight, "failure.json"))
    stop(condition)
  })
}

if (sys.nframe() == 0L) run_generation_main()
