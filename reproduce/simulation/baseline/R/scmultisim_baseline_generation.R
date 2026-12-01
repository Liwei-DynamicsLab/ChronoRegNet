format_scmultisim_elapsed <- function(start_time) {
  elapsed <- as.integer(difftime(Sys.time(), start_time, units = "secs"))
  sprintf(
    "%02d:%02d:%02d",
    elapsed %/% 3600L,
    (elapsed %% 3600L) %/% 60L,
    elapsed %% 60L
  )
}

render_scmultisim_progress <- function(state, force = FALSE) {
  completed_calls <- min(state$calls, state$total_calls)
  percent <- floor(100 * completed_calls / state$total_calls)
  if (!force && percent <= state$last_percent) return(invisible(NULL))
  if (state$line_closed && percent >= 100L) return(invisible(NULL))

  ratio <- completed_calls / state$total_calls
  width <- 30L
  filled <- floor(width * ratio)
  bar <- paste0(
    strrep("=", filled),
    strrep("-", width - filled)
  )
  completed_cells <- min(state$n_cells, completed_calls %/% 2L)
  cat(
    sprintf(
      "\r[scMultiSim RNA] |%s| %3d%% (%d/%d cells) elapsed %s",
      bar, percent, completed_cells, state$n_cells,
      format_scmultisim_elapsed(state$start_time)
    ),
    file = state$output
  )
  try(flush(state$output), silent = TRUE)
  flush.console()
  state$last_percent <- percent
  if (percent >= 100L) {
    cat("\n", file = state$output)
    state$line_closed <- TRUE
  }
  invisible(NULL)
}

with_scmultisim_progress <- function(options, code,
                                     namespace = asNamespace("scMultiSim"),
                                     output = stdout()) {
  n_cells <- as.integer(options$num.cells)
  supported <- length(n_cells) == 1L && !is.na(n_cells) && n_cells > 0L &&
    isTRUE(options$speed.up) &&
    isTRUE(options$discrete.cif) &&
    identical(options$do.velocity, FALSE) &&
    exists(".rnaSeq", envir = namespace, inherits = FALSE) &&
    exists(".betaPoisson.vec", envir = namespace, inherits = FALSE)
  if (!supported) {
    cat(
      "[scMultiSim] exact RNA progress is unavailable for this configuration; ",
      "running with native stage output.\n",
      sep = "", file = output
    )
    return(force(code))
  }

  state <- new.env(parent = emptyenv())
  state$n_cells <- n_cells
  # Discrete CIF samples regulator activity, then final counts: two calls per cell.
  state$total_calls <- 2L * n_cells
  state$calls <- 0L
  state$last_percent <- -1L
  state$start_time <- Sys.time()
  state$output <- output
  state$rna_announced <- FALSE
  state$line_closed <- FALSE
  traced <- character()
  success <- FALSE

  rna_tracer <- local({
    progress <- state
    function() {
      if (!progress$rna_announced) {
        cat(
          "[scMultiSim] stage 2/3 | RNA setup and Beta-Poisson simulation\n",
          file = progress$output
        )
        progress$rna_announced <- TRUE
      }
    }
  })
  beta_poisson_tracer <- local({
    progress <- state
    function() {
      progress$calls <- progress$calls + 1L
      render_scmultisim_progress(progress)
    }
  })

  on.exit({
    for (name in rev(traced)) {
      suppressMessages(invisible(untrace(name, where = namespace)))
    }
    if (success && !state$line_closed) {
      state$calls <- state$total_calls
      render_scmultisim_progress(state, force = TRUE)
    } else if (!success && state$calls > 0L && !state$line_closed) {
      cat("\n[scMultiSim RNA] interrupted before completion.\n", file = output)
    }
  }, add = TRUE)
  install_error <- NULL
  for (item in list(
      list(name = ".rnaSeq", tracer = rna_tracer),
      list(name = ".betaPoisson.vec", tracer = beta_poisson_tracer))) {
    tryCatch(
      suppressMessages(invisible(trace(
        item$name, where = namespace, tracer = item$tracer, print = FALSE
      ))),
      error = function(error) {
        install_error <<- conditionMessage(error)
      }
    )
    if (!is.null(install_error)) break
    traced <- c(traced, item$name)
  }
  if (!is.null(install_error)) {
    for (name in rev(traced)) {
      suppressMessages(invisible(untrace(name, where = namespace)))
    }
    traced <- character()
    cat(
      "[scMultiSim] progress instrumentation could not be installed; ",
      "running with native stage output.\n",
      sep = "", file = output
    )
    return(force(code))
  }

  cat(
    sprintf(
      "[scMultiSim] stage 1/3 | CIF, ATAC and kinetic-parameter setup | cells=%d genes=%d\n",
      n_cells, as.integer(options$num.genes)
    ),
    file = output
  )
  result <- force(code)
  success <- TRUE
  result
}

validate_intrinsic_noise <- function(intrinsic_noise) {
  value <- as.numeric(intrinsic_noise)
  if (length(value) != 1L || !is.finite(value) || value < 0 || value > 1) {
    stop("intrinsic_noise must be one finite number in [0, 1]")
  }
  value
}

build_scmultisim_options <- function(
    grn_indexed, n_cells, n_genes, n_cell_types, seed, intrinsic_noise) {
  if (!requireNamespace("ape", quietly = TRUE)) stop("ape is required")
  intrinsic_noise <- validate_intrinsic_noise(intrinsic_noise)
  population <- rep(n_cells %/% n_cell_types, n_cell_types)
  population[seq_len(n_cells %% n_cell_types)] <- population[seq_len(n_cells %% n_cell_types)] + 1L
  tree <- ape::read.tree(text = paste0("(", paste0("CT", seq_len(n_cell_types), ":1", collapse = ","), ");"))
  list(
    GRN = grn_indexed, num.cells = as.integer(n_cells), num.genes = as.integer(n_genes),
    tree = tree, discrete.cif = TRUE, discrete.pop.size = as.integer(population),
    num.cifs = 50L, diff.cif.fraction = 0.8, cif.sigma = 0.3,
    do.velocity = FALSE, atac.effect = 0.6, intrinsic.noise = intrinsic_noise,
    dynamic.GRN = NULL, speed.up = TRUE, rand.seed = as.integer(seed)
  )
}

extract_cell_type_from_scmultisim <- function(
    result, n_cell_types, population_size = NULL) {
  metadata <- result$cell_meta
  if (!is.null(metadata)) {
    for (name in c("cell_type", "pop", "population", "cluster", "group")) {
      if (name %in% colnames(metadata) && length(unique(metadata[[name]])) <= n_cell_types) {
        return(paste0("CT", as.integer(factor(metadata[[name]]))))
      }
    }
  }
  warning("scMultiSim cell type column not recognized; using documented discrete population order")
  if (is.null(population_size)) {
    population_size <- rep(ncol(result$counts) %/% n_cell_types, n_cell_types)
    population_size[seq_len(ncol(result$counts) %% n_cell_types)] <-
      population_size[seq_len(ncol(result$counts) %% n_cell_types)] + 1L
  }
  population_size <- as.integer(population_size)
  if (length(population_size) != n_cell_types ||
      any(population_size < 0L) || sum(population_size) != ncol(result$counts)) {
    stop("discrete population sizes do not align with scMultiSim cells")
  }
  rep(paste0("CT", seq_len(n_cell_types)), times = population_size)
}

align_peak_names <- function(reference_names, n_regions) {
  if (length(reference_names) >= n_regions) return(reference_names[seq_len(n_regions)])
  c(reference_names, sprintf("SIM_PEAK_%06d", seq_len(n_regions - length(reference_names))))
}

run_scmultisim_baseline <- function(options, gene_names, reference_peak_names,
                                    n_cell_types, seed) {
  if (!requireNamespace("scMultiSim", quietly = TRUE)) stop("scMultiSim is not installed")
  if (!"package:scMultiSim" %in% search()) {
    suppressPackageStartupMessages(
      library("scMultiSim", character.only = TRUE)
    )
  }
  package_version <- as.character(utils::packageVersion("scMultiSim"))
  set.seed(seed)
  result <- with_scmultisim_progress(
    options,
    scMultiSim::sim_true_counts(options, return_summarized_exp = FALSE)
  )
  cat("[scMultiSim] stage 3/3 | result conversion and gene-axis restoration\n")
  result <- restore_scmultisim_gene_axis(result, gene_names)$result
  peak_names <- align_peak_names(reference_peak_names, nrow(result$atac_counts))
  cell_type <- extract_cell_type_from_scmultisim(
    result, n_cell_types, options$discrete.pop.size
  )
  rna_counts <- methods::as(result$counts, "dgCMatrix")
  atac_counts <- methods::as(result$atac_counts, "dgCMatrix")
  rownames(atac_counts) <- peak_names
  bundle <- list(
    rna_counts = rna_counts,
    atac_counts = atac_counts,
    cell_type = cell_type, gene_names = gene_names, peak_names = peak_names,
    provenance = list(
      simulator = "scMultiSim", version = package_version,
      intrinsic_noise = options$intrinsic.noise,
      data_role = "latent_biological_abundance",
      observation_noise_added = FALSE, batch_effect_added = FALSE,
      direct_gene_rhythm_added = FALSE, dynamic_grn_enabled = FALSE,
      gene_axis_restored = TRUE
    )
  )
  validate_scmultisim_baseline(bundle)
  peak_gene_map <- methods::as(result$region_to_gene, "dgCMatrix")
  rownames(peak_gene_map) <- peak_names
  colnames(peak_gene_map) <- gene_names
  if (!identical(dim(peak_gene_map), c(length(peak_names), length(gene_names))) ||
      !identical(rownames(peak_gene_map), peak_names) ||
      !identical(colnames(peak_gene_map), gene_names)) {
    stop("scMultiSim region_to_gene axes do not match baseline")
  }
  list(baseline = bundle, peak_gene_map = peak_gene_map, package_version = package_version)
}
