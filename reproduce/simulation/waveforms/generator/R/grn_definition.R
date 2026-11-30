# Library module; do not execute directly. Used by stages 00, 01, and 03.
stage1_anchor_genes_definition <- function() c(
  "Arntl", "Clock", "Per1", "Per2", "Per3", "Cry1", "Cry2", "Nr1d1", "Nr1d2",
  "Npas2", "Dbp", "Tef", "Hlf", "Nfil3", "Rora", "Rorb", "Rorc", "Wee1",
  "Cdkn1a", "Usp2", "Fbxl3", "Csnk1d", "Csnk1e", "Ciart", "Bhlhe40", "Bhlhe41", "Fbxw11"
)

clock_phase_hours <- function() c(
  Arntl = 2, Clock = 2, Npas2 = 2, Rora = 2, Rorb = 2, Rorc = 2,
  Per1 = 14, Per2 = 14, Per3 = 14, Cry1 = 14, Cry2 = 14,
  Nr1d1 = 10, Nr1d2 = 10, Dbp = 6, Tef = 6, Hlf = 6, Nfil3 = 18,
  Wee1 = 18, Cdkn1a = 18, Usp2 = 12, Fbxl3 = 12, Csnk1d = 12,
  Csnk1e = 12, Ciart = 16, Bhlhe40 = 8, Bhlhe41 = 8, Fbxw11 = 12
)

load_simulation_gene_names <- function(path, n_genes) {
  real <- unique(trimws(readLines(path, encoding = "UTF-8", warn = FALSE)))
  real <- real[nzchar(real)]
  genes <- unique(c(stage1_anchor_genes_definition(), real))
  if (length(genes) > n_genes) genes <- genes[seq_len(n_genes)]
  missing_anchor <- setdiff(stage1_anchor_genes_definition(), genes)
  if (length(missing_anchor)) stop("N_GENES is too small for Stage1 anchors")
  if (length(genes) < n_genes) {
    genes <- c(genes, sprintf("SIM_G%05d", seq_len(n_genes - length(genes))))
  }
  genes
}

load_reference_peak_names <- function(path) {
  peaks <- unique(trimws(readLines(path, encoding = "UTF-8", warn = FALSE)))
  peaks[nzchar(peaks)]
}

load_tf_prior_names <- function(path) {
  tf_names <- trimws(readLines(path, encoding = "UTF-8", warn = FALSE))
  tf_names <- unique(tf_names[nzchar(tf_names)])
  if (!length(tf_names)) stop("TF prior list is empty")
  tf_names
}

read_sc_mo_grn_trrust <- function(path, gene_names, tf_names) {
  x <- utils::read.delim(path, header = TRUE, stringsAsFactors = FALSE, check.names = FALSE)
  required <- c("Source", "Target", "Relationship")
  missing <- setdiff(required, names(x))
  if (length(missing)) {
    stop("SC-MO-GRN-DB TRRUST file is missing: ", paste(missing, collapse = ", "))
  }
  x <- data.frame(
    regulator = trimws(as.character(x$Source)),
    target = trimws(as.character(x$Target)),
    relationship = trimws(as.character(x$Relationship)),
    stringsAsFactors = FALSE
  )
  x <- x[nzchar(x$regulator) & nzchar(x$target) & x$regulator != x$target &
           x$regulator %in% tf_names & x$regulator %in% gene_names &
           x$target %in% gene_names, , drop = FALSE]
  if (!nrow(x)) stop("no SC-MO-GRN-DB edges remain after TF/gene-axis filtering")
  split_rows <- split(seq_len(nrow(x)), paste(x$regulator, x$target, sep = "\r"))
  rows <- lapply(split_rows, function(index) {
    rel <- unique(tolower(x$relationship[index]))
    activation <- "activation" %in% rel
    repression <- "repression" %in% rel
    relationship_class <- if (activation && repression) {
      "conflicting"
    } else if (activation) {
      "activation"
    } else if (repression) {
      "repression"
    } else {
      "unknown"
    }
    data.frame(
      regulator = x$regulator[index[1L]],
      target = x$target[index[1L]],
      relationship_class = relationship_class,
      reference_effect = if (relationship_class == "activation") 1.5 else if (
        relationship_class == "repression") -1.5 else NA_real_,
      evidence_source = "SC-MO-GRN-DB:RN004_TextMining_TRRUST_Mouse_Nonspecific",
      evidence_rows = length(index),
      stringsAsFactors = FALSE
    )
  })
  result <- do.call(rbind, rows)
  rownames(result) <- NULL
  result
}

core_clock_edges <- function() {
  data.frame(
    regulator = c("Arntl", "Clock", "Arntl", "Clock", "Per2", "Nr1d1", "Nr1d2",
                  "Arntl", "Clock", "Nfil3"),
    target = c("Per1", "Per2", "Nr1d1", "Nr1d2", "Arntl", "Arntl", "Clock",
               "Dbp", "Tef", "Hlf"),
    effect = c(2.5, 2.5, 2.0, 2.0, -2.0, -1.8, -1.8, 2.2, 2.2, -1.5),
    stringsAsFactors = FALSE
  )
}

build_designed_grn <- function(reference_grn, gene_names, seed, tf_names = NULL,
                               secondary_dynamic_fraction = 0.10) {
  reference_edges <- data.frame(
    regulator = reference_grn$regulator,
    target = reference_grn$target,
    effect = reference_grn$reference_effect,
    relationship_class = reference_grn$relationship_class,
    evidence_source = reference_grn$evidence_source,
    stringsAsFactors = FALSE
  )
  unresolved <- !is.finite(reference_edges$effect)
  set.seed(seed + 101L)
  reference_edges$effect[unresolved] <- sample(
    c(-1.5, 1.5), sum(unresolved), replace = TRUE
  )
  core <- core_clock_edges()
  core$relationship_class <- ifelse(core$effect > 0, "activation", "repression")
  core$evidence_source <- "curated_core_clock"
  full <- rbind(core, reference_edges)
  full <- full[full$regulator %in% gene_names & full$target %in% gene_names &
                 full$regulator != full$target, , drop = FALSE]
  if (!is.null(tf_names)) {
    full <- full[full$regulator %in% tf_names, , drop = FALSE]
  }
  full <- full[!duplicated(full[c("regulator", "target")]), , drop = FALSE]
  phases <- clock_phase_hours()
  primary <- full$regulator %in% names(phases)
  set.seed(seed)
  secondary <- !primary & stats::runif(nrow(full)) < secondary_dynamic_fraction
  dynamic <- primary | secondary
  amplitude <- numeric(nrow(full))
  amplitude[primary] <- stats::runif(sum(primary), 0.4, 0.8)
  amplitude[secondary] <- stats::runif(sum(secondary), 0.2, 0.5)
  phase_h <- stats::runif(nrow(full), 0, 24)
  phase_h[primary] <- (
    phases[full$regulator[primary]] + stats::rnorm(sum(primary), 0, 0.3)
  ) %% 24
  data.frame(
    regulator = full$regulator,
    target = full$target,
    base_weight = full$effect,
    amplitude = amplitude,
    phase_h = phase_h,
    phase_rad = phase_h * 2 * pi / 24,
    is_designed_rhythmic = dynamic,
    relationship_class = full$relationship_class,
    evidence_source = full$evidence_source,
    stringsAsFactors = FALSE
  )
}

grn_for_scmultisim <- function(grn_dynamic, gene_names) {
  index <- setNames(seq_along(gene_names), gene_names)
  data.frame(
    target = as.integer(index[grn_dynamic$target]),
    regulator = as.integer(index[grn_dynamic$regulator]),
    effect = grn_dynamic$base_weight
  )
}