restore_scmultisim_gene_axis <- function(result, gene_names) {
  required <- c("counts", "region_to_gene", ".n")
  missing <- setdiff(required, names(result))
  if (length(missing)) {
    stop("scMultiSim result is missing: ", paste(missing, collapse = ", "))
  }
  gene_names <- as.character(gene_names)
  n_genes <- length(gene_names)
  if (!n_genes || anyNA(gene_names) || anyDuplicated(gene_names)) {
    stop("gene_names must be non-empty, unique, and non-missing")
  }
  if (nrow(result$counts) != n_genes || ncol(result$region_to_gene) != n_genes) {
    stop("scMultiSim gene dimensions do not match the requested gene axis")
  }
  n_grn <- result$.n$grn.gene
  if (length(n_grn) != 1L || is.na(n_grn) || n_grn %% 1 != 0 ||
      n_grn < 0L || n_grn > n_genes) {
    stop("scMultiSim result has an invalid .n$grn.gene value")
  }
  n_grn <- as.integer(n_grn)
  internal_names <- rownames(result$counts)
  if (is.null(internal_names) || length(internal_names) != n_genes) {
    stop("scMultiSim counts must retain internal gene row names")
  }
  grn_gene_index <- suppressWarnings(as.integer(internal_names[seq_len(n_grn)]))
  if (anyNA(grn_gene_index) || anyDuplicated(grn_gene_index) ||
      any(grn_gene_index < 1L | grn_gene_index > n_genes)) {
    stop("scMultiSim GRN gene row names cannot be mapped to the input gene axis")
  }
  internal_to_input <- c(
    grn_gene_index,
    setdiff(seq_len(n_genes), grn_gene_index)
  )
  if (!identical(sort(internal_to_input), seq_len(n_genes))) {
    stop("scMultiSim internal-to-input gene mapping is not a permutation")
  }
  input_to_internal <- match(seq_len(n_genes), internal_to_input)
  result$counts <- result$counts[input_to_internal, , drop = FALSE]
  result$region_to_gene <- result$region_to_gene[, input_to_internal, drop = FALSE]
  rownames(result$counts) <- gene_names
  colnames(result$region_to_gene) <- gene_names
  list(
    result = result,
    internal_to_input_gene_index = internal_to_input,
    input_to_internal_gene_index = input_to_internal
  )
}

validate_scmultisim_baseline <- function(bundle) {
  if (!requireNamespace("Matrix", quietly = TRUE)) stop("Matrix is required")
  required <- c("rna_counts", "atac_counts", "cell_type", "gene_names", "peak_names")
  missing <- setdiff(required, names(bundle))
  if (length(missing)) stop("baseline bundle is missing: ", paste(missing, collapse = ", "))
  if (!inherits(bundle$rna_counts, "Matrix") && !is.matrix(bundle$rna_counts)) {
    stop("rna_counts must be genes x cells")
  }
  if (!inherits(bundle$atac_counts, "Matrix") && !is.matrix(bundle$atac_counts)) {
    stop("atac_counts must be peaks x cells")
  }
  n_cells <- ncol(bundle$rna_counts)
  if (length(n_cells) != 1L || ncol(bundle$atac_counts) != n_cells ||
      length(bundle$cell_type) != n_cells || length(bundle$gene_names) != nrow(bundle$rna_counts) ||
      length(bundle$peak_names) != nrow(bundle$atac_counts)) {
    stop("baseline matrix axes and metadata do not align")
  }
  rna_values <- if (inherits(bundle$rna_counts, "sparseMatrix")) {
    bundle$rna_counts@x
  } else {
    as.numeric(bundle$rna_counts)
  }
  atac_values <- if (inherits(bundle$atac_counts, "sparseMatrix")) {
    bundle$atac_counts@x
  } else {
    as.numeric(bundle$atac_counts)
  }
  gene_names <- as.character(bundle$gene_names)
  peak_names <- as.character(bundle$peak_names)
  cell_type <- as.character(bundle$cell_type)
  if (any(!is.finite(rna_values)) || any(rna_values < 0) ||
      any(!is.finite(atac_values)) || any(atac_values < 0) ||
      anyNA(cell_type) || any(!nzchar(cell_type)) ||
      anyNA(gene_names) || any(!nzchar(gene_names)) ||
      anyNA(peak_names) || any(!nzchar(peak_names)) ||
      anyDuplicated(gene_names) || anyDuplicated(peak_names)) {
    stop("baseline bundle contains invalid values or duplicate names")
  }
  if (!identical(as.character(rownames(bundle$rna_counts)),
                 as.character(bundle$gene_names)) ||
      !identical(as.character(rownames(bundle$atac_counts)),
                 as.character(bundle$peak_names))) {
    stop("baseline matrix row names do not match the declared gene/peak axes")
  }
  invisible(bundle)
}

scmultisim_result_to_baseline <- function(result, gene_names, peak_names, cell_type = NULL) {
  if ("counts_with_batches" %in% names(result)) {
    stop("counts_with_batches is not a valid biological baseline; use raw counts")
  }
  if (!"counts" %in% names(result) || !"atac_counts" %in% names(result)) {
    stop("scMultiSim result must contain raw counts and atac_counts")
  }
  if (is.null(cell_type)) {
    if (is.null(result$cell_meta) || !"cell_type" %in% names(result$cell_meta)) {
      stop("cell_type must be supplied when result$cell_meta lacks cell_type")
    }
    cell_type <- result$cell_meta$cell_type
  }
  result <- restore_scmultisim_gene_axis(result, gene_names)$result
  rna_counts <- methods::as(result$counts, "dgCMatrix")
  atac_counts <- methods::as(result$atac_counts, "dgCMatrix")
  rownames(atac_counts) <- peak_names
  bundle <- list(
    rna_counts = rna_counts,
    atac_counts = atac_counts,
    cell_type = as.character(cell_type), gene_names = as.character(gene_names),
    peak_names = as.character(peak_names),
    provenance = list(simulator = "scMultiSim", observation_noise_added = FALSE,
                      batch_effect_added = FALSE, direct_gene_rhythm_added = FALSE)
  )
  validate_scmultisim_baseline(bundle)
  bundle
}
