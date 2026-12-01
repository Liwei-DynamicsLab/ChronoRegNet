source(file.path("R", "baseline_scmultisim.R"), encoding = "UTF-8")

gene_names <- c("RealA", "SIM_G00001", "RealC", "RealD", "SIM_G00002")
peak_names <- c("PeakA", "PeakB")
result <- list(
  counts = matrix(
    c(10, 30, 50, 20, 40, 11, 31, 51, 21, 41),
    nrow = 5L,
    dimnames = list(c("1", "3", "5", "gene4", "gene5"), NULL)
  ),
  atac_counts = matrix(c(1, 0, 0, 1), nrow = 2L),
  region_to_gene = matrix(
    c(1, 5, 3, 3, 5, 1, 2, 4, 4, 2),
    nrow = 2L
  ),
  .n = list(grn.gene = 3L)
)

alignment <- restore_scmultisim_gene_axis(result, gene_names)
aligned <- alignment$result
stopifnot(
  identical(alignment$internal_to_input_gene_index, c(1L, 3L, 5L, 2L, 4L)),
  identical(alignment$input_to_internal_gene_index, c(1L, 4L, 2L, 5L, 3L)),
  identical(rownames(aligned$counts), gene_names),
  identical(colnames(aligned$region_to_gene), gene_names),
  identical(as.numeric(aligned$counts[, 1L]), c(10, 20, 30, 40, 50)),
  identical(as.numeric(aligned$region_to_gene[1L, ]), as.numeric(1:5))
)

rna_counts <- Matrix::Matrix(aligned$counts, sparse = TRUE)
atac_counts <- Matrix::Matrix(aligned$atac_counts, sparse = TRUE)
rownames(atac_counts) <- peak_names
bundle <- list(
  rna_counts = rna_counts,
  atac_counts = atac_counts,
  cell_type = c("CT1", "CT2"),
  gene_names = gene_names,
  peak_names = peak_names
)
validate_scmultisim_baseline(bundle)
invalid_bundle <- bundle
rownames(invalid_bundle$rna_counts) <- rev(gene_names)
stopifnot(inherits(
  try(validate_scmultisim_baseline(invalid_bundle), silent = TRUE),
  "try-error"
))

cat("scMultiSim gene-axis restoration test: PASS\n")
