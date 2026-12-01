source(file.path("R", "grn_definition.R"), encoding = "UTF-8")

genes <- c(stage1_anchor_genes_definition(), "G1", "G2")
tf_names <- c("Arntl", "Clock", "G1")
prior_path <- tempfile(fileext = ".tsv")
utils::write.table(
  data.frame(
    Source = c("Arntl", "G1", "G1"),
    Target = c("G1", "G2", "G2"),
    Relationship = c("Activation", "Unknown", "Unknown")
  ),
  prior_path,
  sep = "\t",
  row.names = FALSE,
  quote = FALSE,
  fileEncoding = "UTF-8"
)
reference <- read_sc_mo_grn_trrust(prior_path, genes, tf_names)
stopifnot(
  nrow(reference) == 2L,
  any(reference$relationship_class == "unknown"),
  any(reference$evidence_rows == 2L)
)

grn <- build_designed_grn(
  reference, genes, seed = 1L, tf_names = tf_names
)
indexed <- grn_for_scmultisim(grn, genes)
stopifnot(
  all(c(
    "regulator", "target", "base_weight", "amplitude", "phase_rad",
    "relationship_class", "evidence_source"
  ) %in% names(grn)),
  nrow(indexed) == nrow(grn),
  all(indexed$target >= 1L),
  all(indexed$regulator >= 1L),
  all(grn$regulator %in% tf_names),
  !any(grn$regulator == grn$target),
  all(is.finite(grn$base_weight)),
  all(grn$amplitude[!grn$is_designed_rhythmic] == 0)
)
cat("GRN definition test: PASS\n")