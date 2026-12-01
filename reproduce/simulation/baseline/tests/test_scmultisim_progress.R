source(
  file.path("R", "scmultisim_baseline_generation.R"),
  encoding = "UTF-8"
)

mock_namespace <- new.env(parent = baseenv())
mock_namespace$.rnaSeq <- function() invisible(NULL)
mock_namespace$.betaPoisson.vec <- function() invisible(NULL)
rna_body <- body(mock_namespace$.rnaSeq)
beta_body <- body(mock_namespace$.betaPoisson.vec)
options <- list(
  num.cells = 4L,
  num.genes = 5L,
  speed.up = TRUE,
  discrete.cif = TRUE,
  do.velocity = FALSE
)

progress_output <- character()
progress_connection <- textConnection(
  "progress_output", open = "w", local = TRUE
)
set.seed(2026)
expected_random <- runif(5L)
set.seed(2026)
observed_random <- with_scmultisim_progress(
  options,
  {
    mock_namespace$.rnaSeq()
    for (i in seq_len(2L * options$num.cells)) {
      mock_namespace$.betaPoisson.vec()
    }
    runif(5L)
  },
  namespace = mock_namespace,
  output = progress_connection
)
close(progress_connection)

stopifnot(
  identical(observed_random, expected_random),
  identical(body(mock_namespace$.rnaSeq), rna_body),
  identical(body(mock_namespace$.betaPoisson.vec), beta_body),
  grepl("100% \\(4/4 cells\\)", paste(progress_output, collapse = "\n")),
  grepl("stage 1/3", paste(progress_output, collapse = "\n")),
  grepl("stage 2/3", paste(progress_output, collapse = "\n"))
)

interrupted_output <- character()
interrupted_connection <- textConnection(
  "interrupted_output", open = "w", local = TRUE
)
interrupted <- try(
  with_scmultisim_progress(
    options,
    {
      mock_namespace$.rnaSeq()
      mock_namespace$.betaPoisson.vec()
      stop("expected test interruption")
    },
    namespace = mock_namespace,
    output = interrupted_connection
  ),
  silent = TRUE
)
close(interrupted_connection)

stopifnot(
  inherits(interrupted, "try-error"),
  identical(body(mock_namespace$.rnaSeq), rna_body),
  identical(body(mock_namespace$.betaPoisson.vec), beta_body),
  grepl(
    "interrupted before completion",
    paste(interrupted_output, collapse = "\n")
  )
)

fallback_namespace <- new.env(parent = baseenv())
fallback_namespace$.rnaSeq <- function() invisible(NULL)
fallback_namespace$.betaPoisson.vec <- 1L
fallback_rna_body <- body(fallback_namespace$.rnaSeq)
fallback_output <- character()
fallback_connection <- textConnection(
  "fallback_output", open = "w", local = TRUE
)
fallback_value <- with_scmultisim_progress(
  options,
  42L,
  namespace = fallback_namespace,
  output = fallback_connection
)
close(fallback_connection)
stopifnot(
  identical(fallback_value, 42L),
  identical(body(fallback_namespace$.rnaSeq), fallback_rna_body),
  grepl(
    "running with native stage output",
    paste(fallback_output, collapse = "\n")
  )
)

fallback_labels <- suppressWarnings(extract_cell_type_from_scmultisim(
  list(counts = matrix(0, nrow = 2L, ncol = 5L)),
  n_cell_types = 2L,
  population_size = c(2L, 3L)
))
stopifnot(identical(
  fallback_labels, c("CT1", "CT1", "CT2", "CT2", "CT2")
))
cat("scMultiSim progress test: PASS\n")
