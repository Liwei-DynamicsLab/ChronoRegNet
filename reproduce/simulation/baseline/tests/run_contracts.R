file_arg <- grep("^--file=", commandArgs(FALSE), value = TRUE)
if (length(file_arg) != 1L) stop("Run this test entry with Rscript")
test_dir <- dirname(normalizePath(sub("^--file=", "", file_arg)))
root <- dirname(test_dir)
local({
  previous <- setwd(root)
  on.exit(setwd(previous))
  files <- c("test_scmultisim_gene_axis.R", "test_scmultisim_progress.R",
             "test_resume_utils.R", "test_grn_definition.R")
  for (file in files) source(file.path("tests", file), local = new.env(parent = globalenv()))
  cat("BASELINE_SOURCE_CONTRACTS_PASS\n")
})
