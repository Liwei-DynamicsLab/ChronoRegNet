source(file.path("R", "resume_utils.R"), encoding = "UTF-8")

root <- tempfile("signature-test-")
dir.create(root)
input <- file.path(root, "input.txt")
output <- file.path(root, "output.txt")
signature_path <- file.path(root, "signature.rds")
writeLines("input", input, useBytes = TRUE)
writeLines("output", output, useBytes = TRUE)
signature <- build_artifact_signature(
  "test", c(data = input), list(parameter = 1L)
)
write_artifact_signature(
  signature, signature_path, c(result = output)
)
stopifnot(
  identical(names(signature$input_md5), "data"),
  resume_artifact_if_valid(
    c(result = output), signature_path, signature, TRUE
  )
)
writeLines("corrupted", output, useBytes = TRUE)
corrupt_error <- tryCatch(
  resume_artifact_if_valid(
    c(result = output), signature_path, signature, TRUE
  ),
  error = function(error) conditionMessage(error)
)
stopifnot(grepl("checksum mismatch", corrupt_error, fixed = TRUE))
cat("artifact signature test: PASS\n")
