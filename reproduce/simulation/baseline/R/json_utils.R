json_scalar <- function(value) {
  if (length(value) == 0L || is.na(value)) return("null")
  if (is.logical(value)) return(if (value) "true" else "false")
  if (is.numeric(value)) {
    if (!is.finite(value)) return("null")
    return(format(value, scientific = FALSE, trim = TRUE, digits = 16))
  }
  encodeString(as.character(value), quote = '"', na.encode = FALSE)
}

to_json_base <- function(value, indent = 0L) {
  space <- strrep(" ", indent)
  child_space <- strrep(" ", indent + 2L)
  if (is.null(value)) return("null")
  if (is.data.frame(value)) value <- as.list(value)
  if (is.list(value)) {
    if (!length(value)) return("{}")
    named <- !is.null(names(value)) && all(nzchar(names(value)))
    entries <- vapply(seq_along(value), function(i) {
      encoded <- to_json_base(value[[i]], indent + 2L)
      if (named) paste0(child_space, json_scalar(names(value)[i]), ": ", encoded)
      else paste0(child_space, encoded)
    }, character(1))
    brackets <- if (named) c("{", "}") else c("[", "]")
    return(paste0(brackets[1L], "\n", paste(entries, collapse = ",\n"),
                  "\n", space, brackets[2L]))
  }
  if (length(value) > 1L) {
    entries <- vapply(as.list(value), to_json_base, character(1), indent = indent + 2L)
    return(paste0("[", paste(entries, collapse = ", "), "]"))
  }
  json_scalar(value)
}

write_json_utf8 <- function(value, path) {
  writeLines(to_json_base(value), path, useBytes = TRUE)
  invisible(path)
}
