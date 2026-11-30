args <- commandArgs(TRUE)
root <- normalizePath(args[[1]], mustWork = TRUE)
mode <- args[[2]]
code_dir <- dirname(normalizePath(sub("^--file=", "", commandArgs(FALSE)[grepl("^--file=", commandArgs(FALSE))])))
palette <- jsonlite::fromJSON(file.path(code_dir, "palette.json"))
open_device <- function(path, extension, width, height) {
  if (extension == "png") ragg::agg_png(path, width = width, height = height, units = "in", res = 300, background = "white")
  else if (extension == "pdf") grDevices::cairo_pdf(filename = path, width = width, height = height, family = "Arial")
  else svglite::svglite(path, width = width, height = height, bg = "white", system_fonts = list(sans = "Arial"))
}
export <- function(visual, draw, width = 9, height = 3.5) {
  dir.create(visual, recursive = TRUE, showWarnings = FALSE)
  for (extension in c("png", "pdf", "svg")) {
    open_device(file.path(visual, paste0("checkpoint_figure.", extension)), extension, width, height)
    draw()
    grDevices::dev.off()
  }
}
if (mode %in% c("generation", "fixture-generation")) {
  section <- if (mode == "fixture-generation") "fixture" else "datasets"
  key <- args[[3]]
  source <- file.path(root, "transfers", section, key)
  visual <- file.path(root, section, key, "visualization")
  dir.create(visual, recursive = TRUE, showWarnings = FALSE)
  data <- read.csv(file.path(source, "visualization/source_data.csv"))
  manifest <- jsonlite::fromJSON(file.path(source, "input_manifest.json"))
  grid <- seq(-12, 12, length.out = 501)
  theory <- data.frame(panel = "theoretical_phase_density", item = grid,
                      value = exp(manifest$kappa * cos(grid*pi/12))/(24*besselI(manifest$kappa, 0)),
                      lower = NA_real_, upper = NA_real_)
  write.csv(rbind(data, theory), file.path(visual, "source_data.csv"), row.names = FALSE)
  draw <- function() {
    par(mfrow = c(1, 2), mar = c(4.4, 4.2, 2.5, 0.8), mgp = c(2.5, 0.7, 0), las = 1, cex = 0.9)
    histogram <- data[data$panel == "phase_offsets", ]
    plot(c(-12, 12), c(0, max(histogram$value, theory$value)*1.1), type = "n", bty = "l",
         xlab = "Phase offset from sample ZT (h)", ylab = "Density", main = paste("Kappa =", manifest$kappa))
    rect(histogram$lower, 0, histogram$upper, histogram$value, col = palette$palette$ZT16, border = "white")
    lines(theory$item, theory$value, col = palette$palette$C5)
    abline(v = 0, lty = 2, col = palette$palette$gray_dark)
    density <- data[data$panel == "count_density", ]
    centers <- barplot(density$value, names.arg = c("RNA", "ATAC"), ylim = c(0, 0.22),
                       col = c(palette$modality$RNA, palette$modality$ATAC), border = NA,
                       main = "Observation density", ylab = "Nonzero fraction")
    segments(centers-0.2, density$lower, centers+0.2, density$lower, lty = 2)
    segments(centers-0.2, density$upper, centers+0.2, density$upper, lty = 2)
  }
  export(visual, draw)
} else if (mode == "model") {
  training <- file.path(root, "datasets", args[[3]], args[[4]], "training")
  visual <- file.path(training, "visualization")
  dir.create(visual, recursive = TRUE, showWarnings = FALSE)
  file.copy(file.path(training, "validation_predictions.csv"), file.path(visual, "source_data.csv"), overwrite = TRUE)
  file.copy(file.path(training, "training_history.csv"), file.path(visual, "training_source_data.csv"), overwrite = TRUE)
  cells <- read.csv(file.path(visual, "source_data.csv"))
  history <- read.csv(file.path(visual, "training_source_data.csv"))
  metrics <- jsonlite::fromJSON(file.path(training, "evaluation.json"))
  draw <- function() {
    par(mfrow = c(1, 3), mar = c(4.3, 4.2, 2.5, 0.8), mgp = c(2.5, 0.7, 0), las = 1, cex = 0.9)
    plot(history$epoch, history$trn_loss, type = "l", col = palette$palette$C5,
         ylim = range(c(history$trn_loss, history$val_loss), finite = TRUE),
         xlab = "Epoch", ylab = "Total loss", main = "Checkpoint selection", bty = "l")
    evaluated <- is.finite(history$val_loss)
    eligible <- as.character(history$selection_eligible) %in% c("True", "TRUE")
    if (any(eligible & !evaluated)) stop("Nonfinite eligible validation loss")
    lines(history$epoch[evaluated], history$val_loss[evaluated], col = palette$palette$C1)
    abline(v = 31, col = palette$palette$gray_dark, lty = 2)
    points(metrics$best_epoch, metrics$selection_value, pch = 16)
    legend("topright", c("Training", "Validation"), col = c(palette$palette$C5, palette$palette$C1), lty = 1, bty = "n", cex = 0.75)
    plot(c(0, 24), c(0, 24), type = "n", xlab = "True phase (h)", ylab = "Predicted phase (h)",
         main = "Held-out cells", bty = "l")
    abline(0, 1, col = palette$palette$gray_dark, lty = 2)
    for (ct in unique(cells$cell_type)) {
      group <- cells[cells$cell_type == ct, ]
      points(group$true_phase_h, group$predicted_phase_h, pch = 16, cex = 0.25,
             col = grDevices::adjustcolor(palette$cell_type[[ct]], alpha.f = 0.22))
    }
    barplot(c(metrics$model_mae_h, metrics$sample_zt_mae_h), names.arg = c("ClockVAE", "Direct ZT"),
            col = c(palette$palette$C1, palette$palette$gray_dark), border = NA,
            ylim = c(0, max(metrics$model_mae_h, metrics$sample_zt_mae_h)*1.16), ylab = "Circular MAE (h)",
            main = paste("Kappa =", metrics$kappa_bio))
  }
  export(visual, draw, 10.5, 3.2)
} else if (mode == "summary") {
  data <- read.csv(file.path(root, "visualization/source_data.csv"))
  arms <- c("selected_78", "original_27", "zt_only", "direct_sample_zt")
  labels <- c("78 seeds + ZT", "27 seeds + ZT", "ClockVAE ZT-only", "Direct sample ZT")
  colors <- c(palette$palette$C1, palette$palette$C5, palette$palette$C3, palette$palette$gray_dark)
  markers <- c(16, 15, 17, 18)
  styles <- c(1, 1, 2, 3)
  reference <- data[data$arm == "zt_only", c("key", "mae_h")]
  data$reference_mae_h <- reference$mae_h[match(data$key, reference$key)]
  data$delta_mae_h <- data$mae_h-data$reference_mae_h
  if (any(!is.finite(data$delta_mae_h))) stop("Incomplete reference series")
  for (axis in c("kappa", "dispersion")) {
    visual <- file.path(root, "visualization", axis)
    dir.create(visual, recursive = TRUE, showWarnings = FALSE)
    write.csv(data, file.path(visual, "source_data.csv"), row.names = FALSE)
    x_column <- if (axis == "kappa") "kappa_bio" else "biological_circular_sd_h"
    x_label <- if (axis == "kappa") "Biological concentration (kappa)" else expression("Biological phase dispersion, "*sigma[bio]*" (h)")
    draw <- function() {
      par(mfrow = c(1, 2), mar = c(4.5, 4.4, 2.5, 0.8), mgp = c(2.6, 0.7, 0), las = 1, cex = 0.9)
      x_range <- range(data[[x_column]])
      plot(x_range, c(0, max(data$mae_h)*1.13), type = "n", xlab = x_label, ylab = "Circular MAE (h)", main = "Matched phase recovery", bty = "l")
      for (i in seq_along(arms)) {
        values <- data[data$arm == arms[i], ]
        values <- values[order(values[[x_column]]), ]
        lines(values[[x_column]], values$mae_h, type = "b", pch = markers[i], lty = styles[i], col = colors[i], lwd = 1.5)
      }
      legend(if (axis == "dispersion") "topleft" else "topright", labels, col = colors, lty = styles, pch = markers, bty = "n", cex = 0.68)
      comparison <- c(1, 2, 4)
      limits <- range(c(0, data$delta_mae_h))
      padding <- max(diff(limits)*0.1, 0.1)
      plot(x_range, limits+c(-padding, padding), type = "n", xlab = x_label,
           ylab = "MAE difference from ZT-only (h)", main = "Relative to ZT-only", bty = "l")
      abline(h = 0, col = palette$palette$gray_dark, lty = 2)
      for (i in comparison) {
        values <- data[data$arm == arms[i], ]
        values <- values[order(values[[x_column]]), ]
        lines(values[[x_column]], values$delta_mae_h, type = "b", pch = markers[i], lty = styles[i], col = colors[i], lwd = 1.5)
      }
      annotation_x <- x_range[2] - 0.08*diff(x_range)
      text(annotation_x, 0.08*max(diff(limits), 1), "worse than ZT-only", adj = c(1, 0), font = 3, cex = 0.76, col = palette$palette$gray_dark)
      text(annotation_x, -0.08*max(diff(limits), 1), "better than ZT-only", adj = c(1, 1), font = 3, cex = 0.76, col = palette$palette$gray_dark)
      legend("topright", labels[comparison], col = colors[comparison], lty = styles[comparison], pch = markers[comparison], bty = "n", cex = 0.7)
    }
    export(visual, draw)
  }
} else stop("Unknown plotting mode")
