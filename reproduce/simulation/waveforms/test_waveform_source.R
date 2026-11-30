args <- commandArgs(TRUE)
if (length(args) != 1L) stop("test_waveform_source.R CODE_DIR")
code <- normalizePath(args[1L], winslash = "/", mustWork = TRUE)
source(file.path(code, "mainline_generation.R"))
source_generation_modules(code)
shape <- candidate_spline_shape()
check <- function(name, value) {
  if (!isTRUE(value)) stop("Waveform source contract failed: ", name)
  data.frame(check = name, passed = TRUE)
}
rows <- list()
rows[[1]] <- check("R_source_files_parse", all(vapply(list.files(code, pattern = "[.]R$",
  recursive = TRUE, full.names = TRUE), function(path) { parse(path); TRUE }, logical(1))))
mean <- stats::integrate(shape$value, 0, 2 * pi, rel.tol = 1e-10)$value / (2 * pi)
rms <- sqrt(stats::integrate(function(x) shape$value(x)^2, 0, 2 * pi,
  rel.tol = 1e-10)$value / (2 * pi))
rows[[2]] <- check("spline_continuous_zero_mean", abs(mean) < 1e-9)
rows[[3]] <- check("spline_dynamic_RMS_matches_cosine", abs(rms - 1 / sqrt(2)) < 1e-9)
rows[[4]] <- check("spline_periodic_value", abs(shape$raw(0) - shape$raw(2 * pi)) < 1e-10)
rows[[5]] <- check("spline_periodic_first_derivative", abs(shape$raw(0, deriv = 1) - shape$raw(2 * pi, deriv = 1)) < 1e-10)
rows[[6]] <- check("spline_periodic_second_derivative", abs(shape$raw(0, deriv = 2) - shape$raw(2 * pi, deriv = 2)) < 1e-10)
residual <- stats::integrate(function(x) (shape$value(x) - shape$h1_cos * cos(x) -
  shape$h1_sin * sin(x))^2, 0, 2 * pi, rel.tol = 1e-10)$value / (2 * pi)
rows[[7]] <- check("spline_has_non_H1_energy", residual > 1e-5)
set.seed(42)
phi <- runif(3, 0, 2 * pi)
base <- list(beta0 = c(0.4, -0.2, 0.7), beta_cos = c(0.1, -0.08, 0),
  beta_sin = c(0.04, 0.03, 0), normalization_factor = c(1, 1, 1))
settings <- list(arm = "random_phase_h1", phi_seed = 42, dense_grid_points = 384)
h1 <- prepare_candidate_waveform(base, phi, settings)
settings$arm <- "periodic_spline"
sp <- prepare_candidate_waveform(base, phi, settings)
rows[[8]] <- check("paired_phi", identical(h1$waveform_phi, sp$waveform_phi))
rows[[9]] <- check("paired_beta0", identical(h1$beta0, sp$beta0))
rows[[10]] <- check("paired_dynamic_scale", identical(h1$waveform_scale, sp$waveform_scale))
rows[[11]] <- check("static_support_retained", waveform_weight(sp, 0)[3] == base$beta0[3])
rows[[12]] <- check("frozen_ATAC_coefficients_shared", identical(h1$beta_cos_frozen_atac,
  sp$beta_cos_frozen_atac) && identical(h1$beta_sin_frozen_atac, sp$beta_sin_frozen_atac))
theta <- 0.71
gt <- data.frame(beta0 = sp$beta0, waveform_scale = sp$waveform_scale,
  waveform_phi_rad = phi, waveform_arm = "periodic_spline")
rows[[13]] <- check("full_GT_equals_ODE_weight", max(abs(waveform_weight(sp, theta) -
  waveform_gt_weights(gt, theta))) < 1e-12)
state <- c(0.5, 0.7, 0.9)
actual_drift <- periodic_drift(state, theta, sp, 1:3, c(2, 3, 1),
  rep(0.2, 3), 0.5, integer(), numeric(), numeric())
expected_drift <- rep(0.2, 3) + weighted_target_sum(c(2, 3, 1),
  waveform_gt_weights(gt, theta) * state, 3) - 0.5 * state
rows[[14]] <- check("full_GT_equals_actual_drift_coefficients", max(abs(actual_drift - expected_drift)) < 1e-12)
result <- list(status = "PASS", data_generation_started = FALSE,
  model_training_started = FALSE, checks = do.call(rbind, rows),
  spline_shape_mean = mean, spline_shape_RMS = rms,
  non_H1_energy_fraction = residual / rms^2,
  source_curve = data.frame(theta_rad = seq(0, 2 * pi, length.out = 385),
    time_h = seq(0, 24, length.out = 385),
    random_phase_h1_reference = cos(seq(0, 2 * pi, length.out = 385)),
    periodic_spline_reference = shape$value(seq(0, 2 * pi, length.out = 385))),
  R_version = R.version.string)
cat(jsonlite::toJSON(result, auto_unbox = TRUE, pretty = TRUE), "\n")
