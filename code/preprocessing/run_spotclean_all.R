# =====================================
# run_spotclean_all.R
# Runs spotclean_script.R across all sample folders in a parent directory,
# sweeping every combination of radius and kernel.
# =====================================

# ---- Configuration ----
SAMPLES_DIR   <- "data/raw"        # parent folder containing per-sample subfolders
OUTPUT_DIR    <- "data/clean"   # where each sample's output will go
SCRIPT_PATH   <- "scripts/spotclean_script.R"  # path to your SpotClean script

# Parameter sweep. Every combination of RADII x KERNELS is run for every sample,
# and all of a sample's outputs land in the SAME folder: data/clean/<sample>/.
RADII   <- c(10, 15, 20)

# Valid kernels are: gaussian, linear, laplace, cauchy.
# NOTE: "uniform" is NOT a SpotClean kernel -- 'linear' is used as the second
# kernel here. Change this vector to use laplace and/or cauchy instead.
KERNELS <- c("gaussian", "linear")

# Skip a sample when every expected output file is already present. Lets an
# interrupted sweep be resumed without recomputing finished samples.
SKIP_EXISTING <- TRUE

# Use the Rscript belonging to this R installation rather than relying on PATH,
# which RStudio does not always inherit on Windows.
RSCRIPT <- file.path(R.home("bin"), "Rscript")

# ---- Get list of sample folders ----
sample_dirs <- list.dirs(SAMPLES_DIR, recursive = FALSE, full.names = TRUE)

if (length(sample_dirs) == 0) {
  stop("No sample folders found in ", SAMPLES_DIR)
}

combos <- expand.grid(kernel = KERNELS, radius = RADII, stringsAsFactors = FALSE)

cat("Found", length(sample_dirs), "sample folders.\n")
cat("Sweeping", nrow(combos), "parameter combination(s) per sample:",
    paste(sprintf("%s/r=%d", combos$kernel, combos$radius), collapse = ", "), "\n")
cat("Total runs:", length(sample_dirs) * nrow(combos), "\n")

# The files spotclean_script.R is expected to produce for one sample.
expected_outputs <- function(out_dir, sample_name) {
  c(
    file.path(out_dir, sprintf("cleaned_feature_bc_matrix_kernel=%s_radius=%d.h5ad",
                               combos$kernel, combos$radius)),
    file.path(out_dir, paste0(sample_name, "_SpotClean_sweep.png"))
  )
}

failed <- character(0)
skipped <- character(0)

# ---- Run spotclean_script.R on each sample ----
for (sample_dir in sample_dirs) {
  sample_name <- basename(sample_dir)
  out_dir <- file.path(OUTPUT_DIR, sample_name)

  cat("\n=====================================\n")
  cat("Running SpotClean on:", sample_name, "\n")
  cat("=====================================\n")

  if (SKIP_EXISTING && all(file.exists(expected_outputs(out_dir, sample_name)))) {
    cat("All outputs already present -- skipping.\n")
    skipped <- c(skipped, sample_name)
    next
  }

  cat("sample dir: ", sample_dir, "\n")

  result <- system2(
    RSCRIPT,
    args = c(
      SCRIPT_PATH,
      "-i", sample_dir,
      "-o", out_dir,
      "-r", paste(RADII, collapse = ","),
      "-k", paste(KERNELS, collapse = ",")
    ),
    stdout = "",   # print output to console as it runs
    stderr = ""
  )

  if (result != 0) {
    cat("WARNING:", sample_name, "failed (exit code", result, ")\n")
    failed <- c(failed, sample_name)
  }
}

cat("\nAll samples processed.\n")
if (length(skipped) > 0) {
  cat("Skipped (already complete) (", length(skipped), "):",
      paste(skipped, collapse = ", "), "\n")
}
if (length(failed) > 0) {
  cat("Failed samples (", length(failed), "):",
      paste(failed, collapse = ", "), "\n")
}
