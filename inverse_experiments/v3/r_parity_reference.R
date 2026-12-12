#!/usr/bin/env Rscript
# Phase 4 (Issue #7): R landscapemetrics::window_lsm reference runner for parity check.
#
# Usage:
#   Rscript inverse_experiments/v3/r_parity_reference.R <case_dir>
#
# Reads each <case>_grid.csv in <case_dir>, runs landscapemetrics::window_lsm with a
# 5x5 moving window over all 56 thesis lsm_l_* metrics (cell size = 1x1), and writes
# <case>_r_<metric>.csv for direct comparison by r_parity_check.py --compare <case_dir>.

suppressPackageStartupMessages({
  library(landscapemetrics)
  library(terra)
})

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 1) {
  stop("Usage: Rscript r_parity_reference.R <case_dir>")
}
case_dir <- args[1]

metrics <- c(
  "ai", "area_cv", "area_mn", "area_sd", "cai_cv", "cai_mn", "cai_sd", "circle_cv",
  "circle_mn", "circle_sd", "cohesion", "condent", "contag", "core_cv", "core_mn",
  "core_sd", "dcad", "dcore_cv", "dcore_mn", "dcore_sd", "division", "ed", "ent",
  "frac_mn", "frac_sd", "iji", "joinent", "lpi", "lsi", "mesh", "msidi", "msiei",
  "mutinf", "ndca", "np", "pafrac", "para_cv", "para_mn", "para_sd", "pd", "pladj",
  "pr", "prd", "relmutinf", "rpr", "shape_cv", "shape_mn", "shape_sd", "shdi", "shei",
  "sidi", "siei", "split", "ta", "tca", "te"
)
what <- paste0("lsm_l_", metrics)
win <- matrix(1, nrow = 5, ncol = 5)

grid_files <- sort(list.files(case_dir, pattern = "_grid\\.csv$", full.names = TRUE))
if (length(grid_files) == 0) {
  stop(paste("No *_grid.csv files found in", case_dir))
}

for (gf in grid_files) {
  case_name <- sub("_grid\\.csv$", "", basename(gf))
  cat(sprintf("[R parity] Processing %s ...\n", case_name))
  mat <- as.matrix(read.csv(gf, header = FALSE))
  # Unit cell resolution (1m x 1m) in planar metric CRS matching Python pixel grid
  r <- terra::rast(mat)
  terra::ext(r) <- c(0, ncol(mat), 0, nrow(mat))
  terra::crs(r) <- "EPSG:3857"

  for (m in metrics) {
    key <- paste0("lsm_l_", m)
    out_path <- file.path(case_dir, sprintf("%s_r_%s.csv", case_name, m))
    tryCatch({
      res <- if (m == "rpr") {
        landscapemetrics::window_lsm(r, window = win, what = key, classes_max = 5)
      } else {
        landscapemetrics::window_lsm(r, window = win, what = key)
      }
      layer <- res[[1]][[key]]
      if (!is.null(layer)) {
        m_mat <- terra::as.matrix(layer, wide = TRUE)
        write.table(m_mat, file = out_path, sep = ",", row.names = FALSE, col.names = FALSE, na = "NaN")
      }
    }, error = function(e) {
      cat(sprintf("  [R parity] WARN %s / %s failed: %s\n", case_name, key, conditionMessage(e)))
    })
  }
}
cat("[R parity] Done.\n")
