#!/usr/bin/env Rscript
# Phase 4 (Issue #7): Export real satellite land-cover rasters shipped with R `landscapemetrics`
#   1. podlasie_ccilc — Real European ESA CCI-LC satellite land cover (Podlasie, Poland)
#   2. augusta_nlcd   — Real US USGS NLCD satellite land cover (Augusta, Georgia)
#
# Usage:
#   Rscript inverse_experiments/v3/export_real_rasters.R <out_dir>

suppressPackageStartupMessages({
  library(landscapemetrics)
  library(terra)
})

args <- commandArgs(trailingOnly = TRUE)
out_dir <- if (length(args) >= 1) args[1] else "/content/work_real/rasters"
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

datasets <- c("podlasie_ccilc", "augusta_nlcd")
for (ds in datasets) {
  r <- terra::unwrap(get(ds, envir = asNamespace("landscapemetrics")))
  mat <- terra::as.matrix(r, wide = TRUE)
  mat[is.na(mat)] <- -1L
  out_csv <- file.path(out_dir, paste0(ds, ".csv"))
  write.table(mat, file = out_csv, sep = ",", row.names = FALSE, col.names = FALSE)
  cat(sprintf("[Real Raster] Exported %s: %dx%d, classes=%d -> %s\n",
              ds, nrow(mat), ncol(mat), length(unique(as.vector(mat[mat >= 0]))), out_csv))
}
