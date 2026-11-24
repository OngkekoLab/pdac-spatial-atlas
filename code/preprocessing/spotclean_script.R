library(Seurat)
library(SeuratObject)
library(SpotClean)
library(optparse)
library(reticulate)
library(arrow)
library(cowplot)
library(S4Vectors)
library(ggplot2)
library(grid)
library(Matrix)

# anndata is imported through reticulate to write the .h5ad; py_require() lets
# reticulate provision it instead of depending on whatever Python is active.
reticulate::py_require("anndata")

VALID_KERNELS <- c("gaussian", "linear", "laplace", "cauchy")

option_list = list(
  make_option(c("-i", "--input"), action = "store", default = "", type = 'character',
              help = "Path to spaceranger counts outs"),
  make_option(c("-o", "--output"), action = "store", default = "", type = 'character',
              help = "Output directory"),
  make_option(c("-r", "--radius"), action = "store", default = "15", type = 'character',
              help = "Decontamination radius; comma-separated to sweep, e.g. 10,15,20 [default %default]"),
  make_option(c("-k", "--kernel"), action = "store", default = "gaussian", type = 'character',
              help = paste0("Contamination kernel; comma-separated to sweep. One or more of: ",
                            paste(VALID_KERNELS, collapse = ", "), " [default %default]"))
)
opt = parse_args(OptionParser(option_list = option_list))

# Both options take a single value or a comma-separated list, so the original
# single-combination usage ("-r 15 -k gaussian") still behaves as before.
split_arg <- function(x) trimws(strsplit(as.character(x), ",", fixed = TRUE)[[1]])

radii <- suppressWarnings(as.integer(split_arg(opt$radius)))
kernels <- split_arg(opt$kernel)

# Validate up front. spotclean() only checks these after several minutes of EM,
# and then reports a bare "invalid argument(s) (kernel)" without saying what it got.
if (!nzchar(opt$input)) {
  stop("--input is required (path to a spaceranger sample folder)", call. = FALSE)
}
if (!nzchar(opt$output)) {
  stop("--output is required (relative to the working directory)", call. = FALSE)
}
bad_kernels <- setdiff(kernels, VALID_KERNELS)
if (length(bad_kernels) > 0) {
  stop("--kernel must be one of: ", paste(VALID_KERNELS, collapse = ", "),
       " (got '", paste(bad_kernels, collapse = "', '"), "')", call. = FALSE)
}
if (any(is.na(radii)) || any(radii <= 0)) {
  stop("--radius must be positive integers (got '", opt$radius, "')", call. = FALSE)
}

# =====================================
# Run
# =====================================

cwd <- getwd()

# Name the sample after its own folder, not the folder above it.
sample <- basename(opt$input)

if (grepl("HD", opt$input)) {
  IN_PATH = file.path(cwd, opt$input, "binned_outputs", "square_002um")

  tissue_parquet_file <- read_parquet(file = paste0(IN_PATH, "/spatial/tissue_positions.parquet"))
  write.csv(tissue_parquet_file,
            file = paste0(IN_PATH, "/spatial/tissue_positions.csv"),
            row.names = FALSE,
            quote = FALSE)

  slide_info <- read10xSlide(tissue_csv_file = paste0(IN_PATH, "/spatial/tissue_positions.csv"),
                             tissue_img_file = paste0(IN_PATH, "/spatial/tissue_lowres_image.png"),
                             scale_factor_file = paste0(IN_PATH, "/spatial/scalefactors_json.json"))
} else {
  IN_PATH = file.path(cwd, opt$input)
  slide_info <- read10xSlide(tissue_csv_file = paste0(IN_PATH, "/spatial/tissue_positions.csv"),
                             tissue_img_file = paste0(IN_PATH, "/spatial/tissue_lowres_image.png"),
                             scale_factor_file = paste0(IN_PATH, "/spatial/scalefactors_json.json"))
}

# All of a sample's outputs land directly in this one folder, distinguished by
# filename rather than by nested kernel=/radius= subdirectories.
OUT_PATH = file.path(cwd, opt$output)
if (!dir.exists(OUT_PATH)) {
  dir.create(OUT_PATH, recursive = TRUE)
}

# Read the matrix and build the slide object ONCE, then reuse across the whole
# sweep -- only spotclean() itself depends on radius/kernel.
raw_mat <- read10xRawH5(paste0(IN_PATH, '/raw_feature_bc_matrix.h5'))
slide_obj <- createSlide(count_mat = raw_mat,
                         slide_info = slide_info,
                         gene_cutoff = 0.01)
metadata(slide_obj)$slide$total_counts <- Matrix::colSums(raw_mat)

# The first four panels describe the input slide and are identical for every
# parameter combination, so they are built once and repeated down each row.
base_plots <- list(
  visualizeSlide(slide_obj = slide_obj, title = paste0(sample, ' Slide Image')),
  visualizeLabel(slide_obj, "tissue", title = paste0(sample, ' In-Tissue Barcodes')),
  visualizeHeatmap(slide_obj, "total_counts", title = paste0(sample, ' Total Counts')),
  visualizeHeatmap(slide_obj, 'INS', title = paste0(sample, ' INS Expression'))
)

# =====================================
# Define functions
# =====================================

export_decont <- function(decont_obj, spatial_folder, out_folder, file_name) {
  if (!dir.exists(out_folder)) {
    dir.create(out_folder, recursive = TRUE)
  }

  seurat_obj <- convertToSeurat(decont_obj, spatial_folder)

  # convertToSeurat() only fills the 'counts' layer, so mirror the decontaminated
  # matrix into 'data' as well for anything downstream that expects both.
  counts <- LayerData(seurat_obj, assay = "Spatial", layer = "counts")
  LayerData(seurat_obj, assay = "Spatial", layer = "data") <- counts

  obs <- seurat_obj@meta.data
  var <- data.frame(row.names = rownames(counts))

  # Spot coordinates, as obsm['spatial'] in (x = pxl_col, y = pxl_row) order,
  # which is what scanpy/squidpy/cell2location expect.
  coords <- GetTissueCoordinates(seurat_obj)
  xy <- if (all(c("x", "y") %in% colnames(coords))) {
    c("x", "y")
  } else {
    c("imagecol", "imagerow")
  }
  coords <- as.matrix(coords[colnames(counts), xy, drop = FALSE])
  colnames(coords) <- c("x", "y")

  anndata <- reticulate::import("anndata", convert = FALSE)
  adata <- anndata$AnnData(X = Matrix::t(counts),
                           obs = obs,
                           var = var,
                           obsm = list(spatial = coords))
  adata$write(file.path(out_folder, paste0(file_name, ".h5ad")), compression = "gzip")

  invisible(NULL)
}

# =====================================
# Parameter sweep
# =====================================

combos <- expand.grid(kernel = kernels, radius = radii, stringsAsFactors = FALSE)

cat("Sweeping", nrow(combos), "parameter combination(s) for", sample, "\n")

plot_rows <- list()

for (n in seq_len(nrow(combos))) {
  k <- combos$kernel[n]
  r <- combos$radius[n]

  cat("\n--- [", sample, "] kernel =", k, ", radius =", r,
      "(", n, "of", nrow(combos), ") ---\n")

  decont_obj <- spotclean(slide_obj, candidate_radius = r, kernel = k)

  export_decont(decont_obj,
                file.path(IN_PATH, "spatial"),
                OUT_PATH,
                sprintf("cleaned_feature_bc_matrix_kernel=%s_radius=%d", k, r))

  cleaned_plot <- visualizeHeatmap(
    decont_obj, 'INS',
    title = sprintf('%s Cleaned INS (kernel=%s, radius=%d)', sample, k, r)
  )

  # One row = the shared input panels plus this combination's cleaned panel,
  # under a header naming the parameters.
  row_header <- ggdraw() +
    draw_label(sprintf("kernel = %s   |   radius = %d", k, r),
               fontface = 'bold', size = 22)
  row_panels <- plot_grid(plotlist = c(base_plots, list(cleaned_plot)), nrow = 1)

  plot_rows[[n]] <- plot_grid(row_header, row_panels,
                              ncol = 1, rel_heights = c(0.09, 1))

  # The decontaminated matrix is large; drop it before the next iteration.
  rm(decont_obj, cleaned_plot)
  invisible(gc(verbose = FALSE))
}

# ---- One stacked figure per sample, every combination in a single file ------
stacked <- plot_grid(plotlist = plot_rows, ncol = 1)

# bg = "white": the cowplot row headers are drawn on a transparent canvas, so
# without this the PNG is saved RGBA and the header strips render black in
# viewers that composite transparency onto dark backgrounds.
ggsave(stacked,
       file = file.path(OUT_PATH, paste0(sample, '_SpotClean_sweep.png')),
       width = 40,
       height = 8.7 * length(plot_rows),
       bg = "white",
       limitsize = FALSE)

cat("\nDone:", sample, "--", nrow(combos), "combination(s) written to", OUT_PATH, "\n")
