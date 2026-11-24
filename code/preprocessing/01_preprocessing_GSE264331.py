"""
01_preprocessing_template.py

Standardized preprocessing template for the PDAC spatial transcriptomics atlas.

PURPOSE
-------
Each lab member should make a COPY of this file for their assigned dataset and
edit ONLY the block labeled "DATASET-SPECIFIC CONFIGURATION" unless a dataset
requires a genuinely different loader.

This script:
1. Reads a sample-level manifest.
2. Loads each sample independently.
3. Preserves raw counts in adata.layers["counts"] for cell2location.
4. Calculates and saves QC metrics BEFORE filtering.
5. Applies explicit, documented QC thresholds.
6. Saves per-sample QC plots and a dataset-level QC summary.
7. Log-normalizes expression for exploratory Scanpy analysis.
8. Computes HVGs, PCA, neighbors, UMAP, and Leiden clusters for QC/exploration.
9. Builds a spatial-neighbor graph when spatial coordinates are available.
10. Saves one processed .h5ad per biological sample.

IMPORTANT
---------
- Do NOT treat a GEO accession as a single sample if the accession contains
  multiple slides/samples.
- Do NOT use per-sample UMAP/Leiden clusters as the final integrated atlas
  clusters. Integration is a later step.
- QC cutoffs are NOT universal. Inspect the QC plots and justify changes.
- Mitochondrial genes are retained here for QC. They can be excluded from the
  cell2location mapping gene set later.
- Visium HD datasets may require dataset-specific loading depending on the
  files supplied by GEO/public repository. A placeholder is provided below.

Suggested environment:
    scanpy
    squidpy
    anndata
    pandas
    numpy
    matplotlib
    scipy
    scikit-misc   # needed for Scanpy seurat_v3 HVG flavor
    leidenalg / igraph (depending on Scanpy environment)

Author: PDAC Spatial Atlas team
"""

from __future__ import annotations

from pathlib import Path
import json
import warnings

import anndata as ad
ad.settings.allow_write_nullable_strings = True

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import squidpy as sq
from scipy import sparse

# --- ADDED 2026-09-22 (SpotClean integration) --------------------------------
# Used by load_h5ad_with_visium_spatial() to read the tissue images, matching
# how squidpy.read.visium loads them (np.asarray(Image.open(path))).
from PIL import Image
# --- END ADDED ---------------------------------------------------------------


# =============================================================================
# DATASET-SPECIFIC CONFIGURATION — LAB MEMBERS EDIT THIS SECTION ONLY
# =============================================================================

# ---- Dataset identity ---------------------------------------------------------
DATASET_ID = "GSE264331"  # TODO: assigned dataset accession/name

# Platform options used by this template:
#   "Visium"
#   "VisiumHD"
#   "Other"
PLATFORM = "Visium"       # TODO

# Manifest for EVERY biological sample/slide in this dataset.
# See sample_manifest_template.csv supplied with this script.
MANIFEST_PATH = Path("metadata/sample_manifest.csv")  # TODO

# Root output folders.
OUTPUT_DIR = Path(f"data/processed/{DATASET_ID}")
FIGURE_DIR = Path(f"figures/qc/{DATASET_ID}")
SUMMARY_DIR = Path("results/qc_summaries")

# ---- Input defaults -----------------------------------------------------------
# These values are used when a manifest row leaves the corresponding column blank.
#
# Supported INPUT_TYPE values:
#   "visium"      : standard Space Ranger Visium directory
#   "h5ad"        : AnnData file
#   "10x_h5"      : 10x HDF5 count matrix (spatial metadata may need custom loading)
#   "10x_mtx"     : 10x MTX directory (spatial metadata may need custom loading)
#   "csv"         : count matrix CSV; orientation controlled below
#   "visium_hd"   : dataset-specific placeholder loader below
# --- ADDED 2026-09-22 (SpotClean integration) --------------------------------
#   "h5ad_visium" : AnnData file that already carries obsm['spatial'] (e.g. the
#                   SpotClean output), plus a Space Ranger sample directory
#                   supplied in the manifest column 'spatial_path' from which
#                   uns['spatial'] (images + scalefactors) and the
#                   in_tissue/array_row/array_col obs columns are attached.
# --- END ADDED ---------------------------------------------------------------
DEFAULT_INPUT_TYPE = "h5ad_visium"  # TODO

# For standard Space Ranger Visium directories:
DEFAULT_COUNTS_FILE = "cleaned_feature_bc_matrix.h5ad"

# For CSV only:
# True  => rows are genes, columns are spots
# False => rows are spots, columns are genes
CSV_GENES_BY_SPOTS = True

# ---- QC thresholds ------------------------------------------------------------
# STARTING VALUES ONLY.
# Inspect each dataset's QC distributions before deciding these are appropriate.
# Per-sample overrides can also be supplied in the manifest.
MIN_COUNTS = 500          # TODO: justify for assigned dataset
MIN_GENES = 250           # TODO: justify for assigned dataset
MAX_PCT_MT = 25.0         # TODO: justify for assigned dataset
MIN_SPOTS_PER_GENE = 10   # TODO: justify for assigned dataset

# If True, the script refuses to process a sample if > MAX_FRACTION_REMOVED of
# spots are removed. This prevents silent over-filtering.
FAIL_ON_EXCESSIVE_FILTERING = True
MAX_FRACTION_REMOVED = 0.50  # TODO if needed

# ---- Normalization / exploratory embedding -----------------------------------
TARGET_SUM = 1e4
N_HVG = 3000
N_PCS = 50
NEIGHBORS_N_PCS = 30
N_NEIGHBORS = 15
LEIDEN_RESOLUTION = 0.5
RANDOM_SEED = 0

# ---- Spatial graph ------------------------------------------------------------
# Current Squidpy provides explicit graph builders.
#
# Recommended starting settings:
#   Standard Visium (hexagonal grid): "grid", SPATIAL_N_NEIGHS = 6
#   Visium HD square bins:            "grid", SPATIAL_N_NEIGHS = 4
#   Irregular coordinates:           "knn",  choose k based on geometry
#   No usable coordinates:           "none"
SPATIAL_GRAPH_MODE = "grid"  # TODO: "grid", "knn", or "none"
SPATIAL_N_NEIGHS = 6         # TODO: 6 classic Visium; often 4 for square-grid HD
SPATIAL_N_RINGS = 1

# ---- Mitochondrial gene naming ------------------------------------------------
# Human gene symbols usually start with "MT-".
MITO_PREFIX = "MT-"

# =============================================================================
# END DATASET-SPECIFIC CONFIGURATION
# =============================================================================


REQUIRED_MANIFEST_COLUMNS = {
    "sample_id",
    "path",
    "disease_stage",
}

OPTIONAL_MANIFEST_COLUMNS = {
    "patient_id",
    "tissue_site",
    "condition",
    "platform",
    "input_type",
    "counts_file",
    # --- ADDED 2026-09-22 (SpotClean integration) ----------------------------
    # Space Ranger sample directory (the one containing spatial/), used only by
    # input_type='h5ad_visium'. Ignored by every other loader.
    "spatial_path",
    # --- END ADDED -----------------------------------------------------------
    "min_counts",
    "min_genes",
    "max_pct_mt",
    "min_spots_per_gene",
    "notes",
}


def ensure_directories() -> None:
    for directory in (OUTPUT_DIR, FIGURE_DIR, SUMMARY_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def load_manifest(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Manifest not found: {path}\n"
            "Create it from sample_manifest_template.csv and set MANIFEST_PATH."
        )

    manifest = pd.read_csv(path)

    missing = REQUIRED_MANIFEST_COLUMNS - set(manifest.columns)
    if missing:
        raise ValueError(
            f"Manifest is missing required columns: {sorted(missing)}"
        )

    if manifest["sample_id"].isna().any():
        raise ValueError("sample_id cannot contain missing values.")

    if manifest["sample_id"].duplicated().any():
        dupes = manifest.loc[
            manifest["sample_id"].duplicated(keep=False), "sample_id"
        ].tolist()
        raise ValueError(f"sample_id values must be unique. Duplicates: {dupes}")

    # Add optional columns if they are absent so downstream code is simpler.
    for col in OPTIONAL_MANIFEST_COLUMNS:
        if col not in manifest.columns:
            manifest[col] = np.nan

    return manifest


def _clean_optional_string(value, default: str | None = None) -> str | None:
    if pd.isna(value) or str(value).strip() == "":
        return default
    return str(value).strip()


def _numeric_override(value, default):
    if pd.isna(value) or str(value).strip() == "":
        return default
    return type(default)(value)


def load_visium_hd_custom(sample_path: Path, row: pd.Series) -> ad.AnnData:
    """
    DATASET-SPECIFIC PLACEHOLDER FOR NATIVE VISIUM HD INPUTS.

    Public Visium HD studies are not always distributed in the same file layout.
    If the repository already provides an .h5ad with expression + coordinates,
    set input_type='h5ad' in the manifest and this function is unnecessary.

    Otherwise, replace this function ONLY for the assigned HD dataset after
    inspecting its released files and documentation.
    """
    raise NotImplementedError(
        f"{row['sample_id']} is marked input_type='visium_hd'. "
        "Implement load_visium_hd_custom() for this dataset, or convert the "
        "released object to .h5ad and set input_type='h5ad'."
    )


# --- ADDED 2026-09-22 (SpotClean integration) --------------------------------
def _read_tissue_positions(spatial_dir: Path) -> pd.DataFrame:
    """
    Read tissue_positions.csv / tissue_positions_list.csv, indexed by barcode.

    Header detection and column naming follow squidpy.read.visium exactly, so
    the resulting obs columns are identical to the input_type='visium' path.

    NOTE on column names: squidpy labels the 5th and 6th columns
    'pxl_col_in_fullres' and 'pxl_row_in_fullres' respectively, which is the
    reverse of the 10x spec. We keep squidpy's naming for consistency; only
    in_tissue/array_row/array_col are used downstream.
    """
    tissue_positions_file = (
        spatial_dir / "tissue_positions.csv"
        if (spatial_dir / "tissue_positions.csv").exists()
        else spatial_dir / "tissue_positions_list.csv"
    )
    if not tissue_positions_file.exists():
        raise FileNotFoundError(
            f"No tissue_positions.csv or tissue_positions_list.csv in {spatial_dir}"
        )

    with open(tissue_positions_file) as fh:
        first_cell = fh.readline().split(",")[0].strip()
    has_header = first_cell.lower() == "barcode"

    coords = pd.read_csv(
        tissue_positions_file,
        header=0 if has_header else None,
        index_col=0,
    )
    coords.columns = [
        "in_tissue",
        "array_row",
        "array_col",
        "pxl_col_in_fullres",
        "pxl_row_in_fullres",
    ]
    return coords


def load_h5ad_with_visium_spatial(
    h5ad_path: Path, spatial_path: Path, library_id: str
) -> ad.AnnData:
    """
    Load an .h5ad that already carries obsm['spatial'] and attach the Visium
    image data that squidpy.read.visium would otherwise have provided.

    Written for the SpotClean output (data/clean/<sample>/kernel=*/radius=*/
    cleaned_feature_bc_matrix.h5ad), which contains decontaminated counts and
    full-resolution spot coordinates but no images or scalefactors.

    Produces the same structure as input_type='visium':
        uns['spatial'][library_id]['images']['hires'|'lowres']
        uns['spatial'][library_id]['scalefactors']
        uns['spatial'][library_id]['metadata']
        obs['in_tissue'], obs['array_row'], obs['array_col']

    obsm['spatial'] is NOT overwritten -- the SpotClean exporter already writes
    it in the same (x, y) order squidpy uses -- but it is cross-checked against
    tissue_positions.csv, because a mismatch would silently misalign every spot
    against the tissue image.
    """
    # MODIFIED 2026-09-22: check before handing the path to h5py, which reports
    # a directory as "[Errno 13] Permission denied" on Windows.
    h5ad_path = Path(h5ad_path)
    if not h5ad_path.is_file():
        raise FileNotFoundError(
            f"Not a file: {h5ad_path}"
            + (" (this is a directory -- point 'path' at the .h5ad inside it)"
               if h5ad_path.is_dir() else "")
        )

    adata = sc.read_h5ad(h5ad_path)

    if "spatial" not in adata.obsm:
        raise ValueError(
            f"{h5ad_path} has no obsm['spatial']. input_type='h5ad_visium' "
            "requires coordinates in the file; use input_type='visium' to read "
            "a Space Ranger directory instead."
        )

    spatial_dir = Path(spatial_path) / "spatial"
    if not spatial_dir.is_dir():
        raise FileNotFoundError(
            f"Expected a 'spatial' subdirectory in {spatial_path} "
            "(spatial_path should be the Space Ranger sample directory)."
        )

    # ---- uns['spatial'] : images, scalefactors, metadata --------------------
    adata.uns.setdefault("spatial", {})
    adata.uns["spatial"][library_id] = {"metadata": {}}

    adata.uns["spatial"][library_id]["images"] = {
        res: np.asarray(Image.open(spatial_dir / f"tissue_{res}_image.png"))
        for res in ["hires", "lowres"]
    }

    scalefactors_file = spatial_dir / "scalefactors_json.json"
    if not scalefactors_file.exists():
        raise FileNotFoundError(f"Missing {scalefactors_file}")
    adata.uns["spatial"][library_id]["scalefactors"] = json.loads(
        scalefactors_file.read_bytes()
    )

    # ---- obs : in_tissue / array_row / array_col ----------------------------
    coords = _read_tissue_positions(spatial_dir)
    coords.set_index(coords.index.astype(adata.obs.index.dtype), inplace=True)

    missing = adata.obs_names.difference(coords.index)
    if len(missing):
        raise ValueError(
            f"{len(missing)} barcode(s) in {h5ad_path.name} are absent from "
            f"{spatial_dir.name}/tissue_positions.csv (e.g. {list(missing[:3])}). "
            "The .h5ad and the spatial directory are probably from different samples."
        )

    # Cross-check the stored coordinates against the slide file before trusting
    # them against the image. squidpy orders obsm['spatial'] as
    # (pxl_row_in_fullres, pxl_col_in_fullres) under ITS column naming, which
    # resolves to (file column 6, file column 5).
    expected_xy = coords.loc[
        adata.obs_names, ["pxl_row_in_fullres", "pxl_col_in_fullres"]
    ].to_numpy()
    if not np.allclose(np.asarray(adata.obsm["spatial"]), expected_xy, atol=1.0):
        warnings.warn(
            f"[{library_id}] obsm['spatial'] does not match tissue_positions.csv. "
            "Spots will not align with the tissue image. Check the coordinate "
            "convention used when the .h5ad was written.",
            stacklevel=2,
        )

    for col in ["in_tissue", "array_row", "array_col"]:
        adata.obs[col] = coords.loc[adata.obs_names, col].to_numpy()

    # ---- layers['counts'] : the true raw integer counts ---------------------
    attach_raw_counts_layer(adata, Path(spatial_path), library_id)

    return adata


def attach_raw_counts_layer(
    adata: ad.AnnData, spatial_path: Path, library_id: str
) -> None:
    """
    Attach the original integer UMI counts as layers['counts'].

    adata.X holds SpotClean's decontaminated expression, which is on the count
    scale but continuous. cell2location models counts with a negative binomial
    likelihood that assumes INTEGER counts, and scanpy's 'seurat_v3' HVG flavor
    likewise expects raw counts, so the unmodified matrix is carried alongside.

    Alignment notes:
      - Barcodes: the SpotClean output is restricted to in_tissue spots, which
        is exactly what filtered_feature_bc_matrix.h5 contains.
      - Genes: SpotClean drops low-expression genes (createSlide gene_cutoff),
        so the cleaned gene set is a subset of the raw one.
      - Duplicate gene symbols are uniquified with R's make.unique convention
        ('GENE.1') by the R exporter, whereas scanpy defaults to 'GENE-1'.
        join='.' is therefore required or a handful of genes fail to match.
    """
    counts_h5 = spatial_path / "filtered_feature_bc_matrix.h5"
    if not counts_h5.is_file():
        counts_h5 = spatial_path / "raw_feature_bc_matrix.h5"
    if not counts_h5.is_file():
        raise FileNotFoundError(
            f"[{library_id}] No filtered_feature_bc_matrix.h5 or "
            f"raw_feature_bc_matrix.h5 in {spatial_path}; cannot attach raw "
            "counts for cell2location."
        )

    raw = sc.read_10x_h5(counts_h5)
    raw.var_names_make_unique(join=".")  # match the R exporter's make.unique

    missing_obs = adata.obs_names.difference(raw.obs_names)
    if len(missing_obs):
        raise ValueError(
            f"[{library_id}] {len(missing_obs)} barcode(s) from the cleaned "
            f".h5ad are absent from {counts_h5.name}."
        )

    gene_idx = raw.var_names.get_indexer(adata.var_names)
    if (gene_idx == -1).any():
        unmatched = adata.var_names[gene_idx == -1]
        raise ValueError(
            f"[{library_id}] {len(unmatched)} gene(s) from the cleaned .h5ad "
            f"are absent from {counts_h5.name} (e.g. {list(unmatched[:3])}). "
            "The .h5ad and the counts file may be from different references."
        )

    aligned = raw[adata.obs_names, :][:, gene_idx]
    counts = aligned.X

    values = counts.data if sparse.issparse(counts) else np.asarray(counts).ravel()
    if values.size and not np.allclose(values, np.round(values)):
        warnings.warn(
            f"[{library_id}] {counts_h5.name} does not contain integer counts; "
            "layers['counts'] will not be raw UMI counts.",
            stacklevel=2,
        )

    adata.layers["counts"] = counts.copy()
# --- END ADDED ---------------------------------------------------------------


def load_csv_counts(sample_path: Path) -> ad.AnnData:
    matrix = pd.read_csv(sample_path, index_col=0)

    if CSV_GENES_BY_SPOTS:
        # AnnData expects observations x variables = spots x genes.
        matrix = matrix.T

    return ad.AnnData(
        X=sparse.csr_matrix(matrix.to_numpy()),
        obs=pd.DataFrame(index=matrix.index.astype(str)),
        var=pd.DataFrame(index=matrix.columns.astype(str)),
    )


def load_sample(row: pd.Series) -> ad.AnnData:
    sid = str(row["sample_id"])
    sample_path = Path(str(row["path"]))

    input_type = _clean_optional_string(
        row.get("input_type"), DEFAULT_INPUT_TYPE
    ).lower()

    counts_file = _clean_optional_string(
        row.get("counts_file"), DEFAULT_COUNTS_FILE
    )

    print(f"\n[{sid}] Loading input_type={input_type} from {sample_path}")

    if input_type == "visium":
        if not sample_path.exists():
            raise FileNotFoundError(f"[{sid}] Path not found: {sample_path}")
        adata = sq.read.visium(
            sample_path,
            counts_file=counts_file,
            library_id=sid,
            load_images=True,
        )

    elif input_type == "h5ad":
        if not sample_path.exists():
            raise FileNotFoundError(f"[{sid}] File not found: {sample_path}")
        adata = sc.read_h5ad(sample_path)

    # --- ADDED 2026-09-22 (SpotClean integration) ------------------------
    elif input_type == "h5ad_visium":
        if not sample_path.exists():
            raise FileNotFoundError(f"[{sid}] File not found: {sample_path}")

        # MODIFIED 2026-09-22: accept either a direct path to the .h5ad, or a
        # directory plus 'counts_file' (the same split the 'visium' branch uses).
        # Without this, a directory in 'path' reaches h5py, which on Windows
        # reports the confusing "[Errno 13] Permission denied" rather than
        # "is a directory".
        if sample_path.is_dir():
            sample_path = sample_path / counts_file
            if not sample_path.is_file():
                raise FileNotFoundError(
                    f"[{sid}] '{sample_path.parent}' is a directory and does not "
                    f"contain '{counts_file}'. Either point 'path' straight at "
                    "the .h5ad, or set 'counts_file' to its filename."
                )

        spatial_path = _clean_optional_string(row.get("spatial_path"), None)
        if spatial_path is None:
            raise ValueError(
                f"[{sid}] input_type='h5ad_visium' requires a 'spatial_path' "
                "column in the manifest pointing at the Space Ranger sample "
                "directory (the one containing spatial/)."
            )

        adata = load_h5ad_with_visium_spatial(
            sample_path, Path(spatial_path), library_id=sid
        )
    # --- END ADDED -------------------------------------------------------

    elif input_type == "10x_h5":
        if not sample_path.exists():
            raise FileNotFoundError(f"[{sid}] File not found: {sample_path}")
        adata = sc.read_10x_h5(sample_path)

    elif input_type == "10x_mtx":
        if not sample_path.exists():
            raise FileNotFoundError(f"[{sid}] Directory not found: {sample_path}")
        adata = sc.read_10x_mtx(sample_path, var_names="gene_symbols")

    elif input_type == "csv":
        if not sample_path.exists():
            raise FileNotFoundError(f"[{sid}] File not found: {sample_path}")
        adata = load_csv_counts(sample_path)

    elif input_type == "visium_hd":
        adata = load_visium_hd_custom(sample_path, row)

    else:
        raise ValueError(
            f"[{sid}] Unsupported input_type='{input_type}'. "
            # MODIFIED 2026-09-22 (SpotClean integration): added h5ad_visium
            "Use one of: visium, h5ad, h5ad_visium, 10x_h5, 10x_mtx, csv, visium_hd."
        )

    if adata.n_obs == 0 or adata.n_vars == 0:
        raise ValueError(f"[{sid}] Loaded an empty AnnData object.")

    # Preserve identifiers BEFORE making gene names unique.
    adata.var["gene_symbol_original"] = adata.var_names.astype(str)

    if "gene_ids" in adata.var.columns:
        adata.var["ensembl_id"] = adata.var["gene_ids"].astype(str)
    elif "gene_id" in adata.var.columns:
        adata.var["ensembl_id"] = adata.var["gene_id"].astype(str)
    else:
        adata.var["ensembl_id"] = np.nan

    adata.var_names_make_unique()

    # Sample-level metadata.
    adata.obs["dataset_id"] = DATASET_ID
    adata.obs["sample_id"] = sid
    adata.obs["disease_stage"] = str(row["disease_stage"])

    for col in ("patient_id", "tissue_site", "condition", "notes"):
        value = _clean_optional_string(row.get(col), None)
        if value is not None:
            adata.obs[col] = value

    row_platform = _clean_optional_string(row.get("platform"), PLATFORM)
    adata.obs["platform"] = row_platform

    # Make observation names globally unique across the atlas.
    adata.obs_names = [f"{sid}__{barcode}" for barcode in adata.obs_names.astype(str)]

    print(f"[{sid}] Loaded {adata.n_obs:,} spots/bins × {adata.n_vars:,} genes")
    return adata


def ensure_count_like_matrix(adata: ad.AnnData, sid: str) -> None:
    """
    Warn if input does not look like non-negative raw counts.
    This is important because cell2location requires raw counts.
    """
    X = adata.X

    if sparse.issparse(X):
        values = X.data
    else:
        values = np.asarray(X).ravel()

    if values.size == 0:
        return

    if np.nanmin(values) < 0:
        raise ValueError(
            f"[{sid}] Expression matrix contains negative values. "
            "This does not look like a raw count matrix."
        )

    # Sample up to 100,000 nonzero values for an integer-likeness check.
    if values.size > 100_000:
        rng = np.random.default_rng(RANDOM_SEED)
        idx = rng.choice(values.size, size=100_000, replace=False)
        check = values[idx]
    else:
        check = values

    fraction_noninteger = np.mean(~np.isclose(check, np.round(check), atol=1e-6))
    if fraction_noninteger > 0.01:
        # MODIFIED 2026-09-23: a non-integer X is expected and harmless when a
        # separate raw-count layer is present (the SpotClean path), so only
        # raise the cell2location alarm when no such layer exists.
        if "counts" in adata.layers:
            print(
                f"[{sid}] X is {fraction_noninteger:.1%} non-integer "
                "(expected for decontaminated output); raw integer counts are "
                "in layers['counts']."
            )
        else:
            warnings.warn(
                f"[{sid}] {fraction_noninteger:.1%} of sampled nonzero values are "
                "non-integers. Verify that the input contains RAW COUNTS before using "
                "the output for cell2location."
            )


def add_qc_metrics(adata: ad.AnnData) -> None:
    # MODIFIED 2026-09-22: normalize the mitochondrial mask to a plain numpy
    # bool array. When var_names carries pandas StringDtype -- which is how
    # anndata <=0.11 / pandas 2.x read back the var index of an .h5ad written by
    # the R exporter -- .str.startswith() returns a nullable BooleanArray, and
    # sc.pp.calculate_qc_metrics() calls .nonzero() on it, which only numpy
    # arrays have ("'BooleanArray' object has no attribute 'nonzero'").
    mt_mask = adata.var_names.str.upper().str.startswith(MITO_PREFIX.upper())
    adata.var["mt"] = np.asarray(
        pd.array(mt_mask, dtype="boolean").fillna(False), dtype=bool
    )
    sc.pp.calculate_qc_metrics(
        adata,
        qc_vars=["mt"],
        percent_top=None,
        log1p=False,
        inplace=True,
    )


def save_histogram(values: pd.Series, title: str, xlabel: str, out_path: Path) -> None:
    fig = plt.figure(figsize=(6, 4))
    plt.hist(values.dropna().to_numpy(), bins=50)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("Number of spots/bins")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_spatial_metric(
    adata: ad.AnnData,
    metric: str,
    sid: str,
    suffix: str,
) -> None:
    """
    Generic coordinate-based spatial QC plot.
    This does not require a histology image and therefore works across more
    public-data formats.
    """
    if "spatial" not in adata.obsm:
        return

    coords = np.asarray(adata.obsm["spatial"])
    if coords.ndim != 2 or coords.shape[1] < 2:
        return

    values = np.asarray(adata.obs[metric])

    fig = plt.figure(figsize=(6, 6))
    scatter = plt.scatter(
        coords[:, 0],
        coords[:, 1],
        c=values,
        s=6,
    )
    plt.gca().invert_yaxis()
    plt.gca().set_aspect("equal", adjustable="box")
    plt.title(f"{sid} — {metric} ({suffix})")
    plt.xlabel("spatial x")
    plt.ylabel("spatial y")
    plt.colorbar(scatter, label=metric)
    plt.tight_layout()
    fig.savefig(FIGURE_DIR / f"{sid}_{metric}_{suffix}.png", dpi=150)
    plt.close(fig)


def save_qc_plots(adata: ad.AnnData, sid: str, suffix: str) -> None:
    metrics = [
        ("total_counts", "Total counts"),
        ("n_genes_by_counts", "Genes detected"),
        ("pct_counts_mt", "Mitochondrial reads (%)"),
    ]

    for metric, label in metrics:
        if metric not in adata.obs:
            continue

        save_histogram(
            adata.obs[metric],
            title=f"{sid} — {label} ({suffix})",
            xlabel=label,
            out_path=FIGURE_DIR / f"{sid}_{metric}_{suffix}_hist.png",
        )
        save_spatial_metric(adata, metric, sid, suffix)


def get_sample_thresholds(row: pd.Series) -> dict:
    return {
        "min_counts": _numeric_override(row.get("min_counts"), MIN_COUNTS),
        "min_genes": _numeric_override(row.get("min_genes"), MIN_GENES),
        "max_pct_mt": _numeric_override(row.get("max_pct_mt"), MAX_PCT_MT),
        "min_spots_per_gene": _numeric_override(
            row.get("min_spots_per_gene"), MIN_SPOTS_PER_GENE
        ),
    }


def run_qc(
    adata: ad.AnnData,
    row: pd.Series,
) -> tuple[ad.AnnData, dict]:
    sid = str(row["sample_id"])
    thresholds = get_sample_thresholds(row)

    add_qc_metrics(adata)
    save_qc_plots(adata, sid, suffix="before_filtering")

    n_spots_before = adata.n_obs
    n_genes_before = adata.n_vars

    # Save spot-level QC with explicit pass/fail reasons BEFORE filtering.
    qc_table = adata.obs[
        ["total_counts", "n_genes_by_counts", "pct_counts_mt"]
    ].copy()

    qc_table["pass_min_counts"] = (
        qc_table["total_counts"] >= thresholds["min_counts"]
    )
    qc_table["pass_min_genes"] = (
        qc_table["n_genes_by_counts"] >= thresholds["min_genes"]
    )
    qc_table["pass_max_pct_mt"] = (
        qc_table["pct_counts_mt"] < thresholds["max_pct_mt"]
    )
    qc_table["pass_all_qc"] = qc_table[
        ["pass_min_counts", "pass_min_genes", "pass_max_pct_mt"]
    ].all(axis=1)

    qc_table.to_csv(FIGURE_DIR / f"{sid}_spot_level_qc.csv")

    keep = qc_table["pass_all_qc"].to_numpy()
    adata = adata[keep].copy()

    if adata.n_obs == 0:
        raise ValueError(
            f"[{sid}] No spots/bins remain after QC. "
            "Inspect thresholds and the raw data."
        )

    # Filter genes AFTER spot filtering.
    sc.pp.filter_genes(
        adata,
        min_cells=thresholds["min_spots_per_gene"],
    )

    # Recompute metrics on retained data.
    add_qc_metrics(adata)
    save_qc_plots(adata, sid, suffix="after_filtering")

    fraction_removed = 1.0 - (adata.n_obs / n_spots_before)

    summary = {
        "dataset_id": DATASET_ID,
        "sample_id": sid,
        "patient_id": _clean_optional_string(row.get("patient_id"), ""),
        "disease_stage": str(row["disease_stage"]),
        "tissue_site": _clean_optional_string(row.get("tissue_site"), ""),
        "platform": _clean_optional_string(row.get("platform"), PLATFORM),
        "input_type": _clean_optional_string(
            row.get("input_type"), DEFAULT_INPUT_TYPE
        ),
        "spots_before": n_spots_before,
        "spots_after": adata.n_obs,
        "fraction_spots_removed": fraction_removed,
        "genes_before": n_genes_before,
        "genes_after": adata.n_vars,
        "median_counts_after": float(np.median(adata.obs["total_counts"])),
        "median_genes_after": float(np.median(adata.obs["n_genes_by_counts"])),
        "median_pct_mt_after": float(np.median(adata.obs["pct_counts_mt"])),
        **thresholds,
    }

    print(
        f"[{sid}] QC: {n_spots_before:,} -> {adata.n_obs:,} spots/bins "
        f"({fraction_removed:.1%} removed); "
        f"{n_genes_before:,} -> {adata.n_vars:,} genes"
    )

    if (
        FAIL_ON_EXCESSIVE_FILTERING
        and fraction_removed > MAX_FRACTION_REMOVED
    ):
        raise RuntimeError(
            f"[{sid}] QC removed {fraction_removed:.1%} of spots/bins, which "
            f"exceeds MAX_FRACTION_REMOVED={MAX_FRACTION_REMOVED:.0%}. "
            "Inspect the QC plots and justify dataset-specific thresholds before "
            "continuing."
        )

    return adata, summary


def normalize_and_embed(adata: ad.AnnData, sid: str) -> ad.AnnData:
    """
    Preserve raw counts, then produce log-normalized expression plus a
    per-sample exploratory embedding.

    NOTE: The final atlas integration/clustering should be done later across
    samples/datasets. This UMAP/Leiden result is mainly for QC and exploration.
    """

    # Preserve RAW COUNTS for cell2location BEFORE any normalization.
    # MODIFIED 2026-09-23: do not clobber an existing 'counts' layer. On the
    # h5ad_visium path, X holds SpotClean's decontaminated (non-integer) values
    # and attach_raw_counts_layer() has already put the true integer UMI counts
    # here; copying X over them would silently hand cell2location and the
    # seurat_v3 HVG flavor a non-count matrix. Every other input type has raw
    # counts in X and no pre-existing layer, so the original behaviour stands.
    if "counts" not in adata.layers:
        adata.layers["counts"] = adata.X.copy()

    sc.pp.normalize_total(adata, target_sum=TARGET_SUM)
    sc.pp.log1p(adata)

    # HVGs are for PCA/UMAP; they are NOT automatically the cell2location gene set.
    sc.pp.highly_variable_genes(
        adata,
        n_top_genes=min(N_HVG, adata.n_vars),
        flavor="seurat_v3",
        layer="counts",
        subset=False,
    )

    n_hvg = int(adata.var["highly_variable"].sum())
    if n_hvg < 50:
        raise ValueError(f"[{sid}] Only {n_hvg} HVGs identified; inspect the data.")

    adata_hvg = adata[:, adata.var["highly_variable"]].copy()

    sc.pp.scale(adata_hvg, max_value=10)

    n_comps = min(N_PCS, adata_hvg.n_obs - 1, adata_hvg.n_vars - 1)
    if n_comps < 2:
        raise ValueError(f"[{sid}] Too few observations/features for PCA.")

    sc.tl.pca(
        adata_hvg,
        n_comps=n_comps,
        random_state=RANDOM_SEED,
    )

    n_pcs_for_neighbors = min(NEIGHBORS_N_PCS, n_comps)

    sc.pp.neighbors(
        adata_hvg,
        n_neighbors=min(N_NEIGHBORS, max(2, adata_hvg.n_obs - 1)),
        n_pcs=n_pcs_for_neighbors,
        random_state=RANDOM_SEED,
    )

    sc.tl.umap(adata_hvg, random_state=RANDOM_SEED)
    sc.tl.leiden(
        adata_hvg,
        resolution=LEIDEN_RESOLUTION,
        key_added="leiden_qc",
        random_state=RANDOM_SEED,
    )

    # Transfer only the exploratory coordinates/labels back to the full-gene object.
    adata.obsm["X_pca_qc"] = adata_hvg.obsm["X_pca"].copy()
    adata.obsm["X_umap_qc"] = adata_hvg.obsm["X_umap"].copy()
    adata.obs["leiden_qc"] = adata_hvg.obs["leiden_qc"].astype(str).values

    return adata


def build_spatial_graph(adata: ad.AnnData, sid: str) -> ad.AnnData:
    if SPATIAL_GRAPH_MODE == "none":
        print(f"[{sid}] Spatial graph skipped by configuration.")
        return adata

    if "spatial" not in adata.obsm:
        warnings.warn(
            f"[{sid}] No adata.obsm['spatial'] coordinates found. "
            "Skipping spatial-neighbor graph."
        )
        return adata

    # --- MODIFIED 2026-09-22 (squidpy version compatibility) -----------------
    # sq.gr.spatial_neighbors_grid / _knn only exist from squidpy ~1.7 onward.
    # Older installs (e.g. the 'cell2loc' env, squidpy 1.6.5) only have
    # sq.gr.spatial_neighbors(coord_type=...), which conversely is deprecated in
    # 1.8.x and scheduled for removal in 1.9.0. Prefer the new API, fall back to
    # the old one. Verified to produce identical graphs in both directions:
    #   grid: spatial_neighbors_grid(n_neighs, n_rings)
    #         == spatial_neighbors(coord_type="grid", n_neighs, n_rings)
    #   knn:  spatial_neighbors_knn(n_neighs)
    #         == spatial_neighbors(coord_type="generic", n_neighs)
    if SPATIAL_GRAPH_MODE == "grid":
        if hasattr(sq.gr, "spatial_neighbors_grid"):
            sq.gr.spatial_neighbors_grid(
                adata,
                n_neighs=SPATIAL_N_NEIGHS,
                n_rings=SPATIAL_N_RINGS,
                key_added="spatial",
            )
        else:
            sq.gr.spatial_neighbors(
                adata,
                coord_type="grid",
                n_neighs=SPATIAL_N_NEIGHS,
                n_rings=SPATIAL_N_RINGS,
                key_added="spatial",
            )

    elif SPATIAL_GRAPH_MODE == "knn":
        if hasattr(sq.gr, "spatial_neighbors_knn"):
            sq.gr.spatial_neighbors_knn(
                adata,
                n_neighs=SPATIAL_N_NEIGHS,
                key_added="spatial",
            )
        else:
            sq.gr.spatial_neighbors(
                adata,
                coord_type="generic",
                n_neighs=SPATIAL_N_NEIGHS,
                key_added="spatial",
            )
    # --- END MODIFIED --------------------------------------------------------

    else:
        raise ValueError(
            "SPATIAL_GRAPH_MODE must be one of: 'grid', 'knn', 'none'."
        )

    return adata


def save_embedding_plots(adata: ad.AnnData, sid: str) -> None:
    if "X_umap_qc" in adata.obsm:
        # Scanpy expects the conventional key "X_umap" for sc.pl.umap.
        tmp = ad.AnnData(
            X=np.zeros((adata.n_obs, 1)),
            obs=adata.obs[["leiden_qc"]].copy(),
        )
        tmp.obsm["X_umap"] = adata.obsm["X_umap_qc"].copy()

        sc.pl.umap(
            tmp,
            color="leiden_qc",
            show=False,
            title=f"{sid} — per-sample QC UMAP",
        )
        plt.savefig(
            FIGURE_DIR / f"{sid}_umap_qc.png",
            dpi=150,
            bbox_inches="tight",
        )
        plt.close()

    if "spatial" in adata.obsm and "leiden_qc" in adata.obs:
        coords = np.asarray(adata.obsm["spatial"])
        categories = pd.Categorical(adata.obs["leiden_qc"])
        numeric = categories.codes

        fig = plt.figure(figsize=(6, 6))
        scatter = plt.scatter(
            coords[:, 0],
            coords[:, 1],
            c=numeric,
            s=6,
        )
        plt.gca().invert_yaxis()
        plt.gca().set_aspect("equal", adjustable="box")
        plt.title(f"{sid} — Leiden QC clusters in spatial coordinates")
        plt.xlabel("spatial x")
        plt.ylabel("spatial y")
        cbar = plt.colorbar(scatter)
        cbar.set_label("Leiden QC cluster code")
        plt.tight_layout()
        fig.savefig(
            FIGURE_DIR / f"{sid}_spatial_leiden_qc.png",
            dpi=150,
        )
        plt.close(fig)


def attach_reproducibility_metadata(
    adata: ad.AnnData,
    row: pd.Series,
    thresholds: dict,
) -> None:
    """
    Save the key preprocessing choices inside each AnnData object.
    """
    adata.uns["preprocessing_config"] = {
        "dataset_id": DATASET_ID,
        "sample_id": str(row["sample_id"]),
        "platform": _clean_optional_string(row.get("platform"), PLATFORM),
        "input_type": _clean_optional_string(
            row.get("input_type"), DEFAULT_INPUT_TYPE
        ),
        "target_sum": TARGET_SUM,
        "n_hvg": N_HVG,
        "n_pcs": N_PCS,
        "neighbors_n_pcs": NEIGHBORS_N_PCS,
        "n_neighbors": N_NEIGHBORS,
        "leiden_resolution": LEIDEN_RESOLUTION,
        "spatial_graph_mode": SPATIAL_GRAPH_MODE,
        "spatial_n_neighbors": SPATIAL_N_NEIGHS,
        "spatial_n_rings": SPATIAL_N_RINGS,
        "qc_thresholds": thresholds,
        "counts_layer": "counts",
    }


def process_one_sample(row: pd.Series) -> tuple[ad.AnnData, dict]:
    sid = str(row["sample_id"])

    adata = load_sample(row)
    ensure_count_like_matrix(adata, sid)

    adata, summary = run_qc(adata, row)

    # Capture thresholds used in the object itself.
    thresholds = get_sample_thresholds(row)

    adata = normalize_and_embed(adata, sid)
    adata = build_spatial_graph(adata, sid)
    attach_reproducibility_metadata(adata, row, thresholds)

    save_embedding_plots(adata, sid)

    out_path = OUTPUT_DIR / f"{sid}_processed.h5ad"
    adata.write_h5ad(out_path)

    print(f"[{sid}] Saved: {out_path}")
    return adata, summary


def main() -> None:
    ensure_directories()
    manifest = load_manifest(MANIFEST_PATH)

    print("=" * 72)
    print(f"PDAC Spatial Atlas preprocessing")
    print(f"Dataset: {DATASET_ID}")
    print(f"Samples in manifest: {len(manifest)}")
    print("=" * 72)

    summaries = []
    failures = []

    for _, row in manifest.iterrows():
        sid = str(row["sample_id"])

        try:
            _, summary = process_one_sample(row)
            summaries.append(summary)

        except Exception as exc:
            failures.append(
                {
                    "dataset_id": DATASET_ID,
                    "sample_id": sid,
                    "error": repr(exc),
                }
            )
            print(f"\n[{sid}] FAILED: {exc}\n")

    if summaries:
        summary_df = pd.DataFrame(summaries)
        summary_path = SUMMARY_DIR / f"{DATASET_ID}_qc_summary.csv"
        summary_df.to_csv(summary_path, index=False)
        print(f"\nQC summary saved: {summary_path}")

    if failures:
        failure_df = pd.DataFrame(failures)
        failure_path = SUMMARY_DIR / f"{DATASET_ID}_failed_samples.csv"
        failure_df.to_csv(failure_path, index=False)
        print(f"Failure log saved: {failure_path}")

    print("\n" + "=" * 72)
    print(
        f"Finished dataset {DATASET_ID}: "
        f"{len(summaries)} succeeded, {len(failures)} failed."
    )
    print("=" * 72)

    if failures:
        raise RuntimeError(
            "One or more samples failed. Review the failure log before "
            "considering this dataset preprocessing complete."
        )


if __name__ == "__main__":
    main()
