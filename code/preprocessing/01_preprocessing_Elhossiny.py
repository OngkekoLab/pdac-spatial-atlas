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
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import squidpy as sq
from scipy import sparse


# =============================================================================
# DATASET-SPECIFIC CONFIGURATION — LAB MEMBERS EDIT THIS SECTION ONLY
# =============================================================================

# ---- Dataset identity ---------------------------------------------------------
DATASET_ID = "Elhossiny"  # TODO: assigned dataset accession/name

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
DEFAULT_INPUT_TYPE = "visium"  # TODO

# For standard Space Ranger Visium directories:
DEFAULT_COUNTS_FILE = "filtered_feature_bc_matrix.h5"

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
    "min_counts",
    "min_genes",
    "max_pct_mt",
    "min_spots_per_gene",
    "notes",
}


# Data recorded per sample as it's processed, consumed once per sample --
# right after that sample finishes -- to build ONE combined "QC report" PNG
# containing every plot for that sample (histograms, spatial scatters, UMAP,
# spatial Leiden clusters) on a single page, instead of one file per plot.
SAMPLE_QC_DATA: dict[str, dict] = {}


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
            "Use one of: visium, h5ad, 10x_h5, 10x_mtx, csv, visium_hd."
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
        warnings.warn(
            f"[{sid}] {fraction_noninteger:.1%} of sampled nonzero values are "
            "non-integers. Verify that the input contains RAW COUNTS before using "
            "the output for cell2location."
        )


def add_qc_metrics(adata: ad.AnnData) -> None:
    adata.var["mt"] = adata.var_names.str.upper().str.startswith(MITO_PREFIX.upper())
    sc.pp.calculate_qc_metrics(
        adata,
        qc_vars=["mt"],
        percent_top=None,
        log1p=False,
        inplace=True,
    )


def record_histogram(values: pd.Series, metric: str, suffix: str, sid: str) -> None:
    """
    Store this metric's values under this sample's entry in SAMPLE_QC_DATA,
    for later inclusion in that sample's single combined report PNG.
    """
    sample_entry = SAMPLE_QC_DATA.setdefault(sid, {})
    sample_entry.setdefault("histograms", {})[(metric, suffix)] = values.dropna().to_numpy()


def _get_scalefactors(adata: ad.AnnData) -> dict | None:
    """
    Pull the scalefactors dict that sq.read.visium() stores under
    adata.uns["spatial"][library_id]["scalefactors"]. Returns None if
    unavailable (e.g. non-Visium input types).
    """
    spatial_uns = adata.uns.get("spatial")
    if not spatial_uns:
        return None
    # sq.read.visium keys this by library_id (== sample_id in load_sample()).
    for _, entry in spatial_uns.items():
        scalefactors = entry.get("scalefactors")
        if scalefactors:
            return scalefactors
    return None


def record_spatial_metric(
    adata: ad.AnnData,
    metric: str,
    sid: str,
    suffix: str,
) -> None:
    """
    Store this metric's spatial coordinates + values (and spot diameter, for
    scale-accurate marker sizing) under this sample's entry in
    SAMPLE_QC_DATA, for later inclusion in that sample's single combined
    report PNG.
    """
    if "spatial" not in adata.obsm:
        return

    coords = np.asarray(adata.obsm["spatial"])
    if coords.ndim != 2 or coords.shape[1] < 2:
        return

    values = np.asarray(adata.obs[metric])

    scalefactors = _get_scalefactors(adata)
    spot_diam_fullres = None
    if scalefactors and "spot_diameter_fullres" in scalefactors:
        spot_diam_fullres = scalefactors["spot_diameter_fullres"]

    sample_entry = SAMPLE_QC_DATA.setdefault(sid, {})
    sample_entry.setdefault("spatial", {})[(metric, suffix)] = (
        coords, values, spot_diam_fullres
    )


def save_qc_plots(adata: ad.AnnData, sid: str, suffix: str) -> None:
    metrics = [
        ("total_counts", "Total counts"),
        ("n_genes_by_counts", "Genes detected"),
        ("pct_counts_mt", "Mitochondrial reads (%)"),
    ]

    for metric, label in metrics:
        if metric not in adata.obs:
            continue

        record_histogram(adata.obs[metric], metric, suffix, sid)
        record_spatial_metric(adata, metric, sid, suffix)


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

    if SPATIAL_GRAPH_MODE == "grid":
        sq.gr.spatial_neighbors_grid(
            adata,
            n_neighs=SPATIAL_N_NEIGHS,
            n_rings=SPATIAL_N_RINGS,
            key_added="spatial",
        )

    elif SPATIAL_GRAPH_MODE == "knn":
        sq.gr.spatial_neighbors_knn(
            adata,
            n_neighs=SPATIAL_N_NEIGHS,
            key_added="spatial",
        )

    else:
        raise ValueError(
            "SPATIAL_GRAPH_MODE must be one of: 'grid', 'knn', 'none'."
        )

    return adata


def record_embedding_data(adata: ad.AnnData, sid: str) -> None:
    """
    Store this sample's exploratory UMAP coordinates and spatial Leiden
    cluster labels under its entry in SAMPLE_QC_DATA, for later inclusion in
    that sample's single combined report PNG.
    """
    sample_entry = SAMPLE_QC_DATA.setdefault(sid, {})

    if "X_umap_qc" in adata.obsm and "leiden_qc" in adata.obs:
        sample_entry["umap"] = (
            np.asarray(adata.obsm["X_umap_qc"]),
            adata.obs["leiden_qc"].astype(str).to_numpy(),
        )

    if "spatial" in adata.obsm and "leiden_qc" in adata.obs:
        sample_entry["spatial_leiden"] = (
            np.asarray(adata.obsm["spatial"]),
            adata.obs["leiden_qc"].astype(str).to_numpy(),
        )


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

    record_embedding_data(adata, sid)
    save_sample_report(sid)

    out_path = OUTPUT_DIR / f"{sid}_processed.h5ad"
    adata.write_h5ad(out_path)

    print(f"[{sid}] Saved: {out_path}")
    return adata, summary


_METRIC_LABELS = {
    "total_counts": "Total counts",
    "n_genes_by_counts": "Genes detected",
    "pct_counts_mt": "Mitochondrial reads (%)",
}


def _spot_marker_size(coords: np.ndarray, spot_diam_fullres: float | None, panel_inches: float) -> float:
    """
    Convert a fullres-pixel spot diameter into a matplotlib marker size
    (points^2) appropriate for a panel of the given size, so spots are drawn
    at a visually accurate size/density rather than an arbitrary fixed dot.
    Falls back to a small fixed size if spot_diam_fullres is unavailable.
    """
    if spot_diam_fullres is None:
        return 6

    x_range = coords[:, 0].max() - coords[:, 0].min()
    y_range = coords[:, 1].max() - coords[:, 1].min()
    data_range = max(x_range, y_range, 1)
    points_per_data_unit = (panel_inches * 72) / data_range
    marker_diam_points = spot_diam_fullres * points_per_data_unit
    return max(1, marker_diam_points ** 2)


def save_sample_report(sid: str) -> None:
    """
    Build ONE combined PNG containing every QC/exploration plot recorded for
    this sample: per-metric histograms and spatial scatters (before AND
    after filtering), plus the exploratory UMAP and spatial-Leiden plots --
    all as subplots on a single page, instead of one file per plot.

    Panel order: for each metric, histogram-before, spatial-before,
    histogram-after, spatial-after; followed by UMAP and spatial Leiden.
    """
    data = SAMPLE_QC_DATA.get(sid)
    if not data:
        return

    panels = []  # list of callables, each drawing into a given Axes

    histograms = data.get("histograms", {})
    spatials = data.get("spatial", {})

    for metric, label in _METRIC_LABELS.items():
        for suffix in ("before_filtering", "after_filtering"):
            if (metric, suffix) in histograms:
                values = histograms[(metric, suffix)]

                def draw_hist(ax, values=values, label=label, suffix=suffix):
                    ax.hist(values, bins=50)
                    ax.set_title(f"{label} ({suffix})", fontsize=9)
                    ax.set_xlabel(label)
                    ax.set_ylabel("Number of spots/bins")

                panels.append(draw_hist)

            if (metric, suffix) in spatials:
                coords, values, spot_diam_fullres = spatials[(metric, suffix)]

                def draw_spatial(ax, coords=coords, values=values,
                                  spot_diam_fullres=spot_diam_fullres,
                                  label=label, suffix=suffix):
                    marker_size = _spot_marker_size(coords, spot_diam_fullres, panel_inches=4)
                    sc_ = ax.scatter(coords[:, 0], coords[:, 1], c=values, s=marker_size)
                    ax.invert_yaxis()
                    ax.set_aspect("equal", adjustable="box")
                    ax.set_title(f"{label} ({suffix}) — spatial", fontsize=9)
                    plt.colorbar(sc_, ax=ax, label=label, shrink=0.8)

                panels.append(draw_spatial)

    if "umap" in data:
        umap_coords, leiden_labels = data["umap"]
        categories = pd.Categorical(leiden_labels)

        def draw_umap(ax, umap_coords=umap_coords, categories=categories):
            sc_ = ax.scatter(umap_coords[:, 0], umap_coords[:, 1], c=categories.codes, s=8, cmap="tab20")
            ax.set_title("QC UMAP (leiden_qc)", fontsize=9)
            ax.set_xlabel("UMAP1")
            ax.set_ylabel("UMAP2")
            plt.colorbar(sc_, ax=ax, label="Leiden QC cluster code", shrink=0.8)

        panels.append(draw_umap)

    if "spatial_leiden" in data:
        coords, leiden_labels = data["spatial_leiden"]
        categories = pd.Categorical(leiden_labels)

        def draw_spatial_leiden(ax, coords=coords, categories=categories):
            marker_size = 6
            sc_ = ax.scatter(coords[:, 0], coords[:, 1], c=categories.codes, s=marker_size, cmap="tab20")
            ax.invert_yaxis()
            ax.set_aspect("equal", adjustable="box")
            ax.set_title("Leiden QC clusters (spatial)", fontsize=9)
            plt.colorbar(sc_, ax=ax, label="Leiden QC cluster code", shrink=0.8)

        panels.append(draw_spatial_leiden)

    if not panels:
        return

    ncols = min(4, len(panels))
    nrows = int(np.ceil(len(panels) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.5 * ncols, 4 * nrows), squeeze=False)
    axes_flat = list(axes.flat)

    for ax, draw in zip(axes_flat, panels):
        draw(ax)

    for ax in axes_flat[len(panels):]:
        ax.axis("off")

    fig.suptitle(f"{sid} — QC report", fontsize=14)
    fig.tight_layout()
    out_path = FIGURE_DIR / f"{sid}_qc_report.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[{sid}] Saved combined QC report: {out_path}")

    # Free memory now that this sample's report has been rendered.
    SAMPLE_QC_DATA.pop(sid, None)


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