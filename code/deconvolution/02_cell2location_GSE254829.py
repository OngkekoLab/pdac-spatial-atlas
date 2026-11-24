#!/usr/bin/env python3

"""
PDAC Spatial Transcriptomics Atlas
Cell2location Deconvolution Template

INPUT
-----
Processed .h5ad files produced by the shared preprocessing workflow.

Each processed object MUST contain raw counts in:
    adata.layers["counts"]

REFERENCE
---------
Frozen PDAC Reference v1 signature matrix.

OUTPUTS
-------
For every sample:

results/cell2location/<sample_id>/

    <sample_id>_cell2location.h5ad
    <sample_id>_abundance_mean.csv
    <sample_id>_abundance_q05.csv
    <sample_id>_abundance_q95.csv
    <sample_id>_deconvolution_summary.csv
    <sample_id>_mapping_genes.txt

    model/
    figures/

The script also creates a dataset-level summary and failure log.

IMPORTANT
---------
Do NOT substitute normalized/log-transformed data for raw counts.

Do NOT use preprocessing HVGs as the cell2location gene set.

The mapping genes are selected by intersecting the spatial dataset with
the frozen PDAC Reference v1 signature genes.
"""

from pathlib import Path
import json
import warnings

import anndata as ad
import cell2location
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
import scvi


# =============================================================================
# DATASET-SPECIFIC CONFIGURATION — LAB MEMBERS EDIT THIS SECTION ONLY
# =============================================================================

DATASET_ID = "GSE254829"

# One row per biological spatial sample/slide.
CONFIG_PATH = Path("metadata/deconvolution_config.csv")

# CHANGE THIS PATH to wherever the shared frozen reference is stored
# on the computer/HPC where you are running cell2location.
REFERENCE_SIGNATURES = Path(
    "/expanse/lustre/scratch/rchhabra1/temp_project/PancSpatial/PDAC_lab_handoff/03_REFERENCE/PDAC_reference_v1/PDAC_reference_v1_signatures.csv"
)

OUTPUT_ROOT = Path("results/cell2location")

# Raw counts generated/preserved by the preprocessing workflow.
COUNTS_LAYER = "counts"

# Minimum number of shared non-mitochondrial genes required.
# Do not change without documenting why.
MIN_SHARED_GENES = 3000

# Posterior sampling settings.
POSTERIOR_SAMPLES = 1000
POSTERIOR_BATCH_SIZE = 2500

SEED = 42

# "auto" will use an available accelerator when supported.
# Use "cpu" if your system does not have an authorized GPU.
ACCELERATOR = "cpu"
DEVICE = 1

# Prevent accidental overwriting of finished samples.
OVERWRITE = False

# =============================================================================
# END DATASET-SPECIFIC CONFIGURATION
# =============================================================================


REQUIRED_CONFIG_COLUMNS = {
    "sample_id",
    "processed_h5ad",
    "platform",
    "n_cells_per_location",
    "detection_alpha",
    "max_epochs",
}


def load_signatures(path):
    """Load and validate frozen PDAC Reference v1 signatures."""

    if not path.exists():
        raise FileNotFoundError(
            f"Reference signature file not found: {path}"
        )

    sig = pd.read_csv(path, index_col=0)

    # Remove cell2location's internal prefix from the exported reference.
    prefix = "means_per_cluster_mu_fg_"

    sig.columns = [
        c[len(prefix):] if c.startswith(prefix) else c
        for c in sig.columns
    ]

    if sig.index.has_duplicates:
        duplicates = (
            sig.index[sig.index.duplicated()]
            .unique()
            .tolist()[:10]
        )

        raise ValueError(
            "Reference signature gene index contains duplicates. "
            f"Examples: {duplicates}"
        )

    values = sig.to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError(
            "Reference signatures contain non-finite values."
        )

    if (values < 0).any():
        raise ValueError(
            "Reference signatures contain negative values."
        )

    print(
        f"Loaded PDAC Reference v1: "
        f"{sig.shape[0]} genes x {sig.shape[1]} cell types"
    )

    print(
        "Reference cell types:",
        ", ".join(sig.columns)
    )

    return sig


def load_config(path):
    """Load and validate the sample-level deconvolution configuration."""

    if not path.exists():
        raise FileNotFoundError(
            f"Deconvolution config not found: {path}"
        )

    cfg = pd.read_csv(path)

    missing = REQUIRED_CONFIG_COLUMNS.difference(cfg.columns)

    if missing:
        raise ValueError(
            "Config file is missing required columns: "
            + ", ".join(sorted(missing))
        )

    if cfg["sample_id"].duplicated().any():
        duplicates = cfg.loc[
            cfg["sample_id"].duplicated(),
            "sample_id"
        ].tolist()

        raise ValueError(
            f"Duplicate sample_id values in config: {duplicates}"
        )

    if cfg.empty:
        raise ValueError(
            "Deconvolution config contains no samples."
        )

    return cfg


def matrix_values(x):
    """Return stored matrix values without unnecessarily densifying sparse data."""

    if sp.issparse(x):
        return x.data

    return np.asarray(x).ravel()


def check_raw_counts(adata, sample_id):
    """
    Confirm that the preserved counts layer is compatible with raw UMI counts.
    """

    if COUNTS_LAYER not in adata.layers:
        raise ValueError(
            f"{sample_id}: missing "
            f"adata.layers['{COUNTS_LAYER}']. "
            "Stop and return to preprocessing. "
            "Do not use normalized/log-transformed data for cell2location."
        )

    values = matrix_values(
        adata.layers[COUNTS_LAYER]
    )

    if values.size == 0:
        raise ValueError(
            f"{sample_id}: counts layer is empty."
        )

    if not np.isfinite(values).all():
        raise ValueError(
            f"{sample_id}: counts layer contains non-finite values."
        )

    if (values < 0).any():
        raise ValueError(
            f"{sample_id}: counts layer contains negative values."
        )

    nonzero = values[values != 0]

    if nonzero.size:
        fractional_fraction = np.mean(
            np.abs(
                nonzero - np.rint(nonzero)
            ) > 1e-6
        )
    else:
        fractional_fraction = 0.0

    print(
        f"{sample_id}: fractional non-zero counts = "
        f"{fractional_fraction:.6%}"
    )

    # Raw UMI counts should be integer-like.
    # A tiny tolerance allows storage/conversion noise but should not
    # permit normalized expression matrices.
    if fractional_fraction > 0.001:
        raise ValueError(
            f"{sample_id}: more than 0.1% of non-zero values "
            "in the counts layer are fractional. "
            "The object may not contain raw counts. "
            "Stop and review the dataset before deconvolution."
        )


def ensure_gene_names(
    adata,
    signature_genes,
    sample_id,
):
    """
    Use gene symbols if the object stores symbols separately from var_names.
    """

    current_overlap = len(
        signature_genes.intersection(
            adata.var_names
        )
    )

    if (
        current_overlap < MIN_SHARED_GENES
        and "gene_symbol" in adata.var.columns
    ):
        symbols = (
            adata.var["gene_symbol"]
            .astype(str)
        )

        if (
            symbols.notna().all()
            and not symbols.duplicated().any()
        ):
            proposed_overlap = len(
                signature_genes.intersection(
                    pd.Index(symbols)
                )
            )

            if proposed_overlap > current_overlap:
                print(
                    f"{sample_id}: using "
                    "adata.var['gene_symbol'] as var_names "
                    f"({proposed_overlap} reference genes overlap)."
                )

                adata.var_names = (
                    symbols.to_numpy()
                )

                current_overlap = (
                    proposed_overlap
                )

    if adata.var_names.has_duplicates:
        raise ValueError(
            f"{sample_id}: duplicate gene names are present. "
            "Do not silently make them unique. "
            "Resolve gene identifiers before proceeding."
        )

    return current_overlap


def prepare_mapping_data(
    adata,
    signatures,
    sample_id,
):
    """
    Construct the cell2location spatial object.

    Only genes shared with PDAC Reference v1 are used.
    Mitochondrial genes are excluded from mapping.
    """

    check_raw_counts(
        adata,
        sample_id,
    )

    ensure_gene_names(
        adata,
        signatures.index,
        sample_id,
    )

    # Keep reference ordering.
    shared_genes = [
        gene
        for gene in signatures.index
        if (
            gene in adata.var_names
            and not gene.upper().startswith("MT-")
        )
    ]

    print(
        f"{sample_id}: shared non-mitochondrial "
        f"mapping genes = {len(shared_genes)}"
    )

    if len(shared_genes) < MIN_SHARED_GENES:
        raise ValueError(
            f"{sample_id}: only {len(shared_genes)} shared "
            "non-mitochondrial genes with PDAC Reference v1. "
            f"The minimum required by this template is "
            f"{MIN_SHARED_GENES}. "
            "Stop and review gene identifiers/platform."
        )

    if len(shared_genes) < 5000:
        warnings.warn(
            f"{sample_id}: only {len(shared_genes)} mapping genes "
            "are shared with the reference. "
            "Proceed only after reviewing whether this is expected "
            "for the dataset/platform."
        )

    adata_vis = (
        adata[:, shared_genes]
        .copy()
    )

    # IMPORTANT:
    # cell2location receives RAW counts in X.
    adata_vis.X = (
        adata_vis.layers[COUNTS_LAYER]
        .copy()
    )

    cell_state_df = (
        signatures.loc[shared_genes]
        .copy()
    )

    print(
        f"{sample_id}: cell2location input = "
        f"{adata_vis.n_obs} spots/bins x "
        f"{adata_vis.n_vars} genes"
    )

    return (
        adata_vis,
        cell_state_df,
        shared_genes,
    )


def get_obsm_dataframe(
    adata,
    key,
    cell_types,
):
    """Extract posterior abundance matrices consistently."""

    if key not in adata.obsm:
        raise KeyError(
            f"Expected posterior abundance matrix "
            f"'{key}' was not created."
        )

    obj = adata.obsm[key]

    if isinstance(obj, pd.DataFrame):
        result = obj.copy()
        result.index = adata.obs_names

        # Keep cell types in expected reference order when possible.
        if set(cell_types).issubset(result.columns):
            result = result.loc[:, cell_types]

        return result

    array = np.asarray(obj)

    if array.shape[1] != len(cell_types):
        raise ValueError(
            f"{key}: expected {len(cell_types)} "
            f"cell-type columns but found "
            f"{array.shape[1]}."
        )

    return pd.DataFrame(
        array,
        index=adata.obs_names,
        columns=list(cell_types),
    )


def save_spatial_plots(
    adata,
    abundance,
    output_directory,
    sample_id,
):
    """
    Generate basic platform-independent spatial abundance plots.

    These plots use the stored spatial coordinates directly rather than
    depending on the presence of a histology image.
    """

    if "spatial" not in adata.obsm:
        print(
            f"{sample_id}: no adata.obsm['spatial']; "
            "skipping spatial abundance plots."
        )
        return

    coordinates = np.asarray(
        adata.obsm["spatial"]
    )

    if (
        coordinates.ndim != 2
        or coordinates.shape[1] < 2
    ):
        print(
            f"{sample_id}: spatial coordinates have "
            f"unexpected shape {coordinates.shape}; "
            "skipping spatial plots."
        )
        return

    figure_directory = (
        output_directory / "figures"
    )

    figure_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    plot_data = abundance.copy()

    plot_data[
        "total_estimated_cells"
    ] = abundance.sum(axis=1)

    columns_to_plot = [
        "total_estimated_cells"
    ] + list(abundance.columns)

    for column in columns_to_plot:
        values = (
            plot_data[column]
            .to_numpy()
        )

        fig, ax = plt.subplots(
            figsize=(6, 6)
        )

        points = ax.scatter(
            coordinates[:, 0],
            coordinates[:, 1],
            c=values,
            s=8,
            cmap="viridis",
        )

        # Spatial image coordinates typically increase downward.
        ax.invert_yaxis()
        ax.set_aspect("equal")

        ax.set_title(
            f"{sample_id}: {column}"
        )

        ax.set_xlabel("spatial_x")
        ax.set_ylabel("spatial_y")

        plt.colorbar(
            points,
            ax=ax,
            label=column,
        )

        fig.tight_layout()

        fig.savefig(
            figure_directory
            / f"{sample_id}_{column}.png",
            dpi=200,
        )

        plt.close(fig)


def process_sample(
    row,
    signatures,
):
    """Run cell2location for one biological spatial sample."""

    sample_id = str(
        row["sample_id"]
    )

    input_path = Path(
        str(row["processed_h5ad"])
    )

    platform = str(
        row["platform"]
    )

    n_cells_per_location = float(
        row["n_cells_per_location"]
    )

    detection_alpha = float(
        row["detection_alpha"]
    )

    max_epochs = int(
        row["max_epochs"]
    )

    output_directory = (
        OUTPUT_ROOT / sample_id
    )

    model_directory = (
        output_directory / "model"
    )

    output_h5ad = (
        output_directory
        / f"{sample_id}_cell2location.h5ad"
    )

    if (
        output_h5ad.exists()
        and not OVERWRITE
    ):
        print(
            f"\n{sample_id}: output already exists "
            "and OVERWRITE=False. Skipping."
        )

        return None

    if not input_path.exists():
        raise FileNotFoundError(
            f"{sample_id}: processed input "
            f"not found: {input_path}"
        )

    output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("\n" + "=" * 80)
    print(f"SAMPLE: {sample_id}")
    print(f"Dataset: {DATASET_ID}")
    print(f"Platform: {platform}")
    print(f"Input: {input_path}")

    print(
        "N_cells_per_location:",
        n_cells_per_location,
    )

    print(
        "detection_alpha:",
        detection_alpha,
    )

    print(
        "max_epochs:",
        max_epochs,
    )

    print("=" * 80)

    adata = sc.read_h5ad(
        input_path
    )

    n_spots_input = adata.n_obs
    n_genes_input = adata.n_vars

    (
        adata_vis,
        cell_state_df,
        shared_genes,
    ) = prepare_mapping_data(
        adata,
        signatures,
        sample_id,
    )

    # Record provenance inside the output AnnData.
    adata_vis.uns[
        "pdac_reference_version"
    ] = "PDAC_reference_v1"

    adata_vis.uns[
        "pdac_dataset_id"
    ] = DATASET_ID

    adata_vis.uns[
        "pdac_sample_id"
    ] = sample_id

    adata_vis.uns[
        "pdac_platform"
    ] = platform

    adata_vis.uns[
        "pdac_mapping_gene_count"
    ] = len(shared_genes)

    adata_vis.uns[
        "pdac_n_cells_per_location"
    ] = n_cells_per_location

    adata_vis.uns[
        "pdac_detection_alpha"
    ] = detection_alpha

    adata_vis.uns[
        "pdac_cell2location_max_epochs"
    ] = max_epochs

    print(
        f"{sample_id}: setting up "
        "cell2location spatial model..."
    )

    cell2location.models.Cell2location.setup_anndata(
        adata_vis
    )

    if (model_directory / "model.pt").exists():
        print(
            f"{sample_id}: saved trained model found; "
            "loading model and skipping training."
        )

        model = cell2location.models.Cell2location.load(
            str(model_directory),
            adata=adata_vis,
        )

    else:
        model = (
            cell2location.models.Cell2location(
                adata_vis,
                cell_state_df=cell_state_df,
                N_cells_per_location=n_cells_per_location,
                detection_alpha=detection_alpha,
            )
        )

        print(
            f"{sample_id}: starting "
            "cell2location training..."
        )

        model.train(
            max_epochs=max_epochs,
            batch_size=None,
            train_size=1,
            accelerator=ACCELERATOR,
        )

        print(
            f"{sample_id}: training complete."
        )

        model.save(
            str(model_directory),
            overwrite=True,
        )

    posterior_batch_size = min(
        POSTERIOR_BATCH_SIZE,
        adata_vis.n_obs,
    )

    print(
        f"{sample_id}: exporting posterior..."
    )

    adata_vis = model.export_posterior(
        adata_vis,
        sample_kwargs={
            "num_samples":
                POSTERIOR_SAMPLES,
            "batch_size":
                posterior_batch_size,
            "accelerator":
                ACCELERATOR,
            "device":
                DEVICE,
        },
    )

    print(
        f"{sample_id}: posterior export complete."
    )

    cell_types = list(
        cell_state_df.columns
    )

    abundance_mean = get_obsm_dataframe(
        adata_vis,
        "means_cell_abundance_w_sf",
        cell_types,
    )

    abundance_q05 = get_obsm_dataframe(
        adata_vis,
        "q05_cell_abundance_w_sf",
        cell_types,
    )

    abundance_q95 = get_obsm_dataframe(
        adata_vis,
        "q95_cell_abundance_w_sf",
        cell_types,
    )

    abundance_mean.index.name = (
        "spot_id"
    )

    abundance_q05.index.name = (
        "spot_id"
    )

    abundance_q95.index.name = (
        "spot_id"
    )

    abundance_mean.to_csv(
        output_directory
        / f"{sample_id}_abundance_mean.csv"
    )

    abundance_q05.to_csv(
        output_directory
        / f"{sample_id}_abundance_q05.csv"
    )

    abundance_q95.to_csv(
        output_directory
        / f"{sample_id}_abundance_q95.csv"
    )

    with open(
        output_directory
        / f"{sample_id}_mapping_genes.txt",
        "w",
    ) as handle:

        for gene in shared_genes:
            handle.write(
                gene + "\n"
            )

    adata_vis.obs[
        "cell2location_total_mean_abundance"
    ] = (
        abundance_mean
        .sum(axis=1)
        .to_numpy()
    )

    adata_vis.obs[
        "cell2location_top_cell_type"
    ] = (
        abundance_mean
        .idxmax(axis=1)
        .astype(str)
        .to_numpy()
    )

    adata_vis.write_h5ad(
        output_h5ad
    )

    save_spatial_plots(
        adata_vis,
        abundance_mean,
        output_directory,
        sample_id,
    )

    notes = row.get(
        "notes",
        "",
    )

    if pd.isna(notes):
        notes = ""

    summary = pd.DataFrame(
        [{
            "dataset_id":
                DATASET_ID,

            "sample_id":
                sample_id,

            "platform":
                platform,

            "input_h5ad":
                str(input_path),

            "spots_bins":
                n_spots_input,

            "input_genes":
                n_genes_input,

            "mapping_genes":
                len(shared_genes),

            "reference_version":
                "PDAC_reference_v1",

            "reference_cell_types":
                len(cell_types),

            "n_cells_per_location":
                n_cells_per_location,

            "detection_alpha":
                detection_alpha,

            "max_epochs":
                max_epochs,

            "posterior_samples":
                POSTERIOR_SAMPLES,

            "mean_total_estimated_cells_per_location":
                float(
                    abundance_mean
                    .sum(axis=1)
                    .mean()
                ),

            "median_total_estimated_cells_per_location":
                float(
                    abundance_mean
                    .sum(axis=1)
                    .median()
                ),

            "notes":
                str(notes),
        }]
    )

    summary.to_csv(
        output_directory
        / f"{sample_id}_deconvolution_summary.csv",
        index=False,
    )

    print(
        f"{sample_id}: outputs saved to "
        f"{output_directory}"
    )

    return summary


def main():

    np.random.seed(
        SEED
    )

    scvi.settings.seed = (
        SEED
    )

    print(
        "PDAC cell2location "
        "deconvolution template"
    )

    print(
        "Dataset:",
        DATASET_ID,
    )

    print(
        "cell2location:",
        cell2location.__version__,
    )

    print(
        "scvi-tools:",
        scvi.__version__,
    )

    print(
        "Accelerator:",
        ACCELERATOR,
    )

    print()

    signatures = load_signatures(
        REFERENCE_SIGNATURES
    )

    config = load_config(
        CONFIG_PATH
    )

    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    all_summaries = []
    failures = []

    for _, row in config.iterrows():

        sample_id = str(
            row["sample_id"]
        )

        try:
            result = process_sample(
                row,
                signatures,
            )

            if result is not None:
                all_summaries.append(
                    result
                )

        except Exception as error:

            print(
                f"\nERROR — "
                f"{sample_id}: {error}"
            )

            failures.append(
                {
                    "sample_id":
                        sample_id,

                    "error":
                        repr(error),
                }
            )

    if all_summaries:

        combined = pd.concat(
            all_summaries,
            ignore_index=True,
        )

        combined.to_csv(
            OUTPUT_ROOT
            / f"{DATASET_ID}_deconvolution_summary.csv",
            index=False,
        )

    if failures:

        pd.DataFrame(
            failures
        ).to_csv(
            OUTPUT_ROOT
            / f"{DATASET_ID}_deconvolution_failures.csv",
            index=False,
        )

        raise RuntimeError(
            f"{len(failures)} sample(s) failed. "
            "See the failure CSV and log. "
            "Do not silently ignore failures."
        )

    run_info = {
        "dataset_id":
            DATASET_ID,

        "reference":
            str(
                REFERENCE_SIGNATURES
            ),

        "reference_version":
            "PDAC_reference_v1",

        "seed":
            SEED,

        "posterior_samples":
            POSTERIOR_SAMPLES,

        "accelerator":
            ACCELERATOR,

        "cell2location_version":
            cell2location.__version__,

        "scvi_tools_version":
            scvi.__version__,
    }

    with open(
        OUTPUT_ROOT
        / f"{DATASET_ID}_run_info.json",
        "w",
    ) as handle:

        json.dump(
            run_info,
            handle,
            indent=2,
        )

    print(
        "\nALL SAMPLES COMPLETE"
    )


if __name__ == "__main__":
    main()
