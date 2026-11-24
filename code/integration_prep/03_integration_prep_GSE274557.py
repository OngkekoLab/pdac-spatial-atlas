#!/usr/bin/env python3

from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# DATASET-SPECIFIC CONFIGURATION
# ============================================================

DATASET_ID = "GSE274557"

MANIFEST_PATH = Path("metadata/sample_manifest_deconvolved.csv")
CELL2LOCATION_ROOT = Path("results/cell2location")
OUTPUT_ROOT = Path("results/integration_ready")

# Cell2location reference populations expected in abundance tables
EXPECTED_CELL_TYPES = [
    "Acinar",
    "B_cell",
    "CAF",
    "Dendritic",
    "Ductal_Metaplastic",
    "Ductal_Normal",
    "Endocrine",
    "Endothelial",
    "Fibroblast_PSC",
    "Macrophage",
    "Malignant_Epithelial",
    "Monocyte",
    "Plasma",
    "T_cell",
]

# QC flags for integration preparation.
# These are warnings, NOT automatic exclusion criteria.
LOW_MAPPING_GENE_ABSOLUTE_WARNING = 5000
LOW_MAPPING_GENE_RELATIVE_FRACTION = 0.80
LOW_SPOT_RELATIVE_FRACTION = 0.50


# ============================================================
# HELPERS
# ============================================================

def load_abundance_table(path: Path):
    """
    Load a per-sample cell2location abundance table robustly.

    Expected:
      rows = spatial spots
      columns = cell types
    """

    df = pd.read_csv(path)

    # Preserve spot/barcode column
    if len(df.columns) > 0 and str(df.columns[0]).startswith("Unnamed"):
        spot_ids = df.iloc[:, 0].astype(str)
        df = df.iloc[:, 1:].copy()

    elif len(df.columns) > 0 and str(df.columns[0]).lower() in {
        "barcode",
        "spot_id",
        "spot",
        "index",
    }:
        spot_ids = df.iloc[:, 0].astype(str)
        df = df.iloc[:, 1:].copy()

    else:
        spot_ids = pd.Series(
            [f"spot_{i}" for i in range(len(df))],
            index=df.index,
            dtype=str,
        )

    # Standardize cell2location abundance column names
    prefix = "meanscell_abundance_w_sf_"

    rename_map = {
        col: col[len(prefix):]
        for col in df.columns
        if str(col).startswith(prefix)
    }

    df = df.rename(columns=rename_map)

    # Make sure abundance columns are numeric
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df.index = spot_ids.values
    df.index.name = "spot_id"

    return df

def read_one_row_csv(path: Path):
    if not path.exists():
        return {}
    df = pd.read_csv(path)
    if len(df) == 0:
        return {}
    return df.iloc[0].to_dict()


def safe_numeric(value):
    try:
        return float(value)
    except Exception:
        return np.nan


def save_figure(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


# ============================================================
# SETUP
# ============================================================

print("=" * 80)
print("PDAC Spatial Atlas — Step 3 Integration Preparation")
print("Dataset:", DATASET_ID)
print("=" * 80)

OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

FIGURE_ROOT = OUTPUT_ROOT / "figures"
SAMPLE_FIGURE_ROOT = FIGURE_ROOT / "sample_composition"
CONDITION_FIGURE_ROOT = FIGURE_ROOT / "condition_composition"
QC_FIGURE_ROOT = FIGURE_ROOT / "integration_qc"

for d in [
    FIGURE_ROOT,
    SAMPLE_FIGURE_ROOT,
    CONDITION_FIGURE_ROOT,
    QC_FIGURE_ROOT,
]:
    d.mkdir(parents=True, exist_ok=True)


# ============================================================
# LOAD MANIFEST
# ============================================================

if not MANIFEST_PATH.exists():
    raise FileNotFoundError(f"Manifest not found: {MANIFEST_PATH}")

manifest = pd.read_csv(MANIFEST_PATH, dtype=str, keep_default_na=False)

if "sample_id" not in manifest.columns:
    raise ValueError("Manifest must contain sample_id.")

if manifest["sample_id"].duplicated().any():
    dupes = manifest.loc[
        manifest["sample_id"].duplicated(), "sample_id"
    ].tolist()
    raise ValueError(f"Duplicate sample IDs in manifest: {dupes}")

print(f"Manifest samples: {len(manifest)}")


# ============================================================
# LOAD ALL CELL2LOCATION RESULTS
# ============================================================

raw_wide_parts = []
prop_wide_parts = []
sample_summary_parts = []
sample_qc_rows = []

cell_types_seen = None

for _, meta in manifest.iterrows():

    sample_id = meta["sample_id"]

    print(f"\nProcessing {sample_id}")

    sample_dir = CELL2LOCATION_ROOT / sample_id

    abundance_path = sample_dir / f"{sample_id}_abundance_mean.csv"
    summary_path = sample_dir / f"{sample_id}_deconvolution_summary.csv"

    if not abundance_path.exists():
        raise FileNotFoundError(
            f"Missing abundance table for {sample_id}: {abundance_path}"
        )

    abundance = load_abundance_table(abundance_path)

    if abundance.empty:
        raise ValueError(f"{sample_id}: abundance table is empty.")

    # Identify actual cell-type columns
    available_expected = [
        c for c in EXPECTED_CELL_TYPES if c in abundance.columns
    ]

    if len(available_expected) == len(EXPECTED_CELL_TYPES):
        cell_types = EXPECTED_CELL_TYPES.copy()
    else:
        # Fall back to all numeric columns, but warn.
        numeric_cols = abundance.select_dtypes(include=[np.number]).columns.tolist()
        cell_types = numeric_cols

        print(
            f"WARNING: {sample_id}: expected {len(EXPECTED_CELL_TYPES)} "
            f"cell types but found {len(available_expected)} expected columns. "
            f"Using {len(cell_types)} numeric columns."
        )

    if cell_types_seen is None:
        cell_types_seen = cell_types
    elif set(cell_types) != set(cell_types_seen):
        raise ValueError(
            f"{sample_id}: cell-type columns differ from previous samples.\n"
            f"Expected: {cell_types_seen}\n"
            f"Found: {cell_types}"
        )

    abundance = abundance[cell_types].copy()

    # Basic validation
    n_missing = int(abundance.isna().sum().sum())
    n_negative = int((abundance < 0).sum().sum())

    if n_missing > 0:
        raise ValueError(
            f"{sample_id}: abundance table contains {n_missing} missing values."
        )

    if n_negative > 0:
        raise ValueError(
            f"{sample_id}: abundance table contains {n_negative} negative values."
        )

    total_abundance = abundance.sum(axis=1)

    zero_total_mask = total_abundance <= 0
    n_zero_total = int(zero_total_mask.sum())

    proportions = abundance.div(
        total_abundance.replace(0, np.nan),
        axis=0,
    ).fillna(0)

    # --------------------------------------------------------
    # Add spot-level metadata
    # --------------------------------------------------------

    raw_spot = abundance.copy()
    raw_spot.insert(0, "spot_id", raw_spot.index)
    raw_spot.insert(0, "sample_id", sample_id)
    raw_spot.insert(0, "dataset_id", DATASET_ID)

    prop_spot = proportions.copy()
    prop_spot.insert(0, "spot_id", prop_spot.index)
    prop_spot.insert(0, "sample_id", sample_id)
    prop_spot.insert(0, "dataset_id", DATASET_ID)

    # Attach manifest metadata to spot-level tables
    metadata_cols = [
        c for c in [
            "patient_id",
            "disease_stage",
            "condition",
            "tissue_site",
            "platform",
            "cohort",
        ]
        if c in manifest.columns
    ]

    for col in reversed(metadata_cols):
        raw_spot.insert(3, col, meta[col])
        prop_spot.insert(3, col, meta[col])

    raw_wide_parts.append(raw_spot)
    prop_wide_parts.append(prop_spot)

    # --------------------------------------------------------
    # Sample-level composition summary
    # --------------------------------------------------------

    summary_rows = []

    for cell_type in cell_types:

        vals = abundance[cell_type]
        props = proportions[cell_type]

        summary_rows.append(
            {
                "dataset_id": DATASET_ID,
                "sample_id": sample_id,
                "patient_id": meta.get("patient_id", ""),
                "disease_stage": meta.get("disease_stage", ""),
                "condition": meta.get("condition", ""),
                "tissue_site": meta.get("tissue_site", ""),
                "platform": meta.get("platform", ""),
                "cohort": meta.get("cohort", ""),
                "cell_type": cell_type,
                "n_spots": len(abundance),

                # Raw cell2location abundance summaries
                "mean_abundance": vals.mean(),
                "median_abundance": vals.median(),
                "sd_abundance": vals.std(),
                "q25_abundance": vals.quantile(0.25),
                "q75_abundance": vals.quantile(0.75),
                "total_abundance": vals.sum(),

                # Within-spot proportional summaries
                "mean_proportion": props.mean(),
                "median_proportion": props.median(),
                "sd_proportion": props.std(),
                "q25_proportion": props.quantile(0.25),
                "q75_proportion": props.quantile(0.75),
            }
        )

    sample_summary_parts.append(pd.DataFrame(summary_rows))

    # --------------------------------------------------------
    # Deconvolution provenance / QC
    # --------------------------------------------------------

    deconv_summary = read_one_row_csv(summary_path)

    mapping_genes = safe_numeric(
        deconv_summary.get("mapping_genes", np.nan)
    )

    max_epochs = safe_numeric(
        deconv_summary.get("max_epochs", np.nan)
    )

    mean_est_cells = safe_numeric(
        deconv_summary.get(
            "mean_total_estimated_cells_per_location",
            np.nan,
        )
    )

    median_est_cells = safe_numeric(
        deconv_summary.get(
            "median_total_estimated_cells_per_location",
            np.nan,
        )
    )

    sample_qc_rows.append(
        {
            "dataset_id": DATASET_ID,
            "sample_id": sample_id,
            "patient_id": meta.get("patient_id", ""),
            "disease_stage": meta.get("disease_stage", ""),
            "condition": meta.get("condition", ""),
            "cohort": meta.get("cohort", ""),
            "n_spots": len(abundance),
            "n_cell_types": len(cell_types),
            "mapping_genes": mapping_genes,
            "max_epochs": max_epochs,
            "mean_total_abundance": total_abundance.mean(),
            "median_total_abundance": total_abundance.median(),
            "min_total_abundance": total_abundance.min(),
            "max_total_abundance": total_abundance.max(),
            "mean_estimated_cells_per_location": mean_est_cells,
            "median_estimated_cells_per_location": median_est_cells,
            "zero_total_spots": n_zero_total,
            "missing_abundance_values": n_missing,
            "negative_abundance_values": n_negative,
        }
    )


# ============================================================
# COMBINE SPOT-LEVEL TABLES
# ============================================================

raw_wide = pd.concat(raw_wide_parts, ignore_index=True)
prop_wide = pd.concat(prop_wide_parts, ignore_index=True)

sample_summary = pd.concat(sample_summary_parts, ignore_index=True)
qc = pd.DataFrame(sample_qc_rows)


# ============================================================
# LONG-FORM SPOT ABUNDANCE
# ============================================================

id_cols = [
    c for c in [
        "dataset_id",
        "sample_id",
        "spot_id",
        "patient_id",
        "disease_stage",
        "condition",
        "tissue_site",
        "platform",
        "cohort",
    ]
    if c in raw_wide.columns
]

raw_long = raw_wide.melt(
    id_vars=id_cols,
    value_vars=cell_types_seen,
    var_name="cell_type",
    value_name="abundance",
)

prop_long = prop_wide.melt(
    id_vars=id_cols,
    value_vars=cell_types_seen,
    var_name="cell_type",
    value_name="proportion",
)


# ============================================================
# INTEGRATION METADATA
# ============================================================

integration_metadata = manifest.copy()

integration_metadata.insert(0, "dataset_id", DATASET_ID)

spot_counts = (
    raw_wide.groupby("sample_id")
    .size()
    .rename("n_spots_integration")
    .reset_index()
)

integration_metadata = integration_metadata.merge(
    spot_counts,
    on="sample_id",
    how="left",
)

integration_metadata["patient_id_available"] = (
    integration_metadata.get("patient_id", "")
    .astype(str)
    .str.strip()
    .ne("")
)

# Explicitly document inferential unit status
integration_metadata["patient_level_inference_ready"] = (
    integration_metadata["patient_id_available"]
)

integration_metadata["integration_status"] = "ready_descriptive"

integration_metadata.loc[
    ~integration_metadata["patient_id_available"],
    "integration_status",
] = "ready_descriptive_patient_id_unresolved"


# ============================================================
# QC FLAGS
# ============================================================

median_mapping = qc["mapping_genes"].median(skipna=True)
median_spots = qc["n_spots"].median()

qc["flag_low_mapping_genes_absolute"] = (
    qc["mapping_genes"] < LOW_MAPPING_GENE_ABSOLUTE_WARNING
)

qc["flag_low_mapping_genes_relative"] = (
    qc["mapping_genes"]
    < LOW_MAPPING_GENE_RELATIVE_FRACTION * median_mapping
)

qc["flag_low_spot_count_relative"] = (
    qc["n_spots"]
    < LOW_SPOT_RELATIVE_FRACTION * median_spots
)

qc["flag_zero_total_spots"] = qc["zero_total_spots"] > 0
qc["flag_missing_values"] = qc["missing_abundance_values"] > 0
qc["flag_negative_values"] = qc["negative_abundance_values"] > 0

flag_columns = [
    "flag_low_mapping_genes_absolute",
    "flag_low_mapping_genes_relative",
    "flag_low_spot_count_relative",
    "flag_zero_total_spots",
    "flag_missing_values",
    "flag_negative_values",
]

qc["any_integration_qc_flag"] = qc[flag_columns].any(axis=1)

def collect_flags(row):
    return ";".join(
        col.replace("flag_", "")
        for col in flag_columns
        if bool(row[col])
    )

qc["integration_qc_flags"] = qc.apply(collect_flags, axis=1)


# ============================================================
# CONDITION-LEVEL DESCRIPTIVE SUMMARY
# ============================================================

condition_summary = None

if (
    "condition" in sample_summary.columns
    and sample_summary["condition"].astype(str).str.strip().ne("").any()
):

    condition_summary = (
        sample_summary
        .groupby(["dataset_id", "condition", "cell_type"], dropna=False)
        .agg(
            n_samples=("sample_id", "nunique"),
            mean_sample_proportion=("mean_proportion", "mean"),
            median_sample_proportion=("mean_proportion", "median"),
            sd_sample_proportion=("mean_proportion", "std"),
            mean_sample_abundance=("mean_abundance", "mean"),
            median_sample_abundance=("mean_abundance", "median"),
        )
        .reset_index()
    )



# ============================================================
# PATIENT-LEVEL SUMMARY
# ============================================================

patient_summary = None

if "patient_id" in sample_summary.columns:
    valid_patient = (
        sample_summary["patient_id"]
        .astype(str)
        .str.strip()
        .ne("")
    )

    if valid_patient.any():

        patient_source = sample_summary.loc[valid_patient].copy()

        patient_group_cols = [
            c for c in [
                "dataset_id",
                "patient_id",
                "disease_stage",
                "condition",
                "tissue_site",
                "platform",
                "cohort",
                "cell_type",
            ]
            if c in patient_source.columns
        ]

        patient_summary = (
            patient_source
            .groupby(patient_group_cols, dropna=False)
            .agg(
                n_spatial_samples=("sample_id", "nunique"),
                mean_abundance=("mean_abundance", "mean"),
                median_abundance=("mean_abundance", "median"),
                mean_proportion=("mean_proportion", "mean"),
                median_proportion=("mean_proportion", "median"),
            )
            .reset_index()
        )


# ============================================================
# SAVE TABLES
# ============================================================

raw_long_path = OUTPUT_ROOT / f"{DATASET_ID}_spot_abundance_long.csv"
prop_wide_path = OUTPUT_ROOT / f"{DATASET_ID}_spot_abundance_proportions.csv"
prop_long_path = OUTPUT_ROOT / f"{DATASET_ID}_spot_abundance_proportions_long.csv"

sample_summary_path = OUTPUT_ROOT / f"{DATASET_ID}_sample_celltype_summary.csv"
metadata_path = OUTPUT_ROOT / f"{DATASET_ID}_integration_metadata.csv"
qc_path = OUTPUT_ROOT / f"{DATASET_ID}_integration_qc_summary.csv"

raw_long.to_csv(raw_long_path, index=False)
prop_wide.to_csv(prop_wide_path, index=False)
prop_long.to_csv(prop_long_path, index=False)
sample_summary.to_csv(sample_summary_path, index=False)
integration_metadata.to_csv(metadata_path, index=False)
qc.to_csv(qc_path, index=False)

if condition_summary is not None:
    condition_summary.to_csv(
        OUTPUT_ROOT / f"{DATASET_ID}_condition_celltype_summary.csv",
        index=False,
    )

if patient_summary is not None:
    patient_summary.to_csv(
        OUTPUT_ROOT / f"{DATASET_ID}_patient_celltype_summary.csv",
        index=False,
    )


# ============================================================
# FIGURE 1 — SAMPLE COMPOSITION STACKED BAR
# ============================================================

sample_prop_matrix = (
    sample_summary
    .pivot(
        index="sample_id",
        columns="cell_type",
        values="mean_proportion",
    )
    .reindex(columns=cell_types_seen)
)

fig, ax = plt.subplots(figsize=(14, 7))

sample_prop_matrix.plot(
    kind="bar",
    stacked=True,
    ax=ax,
    width=0.85,
)

ax.set_ylabel("Mean within-spot cell-type proportion")
ax.set_xlabel("Sample")
ax.set_title(f"{DATASET_ID}: Sample-level cell-type composition")
ax.legend(
    title="Cell type",
    bbox_to_anchor=(1.02, 1),
    loc="upper left",
    fontsize=8,
)

save_figure(
    fig,
    SAMPLE_FIGURE_ROOT / f"{DATASET_ID}_sample_composition_stacked_bar.png",
)


# ============================================================
# FIGURE 2 — SAMPLE x CELL-TYPE HEATMAP
# ============================================================

fig, ax = plt.subplots(figsize=(12, 7))

im = ax.imshow(
    sample_prop_matrix.values,
    aspect="auto",
)

ax.set_xticks(np.arange(len(sample_prop_matrix.columns)))
ax.set_xticklabels(
    sample_prop_matrix.columns,
    rotation=45,
    ha="right",
    fontsize=8,
)

ax.set_yticks(np.arange(len(sample_prop_matrix.index)))
ax.set_yticklabels(sample_prop_matrix.index, fontsize=8)

ax.set_title(
    f"{DATASET_ID}: Mean cell-type proportion by sample"
)

cbar = fig.colorbar(im, ax=ax)
cbar.set_label("Mean proportion")

save_figure(
    fig,
    SAMPLE_FIGURE_ROOT / f"{DATASET_ID}_sample_celltype_heatmap.png",
)


# ============================================================
# FIGURE 3 — TOTAL ABUNDANCE PER SAMPLE
# ============================================================

total_abundance_plot = (
    qc[["sample_id", "mean_total_abundance"]]
    .set_index("sample_id")
)

fig, ax = plt.subplots(figsize=(11, 5))

ax.bar(
    total_abundance_plot.index,
    total_abundance_plot["mean_total_abundance"],
)

ax.set_ylabel("Mean total estimated abundance / spot")
ax.set_xlabel("Sample")
ax.set_title(f"{DATASET_ID}: Mean total cell2location abundance")
ax.tick_params(axis="x", rotation=45)

save_figure(
    fig,
    QC_FIGURE_ROOT / f"{DATASET_ID}_mean_total_abundance_by_sample.png",
)


# ============================================================
# FIGURE 4 — CONDITION COMPOSITION, DESCRIPTIVE ONLY
# ============================================================

if condition_summary is not None:

    condition_matrix = (
        condition_summary
        .pivot(
            index="condition",
            columns="cell_type",
            values="mean_sample_proportion",
        )
        .reindex(columns=cell_types_seen)
    )

    fig, ax = plt.subplots(figsize=(12, 6))

    condition_matrix.plot(
        kind="bar",
        stacked=True,
        ax=ax,
    )

    ax.set_ylabel("Mean sample-level proportion")
    ax.set_xlabel("Condition")
    ax.set_title(
        f"{DATASET_ID}: Descriptive composition by condition"
    )

    ax.legend(
        title="Cell type",
        bbox_to_anchor=(1.02, 1),
        loc="upper left",
        fontsize=8,
    )

    save_figure(
        fig,
        CONDITION_FIGURE_ROOT /
        f"{DATASET_ID}_condition_composition_descriptive.png",
    )


# ============================================================
# RUN INFO / PROVENANCE
# ============================================================

run_info = {
    "dataset_id": DATASET_ID,
    "step": "03_integration_preparation",
    "n_samples": int(manifest["sample_id"].nunique()),
    "n_spots": int(raw_wide.shape[0]),
    "n_cell_types": int(len(cell_types_seen)),
    "cell_types": list(cell_types_seen),
    "patient_ids_available": bool(
        integration_metadata["patient_id_available"].all()
    ),
    "formal_patient_level_inference_performed": False,
    "raw_abundance_interpretation": (
        "Cell2location posterior mean abundance estimates. "
        "Raw abundance should not be compared across datasets "
        "without later atlas-level harmonization/stratification."
    ),
    "proportion_definition": (
        "For each spatial location, each cell-type abundance was "
        "divided by total estimated abundance across the retained "
        "reference cell types."
    ),
    "qc_flag_policy": (
        "QC flags are review warnings only and do not automatically "
        "exclude samples."
    ),
}

with open(
    OUTPUT_ROOT / f"{DATASET_ID}_integration_run_info.json",
    "w",
) as f:
    json.dump(run_info, f, indent=2)


# ============================================================
# FINAL REPORT
# ============================================================

print("\n" + "=" * 80)
print("STEP 3 COMPLETE")
print("=" * 80)

print(f"Samples: {manifest['sample_id'].nunique()}")
print(f"Spots: {raw_wide.shape[0]}")
print(f"Cell types: {len(cell_types_seen)}")
print(f"Median mapping genes: {median_mapping:.0f}")
print(f"Median spots/sample: {median_spots:.0f}")

print("\nQC flags:")
print(
    qc[
        [
            "sample_id",
            "n_spots",
            "mapping_genes",
            "integration_qc_flags",
        ]
    ].to_string(index=False)
)

print("\nOutputs written to:")
print(OUTPUT_ROOT)

if not integration_metadata["patient_id_available"].all():
    print(
        "\nIMPORTANT: Patient IDs are unresolved for one or more samples."
    )
    print(
        "Descriptive sample-level analyses are valid, but do NOT treat "
        "all slides as independent patients for formal LG-vs-HG inference."
    )

print("\nNo hypothesis testing was performed.")
