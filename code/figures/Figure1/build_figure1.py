#!/usr/bin/env python3

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(
    "/expanse/lustre/scratch/rchhabra1/temp_project/"
    "PancSpatial/PDAC_lab_handoff"
)

FROZEN = (
    ROOT
    / "06_ATLAS_INTEGRATION"
    / "frozen"
    / "PDAC_ATLAS_V1"
)

OUT = ROOT / "07_ANALYSIS" / "FIGURES" / "Figure1"
OUT.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------
# Find sample-level harmonization table
# ------------------------------------------------------------

candidates = [
    FROZEN / "atlas_sample_harmonization.csv",
    FROZEN / "metadata" / "atlas_sample_harmonization.csv",
]

harm_path = None

for p in candidates:
    if p.exists():
        harm_path = p
        break

if harm_path is None:
    raise FileNotFoundError(
        "Could not locate atlas_sample_harmonization.csv"
    )

df = pd.read_csv(harm_path)

print("Using:", harm_path)
print("Columns:", list(df.columns))

# ------------------------------------------------------------
# Identify relevant columns robustly
# ------------------------------------------------------------

def first_existing(cols):
    for c in cols:
        if c in df.columns:
            return c
    return None

dataset_col = first_existing([
    "dataset_id",
    "dataset",
    "cohort",
])

sample_col = first_existing([
    "sample_id",
    "sample",
])

patient_col = first_existing([
    "patient_id",
    "patient",
    "donor_id",
])

group_col = first_existing([
    "canonical_atlas_group",
    "canonical_group",
    "analysis_group",
    "harmonized_group",
    "disease_group",
])

if dataset_col is None:
    raise ValueError("Could not identify dataset column.")

if sample_col is None:
    raise ValueError("Could not identify sample column.")

# ------------------------------------------------------------
# Reconstruct canonical group if necessary
# ------------------------------------------------------------

def canonicalize(row):

    if group_col is not None:
        value = str(row[group_col])

        if value not in [
            "nan",
            "None",
            "",
        ]:
            return value

    pieces = []

    for c in [
        "disease_stage",
        "condition",
        "diagnosis",
        "tissue_type",
    ]:
        if c in df.columns:
            pieces.append(str(row[c]))

    text = " ".join(pieces).lower()

    if "metasta" in text:
        return "Metastasis"

    if "panin" in text:
        return "PanIN"

    if "ipmn" in text:
        return "IPMN"

    if (
        "pdac" in text
        or "primary" in text
    ):
        return "Primary_PDAC"

    if (
        "chronic_pancreatitis" in text
        or "chronic pancreatitis" in text
        or text.strip() == "cp"
    ):
        return "CP"

    if (
        "t2d" in text
        or "type 2 diabetes" in text
        or "type2 diabetes" in text
    ):
        return "T2D"

    if (
        "healthy" in text
        or "normal" in text
        or "adjacent" in text
    ):
        return "Normal"

    return "Other"


df["figure_group"] = df.apply(
    canonicalize,
    axis=1,
)

groups = [
    "Normal",
    "CP",
    "T2D",
    "PanIN",
    "IPMN",
    "Primary_PDAC",
    "Metastasis",
]

# one row per spatial sample
sample_df = (
    df
    .drop_duplicates(
        subset=[dataset_col, sample_col]
    )
    .copy()
)

sample_df = sample_df[
    sample_df["figure_group"].isin(groups)
].copy()

# ------------------------------------------------------------
# DATASET x GROUP MATRIX
# ------------------------------------------------------------

matrix = (
    sample_df
    .groupby(
        [dataset_col, "figure_group"]
    )
    [sample_col]
    .nunique()
    .unstack(fill_value=0)
)

for g in groups:
    if g not in matrix.columns:
        matrix[g] = 0

matrix = matrix[groups]

# order cohorts by earliest biological state represented
group_rank = {
    g: i
    for i, g in enumerate(groups)
}

def dataset_rank(row):
    present = [
        group_rank[g]
        for g in groups
        if row[g] > 0
    ]
    return min(present) if present else 999

matrix["_rank"] = matrix.apply(
    dataset_rank,
    axis=1,
)

matrix = (
    matrix
    .sort_values(
        ["_rank"],
        kind="stable",
    )
    .drop(columns="_rank")
)

# ------------------------------------------------------------
# GROUP COUNTS
# ------------------------------------------------------------

sample_counts = (
    sample_df
    .groupby("figure_group")
    [sample_col]
    .nunique()
    .reindex(groups)
    .fillna(0)
    .astype(int)
)

if patient_col is not None:

    patient_df = sample_df[
        sample_df[patient_col].notna()
    ].copy()

    patient_df = patient_df[
        ~patient_df[patient_col]
        .astype(str)
        .str.lower()
        .isin([
            "nan",
            "none",
            "",
            "unknown",
            "not reported",
        ])
    ]

    # prefix dataset because patient IDs may repeat between studies
    patient_df["_patient_key"] = (
        patient_df[dataset_col].astype(str)
        + "::"
        + patient_df[patient_col].astype(str)
    )

    patient_counts = (
        patient_df
        .groupby("figure_group")
        ["_patient_key"]
        .nunique()
        .reindex(groups)
        .fillna(0)
        .astype(int)
    )

else:
    patient_counts = pd.Series(
        0,
        index=groups,
    )

# ------------------------------------------------------------
# SAVE SOURCE DATA
# ------------------------------------------------------------

matrix.to_csv(
    OUT / "figure1_dataset_group_matrix.csv"
)

pd.DataFrame({
    "group": groups,
    "n_spatial_samples":
        [sample_counts[g] for g in groups],
    "n_known_patients":
        [patient_counts[g] for g in groups],
}).to_csv(
    OUT / "figure1_group_counts.csv",
    index=False,
)

# ------------------------------------------------------------
# PLOT
# ------------------------------------------------------------

fig = plt.figure(
    figsize=(16, 10)
)

gs = fig.add_gridspec(
    2,
    2,
    width_ratios=[1.0, 1.6],
    height_ratios=[0.75, 1.25],
    wspace=0.28,
    hspace=0.34,
)

# ============================================================
# PANEL A: CONCEPTUAL FRAMEWORK
# ============================================================

axA = fig.add_subplot(gs[0, :])
axA.axis("off")

axA.text(
    0.01,
    0.94,
    "A",
    transform=axA.transAxes,
    fontsize=18,
    fontweight="bold",
    va="top",
)

axA.text(
    0.50,
    0.90,
    "Multi-cohort framework for pancreatic cancer pathogenesis",
    ha="center",
    va="center",
    fontsize=16,
    fontweight="bold",
)

# Main path
main_x = [
    0.13,
    0.39,
    0.61,
    0.83,
]

main_labels = [
    "Healthy\npancreas",
    "Precursor\nneoplasia\nPanIN | IPMN",
    "Treatment-naïve\nprimary PDAC",
    "Metastasis",
]

for x, label in zip(
    main_x,
    main_labels,
):
    axA.text(
        x,
        0.48,
        label,
        ha="center",
        va="center",
        fontsize=12,
        bbox=dict(
            boxstyle="round,pad=0.5",
            facecolor="white",
            edgecolor="black",
        ),
    )

for x1, x2 in zip(
    main_x[:-1],
    main_x[1:],
):
    axA.annotate(
        "",
        xy=(x2 - 0.07, 0.48),
        xytext=(x1 + 0.07, 0.48),
        arrowprops=dict(
            arrowstyle="->",
            lw=1.5,
        ),
    )

# Injury controls below, deliberately NOT in progression arrow
axA.text(
    0.26,
    0.17,
    "Non-neoplastic comparators\nCP | T2D",
    ha="center",
    va="center",
    fontsize=12,
    bbox=dict(
        boxstyle="round,pad=0.5",
        facecolor="white",
        edgecolor="black",
        linestyle="--",
    ),
)

axA.annotate(
    "",
    xy=(0.19, 0.38),
    xytext=(0.25, 0.20),
    arrowprops=dict(
        arrowstyle="-",
        linestyle="--",
        lw=1.3,
    ),
)

axA.annotate(
    "",
    xy=(0.36, 0.38),
    xytext=(0.29, 0.20),
    arrowprops=dict(
        arrowstyle="-",
        linestyle="--",
        lw=1.3,
    ),
)

axA.text(
    0.50,
    -0.035,
    "Goal: distinguish injury-associated, precursor-associated, "
    "and invasion-associated remodeling",
    ha="center",
    va="bottom",
    fontsize=10,
    fontstyle="italic",
)

# ============================================================
# PANEL B: DATASET COVERAGE
# ============================================================

axB = fig.add_subplot(gs[1, 0])

axB.text(
    -0.15,
    1.04,
    "B",
    transform=axB.transAxes,
    fontsize=18,
    fontweight="bold",
)

arr = matrix.values.astype(float)

masked = np.ma.masked_where(
    arr == 0,
    arr,
)

im = axB.imshow(
    masked,
    aspect="auto",
)

axB.set_xticks(
    range(len(groups))
)

axB.set_xticklabels(
    [
        "Normal",
        "CP",
        "T2D",
        "PanIN",
        "IPMN",
        "Primary\nPDAC",
        "Metastasis",
    ],
    rotation=45,
    ha="right",
)

axB.set_yticks(
    range(len(matrix.index))
)

axB.set_yticklabels(
    matrix.index,
    fontsize=9,
)

axB.set_title(
    "Spatial samples contributed by each cohort",
    fontsize=13,
)

# Annotate nonzero cells with contrast-aware text color
normB = im.norm
cmapB = im.cmap

for i in range(matrix.shape[0]):
    for j in range(matrix.shape[1]):

        value = matrix.iloc[i, j]

        if value > 0:

            rgba = cmapB(normB(value))

            # Perceived luminance of the cell background
            luminance = (
                0.299 * rgba[0]
                + 0.587 * rgba[1]
                + 0.114 * rgba[2]
            )

            text_color = (
                "black"
                if luminance > 0.55
                else "white"
            )

            axB.text(
                j,
                i,
                str(int(value)),
                ha="center",
                va="center",
                fontsize=8,
                color=text_color,
                fontweight="bold",
            )

# ============================================================
# PANEL C: GROUP COUNTS
# ============================================================

axC = fig.add_subplot(gs[1, 1])

axC.text(
    -0.08,
    1.04,
    "C",
    transform=axC.transAxes,
    fontsize=18,
    fontweight="bold",
)

y = np.arange(len(groups))

values = np.array(
    [
        sample_counts[g]
        for g in groups
    ]
)

bars = axC.barh(
    y,
    values,
)

axC.set_yticks(y)

axC.set_yticklabels(
    [
        "Normal",
        "Chronic pancreatitis",
        "Type 2 diabetes",
        "PanIN",
        "IPMN",
        "Primary PDAC",
        "Metastasis",
    ]
)

axC.invert_yaxis()

axC.set_xlabel(
    "Number of spatial samples"
)

axC.set_title(
    "Atlas representation by biological state",
    fontsize=13,
)

for i, bar in enumerate(bars):

    samples = values[i]
    patients = patient_counts[
        groups[i]
    ]

    patient_text = (
        f"{patients} patient ID available"
        if patients == 1
        else f"{patients} patient IDs available"
    )

    axC.text(
        bar.get_width() + max(values) * 0.015,
        bar.get_y() + bar.get_height() / 2,
        f"{samples} samples | {patient_text}",
        va="center",
        fontsize=9,
    )

axC.spines[
    ["top", "right"]
].set_visible(False)

fig.suptitle(
    "Integrated spatial transcriptomic analysis of pancreatic "
    "injury, precursor neoplasia, and PDAC",
    fontsize=18,
    fontweight="bold",
    y=0.995,
)

fig.savefig(
    OUT / "Figure1_atlas_overview.pdf",
    bbox_inches="tight",
)

fig.savefig(
    OUT / "Figure1_atlas_overview.png",
    dpi=300,
    bbox_inches="tight",
)

plt.close(fig)

print("\nFigure 1 complete.")
print("Saved:")
print(
    OUT
    / "Figure1_atlas_overview.pdf"
)
print(
    OUT
    / "Figure1_atlas_overview.png"
)

print("\nGroup counts:")
print(
    pd.DataFrame({
        "group": groups,
        "samples": [
            sample_counts[g]
            for g in groups
        ],
        "known_patients": [
            patient_counts[g]
            for g in groups
        ],
    }).to_string(index=False)
)
