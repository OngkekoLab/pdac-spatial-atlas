#!/usr/bin/env python3

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(
    "/expanse/lustre/scratch/rchhabra1/temp_project/"
    "PancSpatial/PDAC_lab_handoff"
)

ANALYSIS_ROOT = (
    ROOT
    / "07_ANALYSIS"
    / "05A_COMPOSITION"
    / "results"
)

OUT = (
    ROOT
    / "07_ANALYSIS"
    / "FIGURES"
    / "Figure2"
)

OUT.mkdir(parents=True, exist_ok=True)

# ============================================================
# INPUT
# ============================================================

analysis_unit_path = (
    ANALYSIS_ROOT
    / "atlas_analysis_unit_celltype_composition.csv"
)

if not analysis_unit_path.exists():
    raise FileNotFoundError(
        f"Could not find: {analysis_unit_path}"
    )

df = pd.read_csv(analysis_unit_path)

print("Using:", analysis_unit_path)
print("Shape:", df.shape)
print("Columns:")
print(list(df.columns))

# ============================================================
# FLEXIBLE COLUMN DETECTION
# ============================================================

def first_existing(options):
    for x in options:
        if x in df.columns:
            return x
    return None


dataset_col = first_existing([
    "dataset_id",
    "dataset",
    "cohort",
])

group_col = first_existing([
    "canonical_atlas_group",
    "atlas_group",
    "analysis_group",
    "figure_group",
    "disease_group",
])

cell_col = first_existing([
    "cell_type",
    "celltype",
])

prop_col = first_existing([
    "mean_proportion",
    "proportion",
    "cell_type_proportion",
])

unit_col = first_existing([
    "analysis_unit_id",
    "analysis_unit",
    "unit_id",
])

if dataset_col is None:
    raise ValueError("Could not identify dataset column.")

if group_col is None:
    raise ValueError("Could not identify biological-group column.")

if cell_col is None:
    raise ValueError("Could not identify cell-type column.")

if prop_col is None:
    raise ValueError("Could not identify proportion column.")

if unit_col is None:
    raise ValueError("Could not identify analysis-unit column.")

# ============================================================
# STANDARDIZE GROUP NAMES
# ============================================================

def canonical_group(x):

    x = str(x).strip().lower()

    if x in [
        "normal",
        "healthy_normal",
        "healthy",
        "adjacent",
        "adjacent_normal",
    ]:
        return "Normal"

    if x in [
        "cp",
        "chronic_pancreatitis",
        "chronic pancreatitis",
    ]:
        return "CP"

    if x in [
        "t2d",
        "type 2 diabetes",
        "type_2_diabetes",
    ]:
        return "T2D"

    if x == "panin":
        return "PanIN"

    if x == "ipmn":
        return "IPMN"

    if x in [
        "primary_pdac",
        "primary pdac",
        "pdac",
        "primary",
        "primary_pdac_treatmentnaive",
        "primary_pdac_not_definitely_treated",
    ]:
        return "Primary_PDAC"

    if x in [
        "metastasis",
        "metastatic",
        "metastatic_pdac",
    ]:
        return "Metastasis"

    return str(x)


df["figure_group"] = (
    df[group_col]
    .map(canonical_group)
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

df = df[
    df["figure_group"].isin(groups)
].copy()

# ============================================================
# CELL-TYPE ORDER
# ============================================================

preferred_cell_order = [
    "Acinar",
    "Ductal_Normal",
    "Ductal_Metaplastic",
    "Malignant_Epithelial",
    "Endocrine",
    "Endothelial",
    "Fibroblast_PSC",
    "CAF",
    "Macrophage",
    "Monocyte",
    "Dendritic",
    "T_cell",
    "B_cell",
    "Plasma",
]

observed = list(
    df[cell_col]
    .dropna()
    .unique()
)

cell_types = [
    x
    for x in preferred_cell_order
    if x in observed
]

extra = [
    x
    for x in observed
    if x not in cell_types
]

cell_types += sorted(extra)

print("\nCell types:")
print(cell_types)

# ============================================================
# PANEL A SOURCE DATA:
# GROUP-LEVEL MEAN COMPOSITION
#
# Each analysis unit contributes equally.
# ============================================================

group_heatmap = (
    df
    .groupby(
        ["figure_group", cell_col],
        as_index=False,
    )[prop_col]
    .mean()
    .pivot(
        index="figure_group",
        columns=cell_col,
        values=prop_col,
    )
    .reindex(
        index=groups,
        columns=cell_types,
    )
)

group_heatmap.to_csv(
    OUT / "figure2A_group_mean_composition.csv"
)

# ============================================================
# PANEL B SOURCE DATA:
# DATASET x BIOLOGICAL STATE
#
# Rows remain dataset-state specific so datasets contributing
# multiple biological states do not get collapsed together.
# ============================================================

dataset_state = (
    df
    .groupby(
        [
            dataset_col,
            "figure_group",
            cell_col,
        ],
        as_index=False,
    )[prop_col]
    .mean()
)

dataset_state["dataset_state"] = (
    dataset_state[dataset_col].astype(str)
    + " | "
    + dataset_state["figure_group"].astype(str)
)

dataset_heatmap = (
    dataset_state
    .pivot(
        index="dataset_state",
        columns=cell_col,
        values=prop_col,
    )
    .reindex(columns=cell_types)
)

# order rows biologically, then alphabetically
row_info = (
    dataset_state[
        [
            "dataset_state",
            dataset_col,
            "figure_group",
        ]
    ]
    .drop_duplicates()
)

group_rank = {
    g: i
    for i, g in enumerate(groups)
}

row_info["_rank"] = (
    row_info["figure_group"]
    .map(group_rank)
)

row_info = row_info.sort_values(
    [
        "_rank",
        dataset_col,
    ]
)

dataset_heatmap = dataset_heatmap.reindex(
    row_info["dataset_state"]
)

dataset_heatmap.to_csv(
    OUT / "figure2B_dataset_state_composition.csv"
)

# ------------------------------------------------------------
# Z-score each cell type across dataset-state rows.
#
# This highlights relative enrichment while retaining a raw
# source table separately.
# ------------------------------------------------------------

z = dataset_heatmap.copy()

for c in z.columns:

    vals = z[c]

    sd = vals.std(ddof=0)

    if pd.isna(sd) or sd == 0:
        z[c] = 0
    else:
        z[c] = (
            vals - vals.mean()
        ) / sd

z.to_csv(
    OUT / "figure2B_dataset_state_zscores.csv"
)

# ============================================================
# PANEL C SOURCE DATA:
# FOCUSED CELL TYPES
# ============================================================

focus_cells = [
    "Acinar",
    "CAF",
    "Macrophage",
    "Malignant_Epithelial",
]

focus_cells = [
    c
    for c in focus_cells
    if c in observed
]

focus = df[
    df[cell_col].isin(focus_cells)
].copy()

focus.to_csv(
    OUT / "figure2C_focus_analysis_units.csv",
    index=False,
)

# ============================================================
# FIGURE
# ============================================================

fig = plt.figure(
    figsize=(18, 16)
)

gs = fig.add_gridspec(
    3,
    2,
    height_ratios=[
        0.9,
        1.4,
        1.7,
    ],
    width_ratios=[
        1,
        1,
    ],
    hspace=0.42,
    wspace=0.28,
)

# ============================================================
# PANEL A
# ============================================================

axA = fig.add_subplot(
    gs[0, :]
)

axA.text(
    -0.035,
    1.08,
    "A",
    transform=axA.transAxes,
    fontsize=18,
    fontweight="bold",
)

arrA = group_heatmap.values.astype(float)

imA = axA.imshow(
    arrA,
    aspect="auto",
)

axA.set_xticks(
    np.arange(len(cell_types))
)

axA.set_xticklabels(
    cell_types,
    rotation=45,
    ha="right",
    fontsize=9,
)

axA.set_yticks(
    np.arange(len(groups))
)

axA.set_yticklabels(
    [
        "Normal",
        "Chronic pancreatitis",
        "Type 2 diabetes",
        "PanIN",
        "IPMN",
        "Primary PDAC",
        "Metastasis",
    ],
    fontsize=10,
)

axA.set_title(
    "Mean cell-type composition across pancreatic disease states",
    fontsize=14,
    fontweight="bold",
)

# Annotate values with contrast-aware text color
normA = imA.norm
cmapA = imA.cmap

for i in range(arrA.shape[0]):
    for j in range(arrA.shape[1]):

        val = arrA[i, j]

        if not np.isnan(val):

            rgba = cmapA(normA(val))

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

            axA.text(
                j,
                i,
                f"{val:.2f}",
                ha="center",
                va="center",
                fontsize=6.5,
                color=text_color,
                fontweight="bold",
            )

cbarA = fig.colorbar(
    imA,
    ax=axA,
    fraction=0.018,
    pad=0.015,
)

cbarA.set_label(
    "Mean estimated proportion"
)

# ============================================================
# PANEL B
# ============================================================

axB = fig.add_subplot(
    gs[1, :]
)

axB.text(
    -0.035,
    1.04,
    "B",
    transform=axB.transAxes,
    fontsize=18,
    fontweight="bold",
)

arrB = z.values.astype(float)

imB = axB.imshow(
    arrB,
    aspect="auto",
)

axB.set_xticks(
    np.arange(len(cell_types))
)

axB.set_xticklabels(
    cell_types,
    rotation=45,
    ha="right",
    fontsize=8,
)

axB.set_yticks(
    np.arange(len(z.index))
)

axB.set_yticklabels(
    z.index,
    fontsize=7,
)

axB.set_title(
    "Cohort-specific cellular composition",
    fontsize=14,
    fontweight="bold",
)

cbarB = fig.colorbar(
    imB,
    ax=axB,
    fraction=0.018,
    pad=0.015,
)

cbarB.set_label(
    "Cell-type z-score across cohort-state groups"
)

# ============================================================
# PANEL C:
# FOUR FOCUSED DISTRIBUTION PLOTS
# ============================================================

subgrid = gs[2, :].subgridspec(
    2,
    2,
    hspace=0.46,
    wspace=0.28,
)

rng = np.random.default_rng(20261102)

display_groups = [
    "Normal",
    "CP",
    "T2D",
    "PanIN",
    "IPMN",
    "Primary_PDAC",
    "Metastasis",
]

display_labels = [
    "Normal",
    "CP",
    "T2D",
    "PanIN",
    "IPMN",
    "Primary\nPDAC",
    "Metastasis",
]

for k, cell_type in enumerate(
    focus_cells
):

    ax = fig.add_subplot(
        subgrid[
            k // 2,
            k % 2,
        ]
    )

    if k == 0:
        ax.text(
            -0.13,
            1.12,
            "C",
            transform=ax.transAxes,
            fontsize=18,
            fontweight="bold",
        )

    ct = focus[
        focus[cell_col] == cell_type
    ].copy()

    plot_data = []

    for g in display_groups:

        vals = (
            ct.loc[
                ct["figure_group"] == g,
                prop_col,
            ]
            .dropna()
            .to_numpy()
        )

        plot_data.append(vals)

    # Boxplots
    ax.boxplot(
        plot_data,
        positions=np.arange(
            len(display_groups)
        ),
        widths=0.55,
        showfliers=False,
        patch_artist=False,
    )

    # Individual analysis units
    for x_i, vals in enumerate(
        plot_data
    ):

        if len(vals) == 0:
            continue

        jitter = rng.uniform(
            -0.16,
            0.16,
            size=len(vals),
        )

        ax.scatter(
            np.full(
                len(vals),
                x_i,
            ) + jitter,
            vals,
            s=15,
            alpha=0.65,
        )

    pretty_title = (
        "Malignant epithelial\nreference"
        if cell_type
        == "Malignant_Epithelial"
        else cell_type
    )

    ax.set_title(
        pretty_title,
        fontsize=12,
        fontweight="bold",
    )

    ax.set_xticks(
        np.arange(
            len(display_groups)
        )
    )

    ax.set_xticklabels(
        display_labels,
        rotation=35,
        ha="right",
        fontsize=8,
    )

    ax.set_ylabel(
        "Estimated proportion"
    )

    ax.spines[
        ["top", "right"]
    ].set_visible(False)

# ============================================================
# SAVE
# ============================================================

fig.suptitle(
    "Cellular composition across pancreatic injury, "
    "precursor neoplasia, and PDAC",
    fontsize=18,
    fontweight="bold",
    y=0.995,
)

pdf_path = (
    OUT
    / "Figure2_cell_composition_landscape.pdf"
)

png_path = (
    OUT
    / "Figure2_cell_composition_landscape.png"
)

fig.savefig(
    pdf_path,
    bbox_inches="tight",
)

fig.savefig(
    png_path,
    dpi=300,
    bbox_inches="tight",
)

plt.close(fig)

# ============================================================
# SUMMARY
# ============================================================

print("\nFigure 2 complete.")

print("\nSaved:")
print(pdf_path)
print(png_path)

print(
    "\nAnalysis-unit counts by group:"
)

counts = (
    df[
        [
            "figure_group",
            unit_col,
        ]
    ]
    .drop_duplicates()
    .groupby("figure_group")
    [unit_col]
    .nunique()
    .reindex(groups)
)

print(counts.to_string())

print(
    "\nMean composition for focused cell types:"
)

summary = (
    focus
    .groupby(
        [
            "figure_group",
            cell_col,
        ]
    )[prop_col]
    .mean()
    .unstack()
    .reindex(groups)
)

print(
    summary.round(4).to_string()
)
