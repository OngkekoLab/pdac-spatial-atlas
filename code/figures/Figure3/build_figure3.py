#!/usr/bin/env python3

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(
    "/expanse/lustre/scratch/rchhabra1/temp_project/"
    "PancSpatial/PDAC_lab_handoff"
)

RESULT_ROOT = (
    ROOT
    / "07_ANALYSIS"
    / "05A_COMPOSITION"
    / "results"
)

OUT = (
    ROOT
    / "07_ANALYSIS"
    / "FIGURES"
    / "Figure3"
)

OUT.mkdir(parents=True, exist_ok=True)

# ============================================================
# INPUT SUMMARIES
# ============================================================

inference_path = (
    RESULT_ROOT
    / "targeted_inference"
    / "targeted_cross_cohort_inference.csv"
)

loo_path = (
    RESULT_ROOT
    / "leave_one_cohort_out"
    / "leave_one_cohort_out_summary.csv"
)

inference = pd.read_csv(inference_path)
loo = pd.read_csv(loo_path)

# ============================================================
# COMPARISON DEFINITIONS
# ============================================================

comparisons = {
    "healthy_vs_cp": {
        "group1": "Healthy_Normal",
        "group2": "CP",
        "label1": "Healthy",
        "label2": "CP",
        "cells": [
            "Acinar",
            "CAF",
            "Macrophage",
        ],
    },

    "panin_vs_ipmn": {
        "group1": "PanIN",
        "group2": "IPMN",
        "label1": "PanIN",
        "label2": "IPMN",
        "cells": [
            "Malignant_Epithelial",
            "Macrophage",
        ],
    },

    "panin_vs_pdac_strict_naive": {
        "group1": "PanIN",
        "group2": "Primary_PDAC_TreatmentNaive",
        "label1": "PanIN",
        "label2": "Treatment-naïve\nPDAC",
        "cells": [
            "Malignant_Epithelial",
        ],
    },

    "ipmn_vs_pdac_strict_naive": {
        "group1": "IPMN",
        "group2": "Primary_PDAC_TreatmentNaive",
        "label1": "IPMN",
        "label2": "Treatment-naïve\nPDAC",
        "cells": [
            "CAF",
            "Macrophage",
        ],
    },
}

# ============================================================
# HELPERS
# ============================================================

def first_existing(df, options):
    for x in options:
        if x in df.columns:
            return x
    return None


def load_comparison(comparison_id):

    p = (
        RESULT_ROOT
        / comparison_id
        / f"{comparison_id}_analysis_units.csv"
    )

    if not p.exists():
        raise FileNotFoundError(p)

    x = pd.read_csv(p)

    group_col = first_existing(
        x,
        [
            "comparison_group",
            "analysis_group",
            "group",
        ],
    )

    cell_col = first_existing(
        x,
        [
            "cell_type",
            "celltype",
        ],
    )

    prop_col = first_existing(
        x,
        [
            "mean_proportion",
            "proportion",
            "cell_type_proportion",
        ],
    )

    dataset_col = first_existing(
        x,
        [
            "dataset_id",
            "dataset",
            "cohort",
        ],
    )

    unit_col = first_existing(
        x,
        [
            "analysis_unit_id",
            "analysis_unit",
            "unit_id",
        ],
    )

    required = {
        "group": group_col,
        "cell": cell_col,
        "prop": prop_col,
        "dataset": dataset_col,
        "unit": unit_col,
    }

    missing = [
        k
        for k, v in required.items()
        if v is None
    ]

    if missing:
        raise ValueError(
            f"{comparison_id}: missing columns for {missing}. "
            f"Columns={list(x.columns)}"
        )

    return x, required

ROBUSTNESS_COUNTS = {
    ("healthy_vs_cp", "Acinar"): {
        "agreement": "4/4",
        "loo": "4/4",
    },
    ("healthy_vs_cp", "CAF"): {
        "agreement": "4/4",
        "loo": "4/4",
    },
    ("healthy_vs_cp", "Macrophage"): {
        "agreement": "4/4",
        "loo": "4/4",
    },

    ("panin_vs_ipmn", "Malignant_Epithelial"): {
        "agreement": "6/6",
        "loo": "5/5",
    },
    ("panin_vs_ipmn", "Macrophage"): {
        "agreement": "6/6",
        "loo": "5/5",
    },

    ("panin_vs_pdac_strict_naive", "Malignant_Epithelial"): {
        "agreement": "6/6",
        "loo": "4/4",
    },

    ("ipmn_vs_pdac_strict_naive", "CAF"): {
        "agreement": "9/9",
        "loo": "6/6",
    },
    ("ipmn_vs_pdac_strict_naive", "Macrophage"): {
        "agreement": "9/9",
        "loo": "6/6",
    },
}


def get_annotation(
    comparison_id,
    cell_type,
):

    inf = inference[
        (inference["comparison_id"] == comparison_id)
        & (inference["cell_type"] == cell_type)
    ]

    pieces = []

    if len(inf):

        r = inf.iloc[0]

        diff = r[
            "difference_group2_minus_group1"
        ]

        pieces.append(
            f"Δ={diff:+.3f}"
        )

    counts = ROBUSTNESS_COUNTS.get(
        (comparison_id, cell_type)
    )

    if counts is not None:

        pieces.append(
            f"Agreement={counts['agreement']}"
        )

        pieces.append(
            f"LOO={counts['loo']}"
        )

    return " | ".join(pieces)


marker_cycle = [
    "o",
    "s",
    "^",
    "D",
    "v",
    "P",
    "X",
    "<",
    ">",
    "*",
]

rng = np.random.default_rng(20261102)

# ============================================================
# GENERIC TWO-GROUP PLOT
# ============================================================

def plot_two_group(
    ax,
    comparison_id,
    cell_type,
    panel_letter=None,
):

    cfg = comparisons[
        comparison_id
    ]

    x, cols = load_comparison(
        comparison_id
    )

    group_col = cols["group"]
    cell_col = cols["cell"]
    prop_col = cols["prop"]
    dataset_col = cols["dataset"]
    unit_col = cols["unit"]

    sub = x[
        x[cell_col] == cell_type
    ].copy()

    group1 = cfg["group1"]
    group2 = cfg["group2"]

    vals1 = (
        sub.loc[
            sub[group_col] == group1,
            prop_col,
        ]
        .dropna()
        .to_numpy()
    )

    vals2 = (
        sub.loc[
            sub[group_col] == group2,
            prop_col,
        ]
        .dropna()
        .to_numpy()
    )

    # --------------------------------------------------------
    # Boxplots
    # --------------------------------------------------------

    ax.boxplot(
        [
            vals1,
            vals2,
        ],
        positions=[
            0,
            1,
        ],
        widths=0.48,
        showfliers=False,
        patch_artist=False,
    )

    # --------------------------------------------------------
    # Dataset-aware individual points
    # --------------------------------------------------------

    datasets = sorted(
        sub[dataset_col]
        .dropna()
        .astype(str)
        .unique()
    )

    marker_map = {
        d: marker_cycle[
            i % len(marker_cycle)
        ]
        for i, d in enumerate(datasets)
    }

    for group_index, group_value in enumerate(
        [
            group1,
            group2,
        ]
    ):

        g = sub[
            sub[group_col] == group_value
        ]

        for dataset in datasets:

            d = g[
                g[dataset_col].astype(str)
                == dataset
            ]

            if d.empty:
                continue

            vals = (
                d[prop_col]
                .dropna()
                .to_numpy()
            )

            jitter = rng.uniform(
                -0.13,
                0.13,
                size=len(vals),
            )

            ax.scatter(
                np.full(
                    len(vals),
                    group_index,
                ) + jitter,
                vals,
                marker=marker_map[dataset],
                s=30,
                alpha=0.72,
                label=dataset,
            )

    # --------------------------------------------------------
    # Dataset means
    # --------------------------------------------------------

    for group_index, group_value in enumerate(
        [
            group1,
            group2,
        ]
    ):

        means = (
            sub[
                sub[group_col]
                == group_value
            ]
            .groupby(dataset_col)[prop_col]
            .mean()
        )

        for dataset, val in means.items():

            ax.scatter(
                group_index,
                val,
                marker=marker_map[
                    str(dataset)
                ],
                s=90,
                facecolors="none",
                linewidths=1.6,
            )

    # --------------------------------------------------------
    # Labels
    # --------------------------------------------------------

    if panel_letter:

        ax.text(
            -0.20,
            1.10,
            panel_letter,
            transform=ax.transAxes,
            fontsize=18,
            fontweight="bold",
        )

    pretty = (
        "Malignant epithelial\nreference"
        if cell_type
        == "Malignant_Epithelial"
        else cell_type
    )

    ax.set_title(
        pretty,
        fontsize=11,
        fontweight="bold",
        pad=18,
    )

    ax.set_xticks(
        [
            0,
            1,
        ]
    )

    ax.set_xticklabels(
        [
            cfg["label1"],
            cfg["label2"],
        ],
        fontsize=10,
    )

    ax.set_ylabel(
        "Estimated proportion"
    )

    ax.spines[
        ["top", "right"]
    ].set_visible(False)

    ymin, ymax = ax.get_ylim()
    ax.set_ylim(ymin, ymax + 0.12 * (ymax - ymin))

    annotation = get_annotation(
        comparison_id,
        cell_type,
    )

    ax.text(
        0.5,
        1.015,
        annotation,
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=8,
    )

    # Sample sizes
    n1 = (
        sub[
            sub[group_col] == group1
        ][unit_col]
        .nunique()
    )

    n2 = (
        sub[
            sub[group_col] == group2
        ][unit_col]
        .nunique()
    )

    ax.text(
        0.5,
        -0.22,
        f"n={n1} vs {n2} analysis units",
        transform=ax.transAxes,
        ha="center",
        fontsize=8,
    )


# ============================================================
# BUILD FIGURE
# ============================================================

fig = plt.figure(
    figsize=(15, 14)
)

outer = fig.add_gridspec(
    4,
    1,
    height_ratios=[
        1.0,
        1.0,
        0.9,
        1.0,
    ],
    hspace=0.92,
)

# ------------------------------------------------------------
# PANEL A
# ------------------------------------------------------------

gsA = outer[0].subgridspec(
    1,
    3,
    wspace=0.34,
)

for i, cell in enumerate(
    comparisons[
        "healthy_vs_cp"
    ]["cells"]
):

    ax = fig.add_subplot(
        gsA[0, i]
    )

    plot_two_group(
        ax,
        "healthy_vs_cp",
        cell,
        panel_letter=(
            "A"
            if i == 0
            else None
        ),
    )


# ------------------------------------------------------------
# PANEL B
# ------------------------------------------------------------

gsB = outer[1].subgridspec(
    1,
    2,
    wspace=0.35,
)

for i, cell in enumerate(
    comparisons[
        "panin_vs_ipmn"
    ]["cells"]
):

    ax = fig.add_subplot(
        gsB[0, i]
    )

    plot_two_group(
        ax,
        "panin_vs_ipmn",
        cell,
        panel_letter=(
            "B"
            if i == 0
            else None
        ),
    )


# ------------------------------------------------------------
# PANEL C
# ------------------------------------------------------------

gsC = outer[2].subgridspec(
    1,
    3,
    width_ratios=[0.7, 1.6, 0.7],
)

axC = fig.add_subplot(
    gsC[0, 1]
)

plot_two_group(
    axC,
    "panin_vs_pdac_strict_naive",
    "Malignant_Epithelial",
    panel_letter="C",
)


# ------------------------------------------------------------
# PANEL D
# ------------------------------------------------------------

gsD = outer[3].subgridspec(
    1,
    2,
    wspace=0.35,
)

for i, cell in enumerate(
    comparisons[
        "ipmn_vs_pdac_strict_naive"
    ]["cells"]
):

    ax = fig.add_subplot(
        gsD[0, i]
    )

    plot_two_group(
        ax,
        "ipmn_vs_pdac_strict_naive",
        cell,
        panel_letter=(
            "D"
            if i == 0
            else None
        ),
    )


# ============================================================
# TITLE
# ============================================================

fig.suptitle(
    "Cellular remodeling across pancreatic injury, precursor neoplasia, and invasive PDAC",
    fontsize=18,
    fontweight="bold",
    y=0.995,
)

# ============================================================
# SAVE
# ============================================================

pdf_path = (
    OUT
    / "Figure3_targeted_composition_results.pdf"
)

png_path = (
    OUT
    / "Figure3_targeted_composition_results.png"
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

print("\nFigure 3 complete.")
print("Saved:")
print(pdf_path)
print(png_path)

# ============================================================
# SOURCE DATA TABLE
# ============================================================

source_rows = []

for comparison_id, cfg in comparisons.items():

    x, cols = load_comparison(
        comparison_id
    )

    for cell in cfg["cells"]:

        sub = x[
            x[cols["cell"]] == cell
        ].copy()

        for _, r in sub.iterrows():

            source_rows.append({
                "comparison_id":
                    comparison_id,

                "cell_type":
                    cell,

                "comparison_group":
                    r[
                        cols["group"]
                    ],

                "dataset_id":
                    r[
                        cols["dataset"]
                    ],

                "analysis_unit_id":
                    r[
                        cols["unit"]
                    ],

                "mean_proportion":
                    r[
                        cols["prop"]
                    ],
            })

pd.DataFrame(
    source_rows
).to_csv(
    OUT
    / "Figure3_source_data.csv",
    index=False,
)

print(
    OUT
    / "Figure3_source_data.csv"
)

summary_rows = []

for (comparison_id, cell_type), counts in ROBUSTNESS_COUNTS.items():

    inf = inference[
        (inference["comparison_id"] == comparison_id)
        & (inference["cell_type"] == cell_type)
    ]

    if len(inf):

        r = inf.iloc[0]

        summary_rows.append({
            "comparison_id": comparison_id,
            "cell_type": cell_type,
            "difference_group2_minus_group1":
                r["difference_group2_minus_group1"],
            "directional_agreement":
                counts["agreement"],
            "leave_one_cohort_out":
                counts["loo"],
        })

pd.DataFrame(
    summary_rows
).to_csv(
    OUT / "Figure3_summary_statistics.csv",
    index=False,
)

print(
    OUT / "Figure3_summary_statistics.csv"
)

# ============================================================
# FIGURE 3 SUMMARY STATISTICS
# ============================================================

summary_rows = [
    {
        "comparison": "Healthy vs CP",
        "cell_type": "Acinar",
        "n_group1": 17,
        "n_group2": 3,
        "difference_group2_minus_group1": -0.257347,
        "exact_two_sided_permutation_p": 0.20,
        "directional_agreement_n": 4,
        "directional_agreement_total": 4,
        "leave_one_cohort_out_n": 4,
        "leave_one_cohort_out_total": 4,
    },
    {
        "comparison": "Healthy vs CP",
        "cell_type": "CAF",
        "n_group1": 17,
        "n_group2": 3,
        "difference_group2_minus_group1": 0.166093,
        "exact_two_sided_permutation_p": 0.20,
        "directional_agreement_n": 4,
        "directional_agreement_total": 4,
        "leave_one_cohort_out_n": 4,
        "leave_one_cohort_out_total": 4,
    },
    {
        "comparison": "Healthy vs CP",
        "cell_type": "Macrophage",
        "n_group1": 17,
        "n_group2": 3,
        "difference_group2_minus_group1": 0.084590,
        "exact_two_sided_permutation_p": 0.20,
        "directional_agreement_n": 4,
        "directional_agreement_total": 4,
        "leave_one_cohort_out_n": 4,
        "leave_one_cohort_out_total": 4,
    },
    {
        "comparison": "PanIN vs IPMN",
        "cell_type": "Malignant_Epithelial",
        "n_group1": 15,
        "n_group2": 21,
        "difference_group2_minus_group1": 0.134805,
        "exact_two_sided_permutation_p": 0.20,
        "directional_agreement_n": 6,
        "directional_agreement_total": 6,
        "leave_one_cohort_out_n": 5,
        "leave_one_cohort_out_total": 5,
    },
    {
        "comparison": "PanIN vs IPMN",
        "cell_type": "Macrophage",
        "n_group1": 15,
        "n_group2": 21,
        "difference_group2_minus_group1": -0.044296,
        "exact_two_sided_permutation_p": 0.10,
        "directional_agreement_n": 6,
        "directional_agreement_total": 6,
        "leave_one_cohort_out_n": 5,
        "leave_one_cohort_out_total": 5,
    },
    {
        "comparison": "PanIN vs treatment-naive PDAC",
        "cell_type": "Malignant_Epithelial",
        "n_group1": 15,
        "n_group2": 16,
        "difference_group2_minus_group1": 0.157599,
        "exact_two_sided_permutation_p": 0.10,
        "directional_agreement_n": 6,
        "directional_agreement_total": 6,
        "leave_one_cohort_out_n": 4,
        "leave_one_cohort_out_total": 4,
    },
    {
        "comparison": "IPMN vs treatment-naive PDAC",
        "cell_type": "CAF",
        "n_group1": 21,
        "n_group2": 16,
        "difference_group2_minus_group1": 0.117899,
        "exact_two_sided_permutation_p": 0.10,
        "directional_agreement_n": 9,
        "directional_agreement_total": 9,
        "leave_one_cohort_out_n": 6,
        "leave_one_cohort_out_total": 6,
    },
    {
        "comparison": "IPMN vs treatment-naive PDAC",
        "cell_type": "Macrophage",
        "n_group1": 21,
        "n_group2": 16,
        "difference_group2_minus_group1": 0.068381,
        "exact_two_sided_permutation_p": 0.10,
        "directional_agreement_n": 9,
        "directional_agreement_total": 9,
        "leave_one_cohort_out_n": 6,
        "leave_one_cohort_out_total": 6,
    },
]

summary_df = pd.DataFrame(summary_rows)

summary_path = (
    OUT
    / "Figure3_summary_statistics.csv"
)

summary_df.to_csv(
    summary_path,
    index=False,
)

print("\nFigure 3 summary statistics saved:")
print(summary_path)
