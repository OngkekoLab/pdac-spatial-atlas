#!/usr/bin/env python3

from pathlib import Path
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu

# ============================================================
# PATHS
# ============================================================

ROOT = Path(
    "/expanse/lustre/scratch/rchhabra1/temp_project/"
    "PancSpatial/PDAC_lab_handoff"
)

DISEASE_DIR = (
    ROOT
    / "07_ANALYSIS"
    / "06_SPATIAL_NEIGHBORHOODS"
    / "results"
    / "disease_comparisons"
)

UNIT_FILE = DISEASE_DIR / "spatial_analysis_unit_effects.csv"
CONTRAST_FILE = DISEASE_DIR / "spatial_primary_contrasts.csv"

MULTISCALE_FILE = Path(
    "/home/rchhabra1/pdac_multiscale_sensitivity/"
    "full_spatial_neighborhood_effects.csv"
)

META_FILE = (
    ROOT
    / "06_ATLAS_INTEGRATION"
    / "frozen"
    / "PDAC_ATLAS_V1"
    / "atlas_sample_harmonization.csv"
)

OUT = Path(
    "/expanse/lustre/scratch/rchhabra1/temp_project/"
    "PancSpatial/PDAC_lab_handoff/"
    "07_ANALYSIS/FIGURES/Figure4"
)
OUT.mkdir(parents=True, exist_ok=True)

# ============================================================
# STYLE
# ============================================================

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

GROUP_ORDER = [
    "Healthy",
    "CP",
    "PanIN",
    "IPMN",
    "Primary_PDAC_TreatmentNaive",
]

GROUP_LABELS = {
    "Healthy": "Healthy",
    "CP": "CP",
    "PanIN": "PanIN",
    "IPMN": "IPMN",
    "Primary_PDAC_TreatmentNaive": "Treatment-naïve\nPDAC",
}

# ============================================================
# LOAD PRIMARY RESULTS
# ============================================================

unit = pd.read_csv(UNIT_FILE)
contrasts = pd.read_csv(CONTRAST_FILE)

unit = unit[
    unit["analysis_group"].isin(GROUP_ORDER)
].copy()

# ============================================================
# HELPERS
# ============================================================

def draw_distribution(ax, metric, title):

    sub = unit[
        unit["metric"] == metric
    ].copy()

    rng = np.random.default_rng(20261107)

    for i, group in enumerate(GROUP_ORDER):

        vals = (
            sub.loc[
                sub["analysis_group"] == group,
                "mean_log2_enrichment",
            ]
            .dropna()
            .astype(float)
            .to_numpy()
        )

        if len(vals) == 0:
            continue

        jitter = rng.normal(
            0,
            0.045,
            len(vals),
        )

        ax.scatter(
            np.full(len(vals), i) + jitter,
            vals,
            s=28,
            alpha=0.72,
            edgecolor="black",
            linewidth=0.35,
            zorder=3,
        )

        q1, med, q3 = np.percentile(
            vals,
            [25, 50, 75]
        )

        # IQR
        ax.vlines(
            i,
            q1,
            q3,
            linewidth=2.0,
            color="black",
            zorder=4,
        )

        # Median
        ax.hlines(
            med,
            i - 0.11,
            i + 0.11,
            linewidth=2.4,
            color="black",
            zorder=5,
        )

    ax.axhline(
        0,
        linestyle="--",
        linewidth=1,
        color="0.45",
        alpha=0.8,
        zorder=1,
    )

    ax.set_xticks(
        range(len(GROUP_ORDER))
    )

    ax.set_xticklabels(
        [GROUP_LABELS[x] for x in GROUP_ORDER]
    )

    ax.set_ylabel(
        "Log$_2$ spatial enrichment"
    )

    ax.set_title(
        title,
        loc="left",
        fontweight="bold",
    )

    ax.text(
        0.99,
        0.02,
        "0 = random mixing",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=7,
        color="0.35",
    )


def norm(x):

    if pd.isna(x):
        return ""

    return re.sub(
        r"[^a-z0-9]+",
        "_",
        str(x).strip().lower(),
    ).strip("_")


def to_bool(x):

    if isinstance(x, bool):
        return x

    return norm(x) in {
        "true",
        "1",
        "yes",
        "y",
    }


def analysis_group(row):

    g = norm(
        row["canonical_atlas_group"]
    )

    subtype = norm(
        row["normal_subtype"]
    )

    treatment = norm(
        row["treatment_status"]
    )

    if g == "normal":
        return (
            "Healthy"
            if subtype == "healthy"
            else "Other_Normal"
        )

    if g in {
        "cp",
        "chronic_pancreatitis",
    }:
        return "CP"

    if g == "panin":
        return "PanIN"

    if g == "ipmn":
        return "IPMN"

    if g in {
        "primary_pdac",
        "pdac",
        "primary",
    }:

        if (
            "treatment_naive" in treatment
            or treatment == "naive"
        ):
            return "Primary_PDAC_TreatmentNaive"

        return "Other_PDAC"

    return str(
        row["canonical_atlas_group"]
    )


def analysis_unit(row):

    patient = str(
        row.get(
            "patient_id",
            "",
        )
    ).strip()

    invalid = {
        "",
        "nan",
        "na",
        "none",
        "unknown",
        "not_available",
    }

    if (
        patient
        and norm(patient) not in invalid
    ):
        return (
            str(row["dataset_id"])
            + "::PATIENT::"
            + patient
        )

    return (
        str(row["dataset_id"])
        + "::SAMPLE::"
        + str(row["sample_id"])
    )


# ============================================================
# MULTISCALE DATA
# ============================================================

multi = pd.read_csv(
    MULTISCALE_FILE
)

meta = pd.read_csv(
    META_FILE
)

multi = multi.merge(
    meta,
    on=[
        "dataset_id",
        "sample_id",
    ],
    how="inner",
    validate="many_to_one",
)

multi = multi[
    multi[
        "include_in_primary_atlas"
    ].map(to_bool)
].copy()

multi["analysis_group"] = (
    multi.apply(
        analysis_group,
        axis=1,
    )
)

multi["analysis_unit_id"] = (
    multi.apply(
        analysis_unit,
        axis=1,
    )
)

multi_unit = (
    multi.groupby([
        "radius_multiplier",
        "dataset_id",
        "analysis_unit_id",
        "analysis_group",
        "metric",
    ])
    .agg(
        log2_enrichment=(
            "log2_enrichment",
            "mean",
        )
    )
    .reset_index()
)

# ============================================================
# FIGURE
# ============================================================

fig, axes = plt.subplots(
    2,
    2,
    figsize=(10.4, 7.0),
)

axA, axB = axes[0]
axC, axD = axes[1]

fig.subplots_adjust(
    left=0.10,
    right=0.98,
    bottom=0.12,
    top=0.90,
    wspace=0.32,
    hspace=0.42,
)

# ============================================================
# PANEL A
# ============================================================

draw_distribution(
    axA,
    "epithelial_myeloid",
    "A   Epithelial–myeloid spatial organization",
)

primary_myeloid = contrasts[
    (
        contrasts["comparison_id"]
        == "panin_vs_pdac_strict_naive"
    )
    &
    (
        contrasts["metric"]
        == "epithelial_myeloid"
    )
].iloc[0]

delta = (
    primary_myeloid[
        "delta_median_group2_minus_group1"
    ]
)

pval = (
    primary_myeloid[
        "mannwhitney_p"
    ]
)

axA.text(
    0.97,
    0.90,
    (
        "PanIN vs treatment-naïve PDAC\n"
        f"Δ = {delta:.3f}, P = {pval:.3g}\n"
        "Direction: 100%; LOO: 4/4"
    ),
    transform=axA.transAxes,
    ha="right",
    va="top",
    fontsize=7.4,
    bbox=dict(
        boxstyle="round,pad=0.25",
        facecolor="white",
        edgecolor="0.75",
        linewidth=0.6,
        alpha=0.95,
    ),
)

# ============================================================
# PANEL B
# ============================================================

draw_distribution(
    axB,
    "epithelial_CAF",
    "B   Epithelial–CAF spatial organization",
)

# ============================================================
# PANEL C
# ============================================================

contrast_order = [
    "healthy_vs_cp",
    "panin_vs_ipmn",
    "panin_vs_pdac_strict_naive",
    "ipmn_vs_pdac_strict_naive",
]

contrast_labels = {
    "healthy_vs_cp":
        "Healthy → CP",

    "panin_vs_ipmn":
        "PanIN → IPMN",

    "panin_vs_pdac_strict_naive":
        "PanIN → treatment-naïve PDAC",

    "ipmn_vs_pdac_strict_naive":
        "IPMN → treatment-naïve PDAC",
}

metric_labels = {
    "epithelial_CAF":
        "Epithelial–CAF",

    "epithelial_myeloid":
        "Epithelial–myeloid",
}

metric_offsets = {
    "epithelial_CAF": -0.10,
    "epithelial_myeloid": 0.10,
}

for metric in [
    "epithelial_CAF",
    "epithelial_myeloid",
]:

    sub = (
        contrasts[
            contrasts["metric"] == metric
        ]
        .set_index(
            "comparison_id"
        )
    )

    xs = []
    ys = []

    for i, comp in enumerate(
        contrast_order
    ):

        xs.append(
            float(
                sub.loc[
                    comp,
                    "delta_median_group2_minus_group1",
                ]
            )
        )

        ys.append(
            i
            + metric_offsets[metric]
        )

    axC.scatter(
        xs,
        ys,
        s=48,
        label=metric_labels[metric],
        zorder=3,
    )

axC.axvline(
    0,
    color="0.35",
    linestyle="--",
    linewidth=1,
)

axC.set_yticks(
    range(len(contrast_order))
)

axC.set_yticklabels(
    [
        contrast_labels[x]
        for x in contrast_order
    ]
)

axC.invert_yaxis()

axC.set_xlabel(
    "Δ median log$_2$ enrichment\n(group 2 − group 1)"
)

axC.set_title(
    "C   Spatial effect sizes across primary contrasts",
    loc="left",
    fontweight="bold",
)

axC.legend(
    frameon=False,
    loc="upper right",
    bbox_to_anchor=(1.00, 1.02),
)

axC.text(
    0.02,
    0.03,
    "← lower spatial association in group 2",
    transform=axC.transAxes,
    ha="left",
    va="bottom",
    fontsize=7,
    color="0.35",
)

# ============================================================
# PANEL D
# ============================================================

radii = [
    1.35,
    1.80,
    2.10,
]

metric_results = {}

for metric in [
    "epithelial_myeloid",
    "epithelial_CAF",
]:

    deltas = []
    pvals = []

    for radius in radii:

        s = multi_unit[
            np.isclose(
                multi_unit[
                    "radius_multiplier"
                ],
                radius,
            )
            &
            (
                multi_unit["metric"]
                == metric
            )
        ]

        panin = (
            s.loc[
                s["analysis_group"]
                == "PanIN",
                "log2_enrichment",
            ]
            .dropna()
            .to_numpy()
        )

        pdac = (
            s.loc[
                s["analysis_group"]
                ==
                "Primary_PDAC_TreatmentNaive",
                "log2_enrichment",
            ]
            .dropna()
            .to_numpy()
        )

        delta_radius = (
            np.median(pdac)
            -
            np.median(panin)
        )

        p_radius = mannwhitneyu(
            panin,
            pdac,
            alternative="two-sided",
            method="auto",
        ).pvalue

        deltas.append(
            delta_radius
        )

        pvals.append(
            p_radius
        )

    metric_results[metric] = {
        "delta": deltas,
        "p": pvals,
    }

    axD.plot(
        radii,
        deltas,
        marker="o",
        linewidth=1.8,
        markersize=5.5,
        label=metric_labels[metric],
    )

# p-value annotations for primary myeloid effect
for x, y, p in zip(
    radii,
    metric_results[
        "epithelial_myeloid"
    ]["delta"],
    metric_results[
        "epithelial_myeloid"
    ]["p"],
):

    axD.annotate(
        f"P={p:.3g}",
        xy=(x, y),
        xytext=(0, -20),
        textcoords="offset points",
        ha="center",
        va="top",
        fontsize=7,
    )

axD.axhline(
    0,
    color="0.35",
    linestyle="--",
    linewidth=1,
)

axD.set_xticks(
    radii
)

axD.set_xlim(
    1.25,
    2.20,
)

axD.set_ylim(
    -0.215,
    0.020,
)

axD.set_xlabel(
    "Neighborhood radius × median nearest-neighbor distance"
)

axD.set_ylabel(
    "PanIN → treatment-naïve PDAC\n"
    "Δ median log$_2$ enrichment"
)

axD.set_title(
    "D   Multiscale robustness",
    loc="left",
    fontweight="bold",
)

axD.legend(
    frameon=False,
    loc="upper right",
    bbox_to_anchor=(0.98, 0.94),
)

# ============================================================
# OVERALL TITLE
# ============================================================

fig.suptitle(
    (
        "Spatial neighborhood organization across pancreatic disease states"
    ),
    fontsize=13,
    fontweight="bold",
    y=0.965,
)

# ============================================================
# SAVE
# ============================================================

png = (
    OUT
    / "Figure4_spatial_neighborhoods.png"
)

pdf = (
    OUT
    / "Figure4_spatial_neighborhoods.pdf"
)

svg = (
    OUT
    / "Figure4_spatial_neighborhoods.svg"
)

fig.savefig(
    png,
    dpi=400,
    bbox_inches="tight",
)

fig.savefig(
    pdf,
    bbox_inches="tight",
)

fig.savefig(
    svg,
    bbox_inches="tight",
)

plt.close(fig)

print("Saved:")
print(png)
print(pdf)
print(svg)
