#!/usr/bin/env python3

from pathlib import Path
import re
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

ROOT = Path(
    "/expanse/lustre/scratch/rchhabra1/temp_project/"
    "PancSpatial/PDAC_lab_handoff"
)

EFFECTS = (
    ROOT /
    "07_ANALYSIS/06_SPATIAL_NEIGHBORHOODS/results/"
    "full_spatial/full_spatial_neighborhood_effects.csv"
)

META = (
    ROOT /
    "06_ATLAS_INTEGRATION/frozen/PDAC_ATLAS_V1/"
    "atlas_sample_harmonization.csv"
)

OUT = (
    ROOT /
    "07_ANALYSIS/06_SPATIAL_NEIGHBORHOODS/results/"
    "disease_comparisons/spatial_radius_sensitivity.csv"
)


def norm(x):
    if pd.isna(x):
        return ""
    x = str(x).strip().lower()
    return re.sub(r"[^a-z0-9]+", "_", x).strip("_")


def to_bool(x):
    if isinstance(x, bool):
        return x
    return norm(x) in {"true", "1", "yes", "y"}


def group_name(row):

    group = norm(row["canonical_atlas_group"])
    subtype = norm(row["normal_subtype"])
    treatment = norm(row["treatment_status"])

    if group == "normal":
        if subtype == "healthy":
            return "Healthy"
        return "Other_Normal"

    if group in {"cp", "chronic_pancreatitis"}:
        return "CP"

    if group == "panin":
        return "PanIN"

    if group == "ipmn":
        return "IPMN"

    if group in {"primary_pdac", "pdac", "primary"}:
        if "treatment_naive" in treatment or treatment == "naive":
            return "Primary_PDAC_TreatmentNaive"
        return "Other_PDAC"

    return str(row["canonical_atlas_group"])


def unit_id(row):

    patient = str(row.get("patient_id", "")).strip()

    if patient and norm(patient) not in {
        "", "nan", "na", "none", "unknown", "not_available"
    }:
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


effects = pd.read_csv(EFFECTS)
meta = pd.read_csv(META)

df = effects.merge(
    meta,
    on=["dataset_id", "sample_id"],
    how="inner",
    validate="many_to_one"
)

df["include_primary"] = (
    df["include_in_primary_atlas"].map(to_bool)
)

df = df[df["include_primary"]].copy()

df["analysis_group"] = df.apply(
    group_name,
    axis=1
)

df["analysis_unit_id"] = df.apply(
    unit_id,
    axis=1
)


# Patient/analysis-unit aggregation separately at each radius
unit = (
    df.groupby(
        [
            "radius_multiplier",
            "dataset_id",
            "analysis_unit_id",
            "analysis_group",
            "metric"
        ]
    )
    .agg(
        log2_enrichment=("log2_enrichment", "mean")
    )
    .reset_index()
)


comparisons = [
    ("healthy_vs_cp",
     "Healthy",
     "CP"),

    ("panin_vs_ipmn",
     "PanIN",
     "IPMN"),

    ("panin_vs_pdac_strict_naive",
     "PanIN",
     "Primary_PDAC_TreatmentNaive"),

    ("ipmn_vs_pdac_strict_naive",
     "IPMN",
     "Primary_PDAC_TreatmentNaive"),
]


rows = []

for comp, g1, g2 in comparisons:

    for metric in sorted(unit["metric"].unique()):

        for radius in sorted(unit["radius_multiplier"].unique()):

            s = unit[
                (unit["radius_multiplier"] == radius) &
                (unit["metric"] == metric)
            ]

            x = (
                s[s["analysis_group"] == g1]
                ["log2_enrichment"]
                .dropna()
                .to_numpy()
            )

            y = (
                s[s["analysis_group"] == g2]
                ["log2_enrichment"]
                .dropna()
                .to_numpy()
            )

            if len(x) and len(y):

                med1 = float(np.median(x))
                med2 = float(np.median(y))
                delta = med2 - med1

                p = mannwhitneyu(
                    x,
                    y,
                    alternative="two-sided",
                    method="auto"
                ).pvalue

            else:

                med1 = np.nan
                med2 = np.nan
                delta = np.nan
                p = np.nan

            rows.append({
                "comparison_id": comp,
                "metric": metric,
                "radius_multiplier": radius,
                "n_group1": len(x),
                "n_group2": len(y),
                "group1_median_log2": med1,
                "group2_median_log2": med2,
                "delta_group2_minus_group1": delta,
                "mannwhitney_p": p
            })


out = pd.DataFrame(rows)

out.to_csv(
    OUT,
    index=False
)

print()
print("=" * 115)
print("RADIUS SENSITIVITY")
print("=" * 115)

print(
    out.to_string(index=False)
)

print()
print("Saved:")
print(OUT)
