#!/usr/bin/env python3

from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(
    "/expanse/lustre/scratch/rchhabra1/temp_project/"
    "PancSpatial/PDAC_lab_handoff/06_ATLAS_INTEGRATION"
)

HARMONIZATION = ROOT / "metadata" / "atlas_sample_harmonization.csv"
OUTDIR = ROOT / "results"
OUTDIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(HARMONIZATION)

required = [
    "dataset_id",
    "sample_id",
    "canonical_atlas_group",
    "treatment_status",
    "include_in_primary_atlas",
    "sensitivity_analysis_flag",
    "inference_unit",
]

missing = [c for c in required if c not in df.columns]
if missing:
    raise ValueError(f"Missing required columns: {missing}")

def norm(x):
    return str(x).strip().lower()

def is_true(x):
    return norm(x) in {"true", "1", "yes"}

def untreated_or_unknown(x):
    s = norm(x)
    return (
        "treatment-naive" in s
        or "treatment naive" in s
        or s in {
            "",
            "nan",
            "none",
            "na",
            "nr",
            "not reported",
            "unknown",
            "unknown/not clearly reported",
        }
    )

def definitely_treated(x):
    s = norm(x)
    return any(k in s for k in [
        "post-neoadjuvant",
        "folfirinox",
        "treatment-refractory",
        "treated",
    ])

# ------------------------------------------------------------
# Base inclusion flags
# ------------------------------------------------------------

df["eligible_primary_atlas"] = df["include_in_primary_atlas"].apply(is_true)

df["eligible_primary_sensitivity"] = (
    df["eligible_primary_atlas"]
    & ~df["sensitivity_analysis_flag"].apply(is_true)
)

# ------------------------------------------------------------
# Biological state flags
# ------------------------------------------------------------

grp = df["canonical_atlas_group"].astype(str)

df["is_normal"] = grp.eq("Normal")
df["is_panin"] = grp.eq("PanIN")
df["is_ipmn"] = grp.eq("IPMN")
df["is_primary_pdac"] = grp.eq("Primary_PDAC")
df["is_metastasis"] = grp.eq("Metastasis")

# Non-neoplastic controls will eventually include CP and T2D.
df["is_non_neoplastic_control"] = grp.isin([
    "CP",
    "T2D",
    "Non_neoplastic_control",
])

# ------------------------------------------------------------
# Treatment flags
# ------------------------------------------------------------

df["definitely_treated"] = df["treatment_status"].apply(definitely_treated)
df["untreated_or_unknown"] = df["treatment_status"].apply(untreated_or_unknown)

df["is_primary_pdac_treatment_naive_or_unknown"] = (
    df["is_primary_pdac"]
    & df["untreated_or_unknown"]
    & ~df["definitely_treated"]
)

df["is_primary_pdac_definitely_treated"] = (
    df["is_primary_pdac"]
    & df["definitely_treated"]
)

# ------------------------------------------------------------
# Comparison eligibility
# ------------------------------------------------------------

base = df["eligible_primary_atlas"]

df["eligible_normal_vs_injury"] = (
    base
    & (
        df["is_normal"]
        | df["is_non_neoplastic_control"]
    )
)

df["eligible_injury_vs_panin"] = (
    base
    & (
        df["is_non_neoplastic_control"]
        | df["is_panin"]
    )
)

df["eligible_injury_vs_ipmn"] = (
    base
    & (
        df["is_non_neoplastic_control"]
        | df["is_ipmn"]
    )
)

df["eligible_panin_vs_ipmn"] = (
    base
    & (
        df["is_panin"]
        | df["is_ipmn"]
    )
)

df["eligible_panin_vs_primary_pdac"] = (
    base
    & (
        df["is_panin"]
        | df["is_primary_pdac_treatment_naive_or_unknown"]
    )
)

df["eligible_ipmn_vs_primary_pdac"] = (
    base
    & (
        df["is_ipmn"]
        | df["is_primary_pdac_treatment_naive_or_unknown"]
    )
)

df["eligible_primary_vs_metastasis"] = (
    base
    & (
        df["is_primary_pdac"]
        | df["is_metastasis"]
    )
)

# ------------------------------------------------------------
# Long-form comparison table
# ------------------------------------------------------------

comparisons = {
    "normal_vs_injury": "eligible_normal_vs_injury",
    "injury_vs_panin": "eligible_injury_vs_panin",
    "injury_vs_ipmn": "eligible_injury_vs_ipmn",
    "panin_vs_ipmn": "eligible_panin_vs_ipmn",
    "panin_vs_primary_pdac": "eligible_panin_vs_primary_pdac",
    "ipmn_vs_primary_pdac": "eligible_ipmn_vs_primary_pdac",
    "primary_vs_metastasis": "eligible_primary_vs_metastasis",
}

rows = []

for comp, col in comparisons.items():
    tmp = df[df[col]].copy()

    for _, r in tmp.iterrows():
        rows.append({
            "comparison_id": comp,
            "dataset_id": r["dataset_id"],
            "sample_id": r["sample_id"],
            "canonical_atlas_group": r["canonical_atlas_group"],
            "treatment_status": r["treatment_status"],
            "inference_unit": r["inference_unit"],
            "sensitivity_analysis_flag": r["sensitivity_analysis_flag"],
        })

long = pd.DataFrame(rows)

# ------------------------------------------------------------
# Comparison inventory
# ------------------------------------------------------------

if len(long):
    inventory = (
        long.groupby(
            ["comparison_id", "canonical_atlas_group"],
            dropna=False
        )
        .agg(
            n_samples=("sample_id", "nunique"),
            n_datasets=("dataset_id", "nunique"),
        )
        .reset_index()
    )
else:
    inventory = pd.DataFrame(
        columns=[
            "comparison_id",
            "canonical_atlas_group",
            "n_samples",
            "n_datasets",
        ]
    )

# ------------------------------------------------------------
# Save
# ------------------------------------------------------------

df.to_csv(
    OUTDIR / "atlas_sample_comparison_eligibility.csv",
    index=False
)

long.to_csv(
    OUTDIR / "atlas_comparison_membership_long.csv",
    index=False
)

inventory.to_csv(
    OUTDIR / "atlas_comparison_inventory.csv",
    index=False
)

print("=" * 80)
print("STEP 4B COMPLETE")
print("=" * 80)

print(f"\nSamples evaluated: {len(df)}")

print("\nCurrent comparison inventory:")
if len(inventory):
    print(inventory.to_string(index=False))
else:
    print("No eligible comparison groups yet.")

print(
    "\nNOTE: Eligibility only organizes samples. "
    "No cross-dataset statistical testing was performed."
)
