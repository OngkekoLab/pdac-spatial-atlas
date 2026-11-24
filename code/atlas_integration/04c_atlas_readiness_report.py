#!/usr/bin/env python3

from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(
    "/expanse/lustre/scratch/rchhabra1/temp_project/"
    "PancSpatial/PDAC_lab_handoff/06_ATLAS_INTEGRATION"
)

RESULTS = ROOT / "results"
METADATA = ROOT / "metadata"

HARMONIZATION = METADATA / "atlas_sample_harmonization.csv"
MEMBERSHIP = RESULTS / "atlas_comparison_membership_long.csv"

harm = pd.read_csv(HARMONIZATION)
membership = pd.read_csv(MEMBERSHIP)

# ============================================================
# EXPECTED GROUPS FOR EACH COMPARISON
# ============================================================

expected = {
    "normal_vs_injury": {
        "Normal",
        "CP",
        "T2D",
        "Non_neoplastic_control",
    },
    "injury_vs_panin": {
        "Non_neoplastic_control",
        "PanIN",
    },
    "injury_vs_ipmn": {
        "Non_neoplastic_control",
        "IPMN",
    },
    "panin_vs_ipmn": {
        "PanIN",
        "IPMN",
    },
    "panin_vs_primary_pdac": {
        "PanIN",
        "Primary_PDAC",
    },
    "ipmn_vs_primary_pdac": {
        "IPMN",
        "Primary_PDAC",
    },
    "primary_vs_metastasis": {
        "Primary_PDAC",
        "Metastasis",
    },
}

# Special handling:
# Normal vs injury only needs Normal + at least one injury state.
def comparison_ready(comparison_id, observed_groups):
    observed = set(observed_groups)

    injury_groups = {
        "CP",
        "T2D",
        "Non_neoplastic_control"
    }

    if comparison_id == "normal_vs_injury":
        has_normal = "Normal" in observed
        has_injury = bool(observed.intersection(injury_groups))
        return has_normal and has_injury

    if comparison_id == "injury_vs_panin":
        has_injury = bool(observed.intersection(injury_groups))
        has_panin = "PanIN" in observed
        return has_injury and has_panin

    if comparison_id == "injury_vs_ipmn":
        has_injury = bool(observed.intersection(injury_groups))
        has_ipmn = "IPMN" in observed
        return has_injury and has_ipmn

    needed = expected[comparison_id]
    return needed.issubset(observed)


# ============================================================
# BUILD READINESS REPORT
# ============================================================

rows = []

for comparison_id in expected:

    sub = membership[
        membership["comparison_id"] == comparison_id
    ].copy()

    observed_groups = sorted(
        sub["canonical_atlas_group"]
        .dropna()
        .astype(str)
        .unique()
    )

    n_samples = sub["sample_id"].nunique() if len(sub) else 0
    n_datasets = sub["dataset_id"].nunique() if len(sub) else 0

    ready_groups = comparison_ready(
        comparison_id,
        observed_groups
    )

    # How many samples are QC flagged?
    if len(sub):
        qcf = (
            sub["sensitivity_analysis_flag"]
            .astype(str)
            .str.lower()
            .isin(["true", "1", "yes"])
        )
        n_sensitivity_flagged = int(qcf.sum())
    else:
        n_sensitivity_flagged = 0

    rows.append({
        "comparison_id": comparison_id,
        "observed_groups": ";".join(observed_groups),
        "n_samples": n_samples,
        "n_datasets": n_datasets,
        "n_sensitivity_flagged": n_sensitivity_flagged,
        "both_biological_sides_present": ready_groups,
        "status": (
            "GROUPS_PRESENT__REVIEW_METADATA"
            if ready_groups
            else "NOT_READY__MISSING_COMPARISON_GROUP"
        ),
    })

readiness = pd.DataFrame(rows)

# ============================================================
# ATLAS-WIDE METADATA QC
# ============================================================

def missing_like(series):
    return (
        series.isna()
        | series.astype(str).str.strip().isin([
            "",
            "nan",
            "None",
            "NA",
            "NR",
            "Unknown",
            "Unknown/Not clearly reported",
        ])
    )

qc_rows = []

for dataset_id, sub in harm.groupby("dataset_id"):

    n_samples = sub["sample_id"].nunique()

    n_patient_missing = (
        int(missing_like(sub["patient_id"]).sum())
        if "patient_id" in sub.columns
        else n_samples
    )

    n_treatment_unresolved = (
        int(missing_like(sub["treatment_status"]).sum())
        if "treatment_status" in sub.columns
        else n_samples
    )

    n_preservation_unresolved = (
        int(missing_like(sub["preservation_method"]).sum())
        if "preservation_method" in sub.columns
        else n_samples
    )

    n_qc_flagged = (
        int(
            sub["sensitivity_analysis_flag"]
            .astype(str)
            .str.lower()
            .isin(["true", "1", "yes"])
            .sum()
        )
        if "sensitivity_analysis_flag" in sub.columns
        else 0
    )

    qc_rows.append({
        "dataset_id": dataset_id,
        "n_samples": n_samples,
        "n_missing_patient_id": n_patient_missing,
        "n_unresolved_treatment": n_treatment_unresolved,
        "n_unresolved_preservation": n_preservation_unresolved,
        "n_sensitivity_flagged": n_qc_flagged,
        "metadata_review_needed": (
            n_patient_missing > 0
            or n_treatment_unresolved > 0
            or n_preservation_unresolved > 0
        ),
    })

metadata_qc = pd.DataFrame(qc_rows)

# ============================================================
# GROUP-LEVEL ATLAS INVENTORY
# ============================================================

group_inventory = (
    harm.groupby(
        "canonical_atlas_group",
        dropna=False
    )
    .agg(
        n_samples=("sample_id", "nunique"),
        n_datasets=("dataset_id", "nunique"),
    )
    .reset_index()
)

# ============================================================
# SAVE
# ============================================================

readiness.to_csv(
    RESULTS / "atlas_comparison_readiness.csv",
    index=False
)

metadata_qc.to_csv(
    RESULTS / "atlas_metadata_readiness.csv",
    index=False
)

group_inventory.to_csv(
    RESULTS / "atlas_group_readiness.csv",
    index=False
)

# ============================================================
# REPORT
# ============================================================

print("=" * 80)
print("STEP 4C COMPLETE — ATLAS READINESS REPORT")
print("=" * 80)

print("\nCurrent atlas groups:")
print(group_inventory.to_string(index=False))

print("\nComparison readiness:")
print(readiness.to_string(index=False))

print("\nDataset metadata QC:")
print(metadata_qc.to_string(index=False))

print("\nIMPORTANT:")
print(
    "GROUPS_PRESENT__REVIEW_METADATA does NOT mean statistical analysis "
    "is automatically approved. Patient structure, treatment, preservation, "
    "platform, cohort structure, and repeated samples must still be reviewed."
)
