#!/usr/bin/env python3

from pathlib import Path
import numpy as np
import pandas as pd

# ============================================================
# PATHS
# ============================================================

ROOT = Path(
    "/expanse/lustre/scratch/rchhabra1/temp_project/"
    "PancSpatial/PDAC_lab_handoff"
)

ATLAS = ROOT / "06_ATLAS_INTEGRATION" / "frozen" / "PDAC_ATLAS_V1"

SAMPLE_MASTER = ATLAS / "atlas_sample_celltype_master.csv"
HARMONIZATION = ATLAS / "atlas_sample_harmonization.csv"

OUT = ROOT / "07_ANALYSIS" / "05A_COMPOSITION" / "results"
OUT.mkdir(parents=True, exist_ok=True)

# ============================================================
# LOAD
# ============================================================

samples = pd.read_csv(SAMPLE_MASTER)
harm = pd.read_csv(HARMONIZATION)

print("=" * 90)
print("STEP 5A — COMPOSITION DESCRIPTIVE ANALYSIS")
print("=" * 90)

print(f"\nSample-celltype rows: {len(samples):,}")
print(f"Harmonization rows:  {len(harm):,}")

# ============================================================
# PREPARE SAMPLE METADATA
# ============================================================

meta_cols = [
    "dataset_id",
    "sample_id",
    "canonical_atlas_group",
    "normal_subtype",
    "treatment_status",
    "preservation_method",
    "atlas_role",
    "include_in_primary_atlas",
    "sensitivity_analysis_flag",
    "inference_unit",
]

available_meta_cols = [c for c in meta_cols if c in harm.columns]

meta = (
    harm[available_meta_cols]
    .drop_duplicates(subset=["dataset_id", "sample_id"])
    .copy()
)

df = samples.merge(
    meta,
    on=["dataset_id", "sample_id"],
    how="left",
    validate="many_to_one",
)

# ============================================================
# HELPERS
# ============================================================

MISSING_PATIENT = {
    "",
    "nan",
    "none",
    "na",
    "unknown",
    "not reported",
}

def has_patient_id(x):
    if pd.isna(x):
        return False
    return str(x).strip().lower() not in MISSING_PATIENT

def truthy(x):
    return str(x).strip().lower() in {"true", "1", "yes"}

def definitely_treated(x):
    s = str(x).strip().lower()

    treated_terms = [
        "post_neoadjuvant",
        "post-neoadjuvant",
        "folfirinox",
        "treatment-refractory",
        "previously treated",
        "treated",
    ]

    return any(term in s for term in treated_terms)

def confirmed_treatment_naive(x):
    s = str(x).strip().lower()

    return s in {
        "treatment-naive",
        "treatment naive",
        "treatment_naive",
    }

# ============================================================
# FILTER TO PRIMARY ATLAS
# ============================================================

if "include_in_primary_atlas" in df.columns:
    keep = df["include_in_primary_atlas"].apply(truthy)
    df = df[keep].copy()

# ============================================================
# CONSTRUCT ANALYSIS UNIT
# ============================================================

df["patient_id_known"] = df["patient_id"].apply(has_patient_id)

# Biological state must remain in the unit ID because the same patient
# may contribute primary tumor and metastasis.
df["analysis_unit_id"] = np.where(
    df["patient_id_known"],
    (
        df["dataset_id"].astype(str)
        + "::PATIENT::"
        + df["patient_id"].astype(str)
        + "::"
        + df["canonical_atlas_group"].astype(str)
    ),
    (
        df["dataset_id"].astype(str)
        + "::SAMPLE::"
        + df["sample_id"].astype(str)
        + "::"
        + df["canonical_atlas_group"].astype(str)
    ),
)

df["analysis_unit_type"] = np.where(
    df["patient_id_known"],
    "patient",
    "sample",
)

# ============================================================
# AGGREGATE REPEATED SLIDES
# ============================================================

group_cols = [
    "analysis_unit_id",
    "analysis_unit_type",
    "dataset_id",
    "patient_id",
    "canonical_atlas_group",
    "cell_type",
]

unit = (
    df.groupby(group_cols, dropna=False)
    .agg(
        n_spatial_samples=("sample_id", "nunique"),
        mean_proportion=("mean_proportion", "mean"),
        median_proportion=("median_proportion", "median"),
        mean_abundance=("mean_abundance", "mean"),
        median_abundance=("median_abundance", "median"),
        any_sensitivity_flag=(
            "sensitivity_analysis_flag",
            lambda x: any(truthy(v) for v in x)
        ),
    )
    .reset_index()
)

# Add analysis-unit metadata.
unit_meta = (
    df.groupby(
        [
            "analysis_unit_id",
            "analysis_unit_type",
            "dataset_id",
            "canonical_atlas_group",
        ],
        dropna=False,
    )
    .agg(
        patient_id=(
            "patient_id",
            lambda x: next(
                (
                    str(v)
                    for v in x
                    if has_patient_id(v)
                ),
                np.nan,
            ),
        ),
        normal_subtype=(
            "normal_subtype",
            lambda x: ";".join(
                sorted({
                    str(v)
                    for v in x
                    if pd.notna(v) and str(v).strip()
                })
            ),
        ),
        treatment_status=(
            "treatment_status",
            lambda x: ";".join(
                sorted({
                    str(v)
                    for v in x
                    if pd.notna(v) and str(v).strip()
                })
            ),
        ),
        preservation_method=(
            "preservation_method",
            lambda x: ";".join(
                sorted({
                    str(v)
                    for v in x
                    if pd.notna(v) and str(v).strip()
                })
            ),
        ),
    )
    .reset_index()
)

# Avoid duplicate patient_id from aggregation table.
unit = unit.drop(columns=["patient_id"], errors="ignore")

unit = unit.merge(
    unit_meta,
    on=[
        "analysis_unit_id",
        "analysis_unit_type",
        "dataset_id",
        "canonical_atlas_group",
    ],
    how="left",
    validate="many_to_one",
)

# ============================================================
# SPECIAL ANALYSIS FLAGS
# ============================================================

unit["healthy_normal"] = (
    (unit["canonical_atlas_group"] == "Normal")
    & unit["normal_subtype"].str.contains(
        "Healthy",
        case=False,
        na=False,
    )
)

unit["adjacent_normal"] = (
    (unit["canonical_atlas_group"] == "Normal")
    & unit["normal_subtype"].str.contains(
        "Adjacent",
        case=False,
        na=False,
    )
)

unit["confirmed_treatment_naive_pdac"] = (
    (unit["canonical_atlas_group"] == "Primary_PDAC")
    & unit["treatment_status"].apply(confirmed_treatment_naive)
)

unit["definitely_treated_pdac"] = (
    (unit["canonical_atlas_group"] == "Primary_PDAC")
    & unit["treatment_status"].apply(definitely_treated)
)

unit["pdac_not_definitely_treated"] = (
    (unit["canonical_atlas_group"] == "Primary_PDAC")
    & ~unit["definitely_treated_pdac"]
)

# ============================================================
# SAVE MASTER ANALYSIS-UNIT TABLE
# ============================================================

unit.to_csv(
    OUT / "atlas_analysis_unit_celltype_composition.csv",
    index=False,
)

# ============================================================
# DEFINE COMPARISONS
# ============================================================

comparisons = {
    "healthy_vs_cp": {
        "group1_name": "Healthy_Normal",
        "group2_name": "CP",
        "group1_mask": unit["healthy_normal"],
        "group2_mask": unit["canonical_atlas_group"].eq("CP"),
        "note": "Primary inflammatory injury-control comparison",
    },

    "healthy_vs_t2d": {
        "group1_name": "Healthy_Normal",
        "group2_name": "T2D",
        "group1_mask": unit["healthy_normal"],
        "group2_mask": unit["canonical_atlas_group"].eq("T2D"),
        "note": "Metabolic non-neoplastic control comparison",
    },

    "cp_vs_panin": {
        "group1_name": "CP",
        "group2_name": "PanIN",
        "group1_mask": unit["canonical_atlas_group"].eq("CP"),
        "group2_mask": unit["canonical_atlas_group"].eq("PanIN"),
        "note": "Primary injury-versus-PanIN comparison",
    },

    "cp_vs_ipmn": {
        "group1_name": "CP",
        "group2_name": "IPMN",
        "group1_mask": unit["canonical_atlas_group"].eq("CP"),
        "group2_mask": unit["canonical_atlas_group"].eq("IPMN"),
        "note": "Primary injury-versus-IPMN comparison",
    },

    "panin_vs_ipmn": {
        "group1_name": "PanIN",
        "group2_name": "IPMN",
        "group1_mask": unit["canonical_atlas_group"].eq("PanIN"),
        "group2_mask": unit["canonical_atlas_group"].eq("IPMN"),
        "note": "Precursor-route comparison",
    },

    # Strict version: only explicitly treatment-naive PDAC.
    "panin_vs_pdac_strict_naive": {
        "group1_name": "PanIN",
        "group2_name": "Primary_PDAC_TreatmentNaive",
        "group1_mask": unit["canonical_atlas_group"].eq("PanIN"),
        "group2_mask": unit["confirmed_treatment_naive_pdac"],
        "note": "Strict precursor-to-invasive comparison",
    },

    "ipmn_vs_pdac_strict_naive": {
        "group1_name": "IPMN",
        "group2_name": "Primary_PDAC_TreatmentNaive",
        "group1_mask": unit["canonical_atlas_group"].eq("IPMN"),
        "group2_mask": unit["confirmed_treatment_naive_pdac"],
        "note": "Strict precursor-to-invasive comparison",
    },

    # Broad version excludes definitely treated cohorts but allows
    # not-reported treatment status. Useful as sensitivity analysis.
    "panin_vs_pdac_broad": {
        "group1_name": "PanIN",
        "group2_name": "Primary_PDAC_NotDefinitelyTreated",
        "group1_mask": unit["canonical_atlas_group"].eq("PanIN"),
        "group2_mask": unit["pdac_not_definitely_treated"],
        "note": "Sensitivity analysis including unknown treatment status",
    },

    "ipmn_vs_pdac_broad": {
        "group1_name": "IPMN",
        "group2_name": "Primary_PDAC_NotDefinitelyTreated",
        "group1_mask": unit["canonical_atlas_group"].eq("IPMN"),
        "group2_mask": unit["pdac_not_definitely_treated"],
        "note": "Sensitivity analysis including unknown treatment status",
    },

    "primary_vs_metastasis": {
        "group1_name": "Primary_PDAC",
        "group2_name": "Metastasis",
        "group1_mask": unit["canonical_atlas_group"].eq("Primary_PDAC"),
        "group2_mask": unit["canonical_atlas_group"].eq("Metastasis"),
        "note": "Later-stage progression comparison",
    },
}

# ============================================================
# DESCRIPTIVE SUMMARIES
# ============================================================

comparison_inventory_rows = []
all_effects = []
all_dataset_summaries = []

EPS = 1e-6

for comparison_id, cfg in comparisons.items():

    g1mask = cfg["group1_mask"]
    g2mask = cfg["group2_mask"]

    comp = unit[g1mask | g2mask].copy()

    comp["comparison_group"] = np.where(
        g1mask.loc[comp.index],
        cfg["group1_name"],
        cfg["group2_name"],
    )

    comp_dir = OUT / comparison_id
    comp_dir.mkdir(exist_ok=True)

    comp.to_csv(
        comp_dir / f"{comparison_id}_analysis_units.csv",
        index=False,
    )

    # ----------------------------
    # Inventory
    # ----------------------------

    for group_name, g in comp.groupby("comparison_group"):

        unique_units = g[
            [
                "analysis_unit_id",
                "dataset_id",
                "analysis_unit_type",
            ]
        ].drop_duplicates()

        comparison_inventory_rows.append({
            "comparison_id": comparison_id,
            "group": group_name,
            "n_analysis_units": unique_units["analysis_unit_id"].nunique(),
            "n_datasets": unique_units["dataset_id"].nunique(),
            "n_patient_units": int(
                (
                    unique_units["analysis_unit_type"]
                    == "patient"
                ).sum()
            ),
            "n_sample_units": int(
                (
                    unique_units["analysis_unit_type"]
                    == "sample"
                ).sum()
            ),
            "note": cfg["note"],
        })

    # ----------------------------
    # Group descriptive effects
    # ----------------------------

    group_summary = (
        comp.groupby(
            ["comparison_group", "cell_type"],
            dropna=False,
        )
        .agg(
            n_analysis_units=("analysis_unit_id", "nunique"),
            mean_proportion=("mean_proportion", "mean"),
            median_proportion=("mean_proportion", "median"),
            sd_proportion=("mean_proportion", "std"),
            q25_proportion=(
                "mean_proportion",
                lambda x: x.quantile(0.25),
            ),
            q75_proportion=(
                "mean_proportion",
                lambda x: x.quantile(0.75),
            ),
        )
        .reset_index()
    )

    group_summary.to_csv(
        comp_dir / f"{comparison_id}_group_summary.csv",
        index=False,
    )

    g1 = (
        group_summary[
            group_summary["comparison_group"]
            == cfg["group1_name"]
        ]
        .set_index("cell_type")
    )

    g2 = (
        group_summary[
            group_summary["comparison_group"]
            == cfg["group2_name"]
        ]
        .set_index("cell_type")
    )

    common = sorted(set(g1.index) & set(g2.index))

    effect_rows = []

    for cell_type in common:

        m1 = g1.loc[cell_type, "mean_proportion"]
        m2 = g2.loc[cell_type, "mean_proportion"]

        med1 = g1.loc[cell_type, "median_proportion"]
        med2 = g2.loc[cell_type, "median_proportion"]

        row = {
            "comparison_id": comparison_id,
            "cell_type": cell_type,
            "group1": cfg["group1_name"],
            "group2": cfg["group2_name"],
            "n_group1": g1.loc[cell_type, "n_analysis_units"],
            "n_group2": g2.loc[cell_type, "n_analysis_units"],
            "mean_group1": m1,
            "mean_group2": m2,
            "mean_difference_group2_minus_group1": m2 - m1,
            "median_group1": med1,
            "median_group2": med2,
            "median_difference_group2_minus_group1": med2 - med1,
            "mean_ratio_group2_over_group1": (m2 + EPS) / (m1 + EPS),
            "log2_mean_ratio": np.log2(
                (m2 + EPS) / (m1 + EPS)
            ),
            "abs_mean_difference": abs(m2 - m1),
            "note": cfg["note"],
        }

        effect_rows.append(row)

    effects = pd.DataFrame(effect_rows)

    if len(effects):
        effects = effects.sort_values(
            "abs_mean_difference",
            ascending=False,
        )

    effects.to_csv(
        comp_dir / f"{comparison_id}_descriptive_effects.csv",
        index=False,
    )

    all_effects.append(effects)

    # ----------------------------
    # Dataset-specific summaries
    # ----------------------------

    ds = (
        comp.groupby(
            ["dataset_id", "comparison_group", "cell_type"],
            dropna=False,
        )
        .agg(
            n_analysis_units=("analysis_unit_id", "nunique"),
            mean_proportion=("mean_proportion", "mean"),
            median_proportion=("mean_proportion", "median"),
        )
        .reset_index()
    )

    ds.insert(0, "comparison_id", comparison_id)

    ds.to_csv(
        comp_dir / f"{comparison_id}_dataset_summary.csv",
        index=False,
    )

    all_dataset_summaries.append(ds)

# ============================================================
# SAVE COMBINED OUTPUTS
# ============================================================

inventory = pd.DataFrame(comparison_inventory_rows)

inventory.to_csv(
    OUT / "comparison_analysis_unit_inventory.csv",
    index=False,
)

if all_effects:
    pd.concat(
        all_effects,
        ignore_index=True,
    ).to_csv(
        OUT / "all_comparisons_descriptive_effects.csv",
        index=False,
    )

if all_dataset_summaries:
    pd.concat(
        all_dataset_summaries,
        ignore_index=True,
    ).to_csv(
        OUT / "all_comparisons_dataset_summaries.csv",
        index=False,
    )

# ============================================================
# PATIENT AGGREGATION QC
# ============================================================

aggregation_qc = (
    unit[
        [
            "analysis_unit_id",
            "analysis_unit_type",
            "dataset_id",
            "patient_id",
            "canonical_atlas_group",
            "n_spatial_samples",
            "any_sensitivity_flag",
        ]
    ]
    .drop_duplicates()
    .sort_values(
        [
            "dataset_id",
            "canonical_atlas_group",
            "analysis_unit_id",
        ]
    )
)

aggregation_qc.to_csv(
    OUT / "analysis_unit_aggregation_qc.csv",
    index=False,
)

# ============================================================
# REPORT
# ============================================================

print("\n" + "=" * 90)
print("STEP 5A DESCRIPTIVE BUILD COMPLETE")
print("=" * 90)

print("\nAnalysis-unit inventory:")
print(inventory.to_string(index=False))

print("\nNo hypothesis tests or p-values were performed.")

print(
    "\nPrimary quantity: mean cell-type proportion "
    "summarized at the patient/sample analysis-unit level."
)

print(
    "\nRepeated spatial sections from a known patient were "
    "aggregated before comparison."
)
