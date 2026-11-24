#!/usr/bin/env python3

from pathlib import Path
import json
import pandas as pd
import numpy as np

# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(
    "/expanse/lustre/scratch/rchhabra1/temp_project/"
    "PancSpatial/PDAC_lab_handoff"
)

INPUT_ROOT = PROJECT_ROOT / "05_SUBMITTED_RESULTS" / "Integration_Ready"
OUTPUT_ROOT = PROJECT_ROOT / "06_ATLAS_INTEGRATION" / "results"
METADATA_ROOT = PROJECT_ROOT / "06_ATLAS_INTEGRATION" / "metadata"
DATASET_METADATA_PATH = METADATA_ROOT / "dataset_metadata.csv"

OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
METADATA_ROOT.mkdir(parents=True, exist_ok=True)

# ============================================================
# HELPERS
# ============================================================

def nonempty(x):
    return str(x).strip() not in {"", "nan", "None", "NA"}

def safe_read(path):
    if not path.exists():
        return None
    try:
        return pd.read_csv(path)
    except Exception as e:
        print(f"WARNING: could not read {path}: {e}")
        return None

def canonical_group(stage, condition):
    """
    Harmonize only biologically unambiguous labels.

    disease_stage is checked first. If it does not define a canonical
    atlas state, condition is used as a fallback.

    Original disease_stage and condition values are always preserved.
    """

    stage_s = str(stage).strip().lower()
    cond_s = str(condition).strip().lower()

    stage_mapping = {
        "normal": "Normal",
        "panin": "PanIN",
        "ipmn": "IPMN",
        "primary_pdac": "Primary_PDAC",
        "primary pdac": "Primary_PDAC",
        "metastasis": "Metastasis",
        "metastatic": "Metastasis",
    }

    if stage_s in stage_mapping:
        return stage_mapping[stage_s]

    condition_mapping = {
        "healthy": "Normal",
        "normal": "Normal",
        "adjacent": "Normal",
        "adjacent normal": "Normal",

        "t2d": "T2D",
        "chronic_pancreatitis": "CP",
        "chronic pancreatitis": "CP",

        "panin": "PanIN",
        "ipmn": "IPMN",

        "pdac": "Primary_PDAC",
        "primary": "Primary_PDAC",
        "primary_pdac": "Primary_PDAC",
        "primary pdac": "Primary_PDAC",

        "metastasis": "Metastasis",
        "metastatic": "Metastasis",
    }

    return condition_mapping.get(cond_s, "")

# ============================================================
# DISCOVER DATASETS
# ============================================================

dataset_dirs = sorted(
    p for p in INPUT_ROOT.iterdir()
    if p.is_dir()
)

if not dataset_dirs:
    raise RuntimeError(
        f"No Step 3 dataset folders found under {INPUT_ROOT}"
    )

print("=" * 80)
print("PDAC SPATIAL ATLAS — STEP 4")
print("Cross-dataset harmonization / master-table construction")
print("=" * 80)

print(f"\nDatasets discovered: {len(dataset_dirs)}")

sample_tables = []
patient_tables = []
metadata_tables = []
qc_tables = []
inventory_rows = []

# ============================================================
# LOAD EACH STEP 3 DATASET
# ============================================================

for d in dataset_dirs:

    dataset_id = d.name
    print(f"\nProcessing {dataset_id}")

    sample_path = d / f"{dataset_id}_sample_celltype_summary.csv"
    patient_path = d / f"{dataset_id}_patient_celltype_summary.csv"
    metadata_path = d / f"{dataset_id}_integration_metadata.csv"
    qc_path = d / f"{dataset_id}_integration_qc_summary.csv"

    sample = safe_read(sample_path)
    patient = safe_read(patient_path)
    meta = safe_read(metadata_path)
    qc = safe_read(qc_path)

    if sample is None:
        print("  WARNING: missing sample-level summary")
    else:
        if "dataset_id" not in sample.columns:
            sample["dataset_id"] = dataset_id
        sample_tables.append(sample)

    if patient is not None:
        if "dataset_id" not in patient.columns:
            patient["dataset_id"] = dataset_id
        patient_tables.append(patient)

    if meta is None:
        print("  WARNING: missing integration metadata")
    else:
        if "dataset_id" not in meta.columns:
            meta["dataset_id"] = dataset_id
        metadata_tables.append(meta)

    if qc is not None:
        if "dataset_id" not in qc.columns:
            qc["dataset_id"] = dataset_id
        qc_tables.append(qc)

    n_samples = (
        sample["sample_id"].nunique()
        if sample is not None and "sample_id" in sample.columns
        else np.nan
    )

    n_patients = np.nan
    if meta is not None and "patient_id" in meta.columns:
        ids = meta["patient_id"].astype(str).str.strip()
        ids = ids[~ids.isin(["", "nan", "None", "NA"])]
        n_patients = ids.nunique()

    n_flagged = np.nan
    if qc is not None and "any_integration_qc_flag" in qc.columns:
        n_flagged = int(
            qc["any_integration_qc_flag"]
            .astype(str)
            .str.lower()
            .isin(["true", "1"])
            .sum()
        )

    inventory_rows.append({
        "dataset_id": dataset_id,
        "sample_summary_present": sample is not None,
        "patient_summary_present": patient is not None,
        "integration_metadata_present": meta is not None,
        "integration_qc_present": qc is not None,
        "n_samples": n_samples,
        "n_patients_with_ids": n_patients,
        "n_qc_flagged_samples": n_flagged,
    })

# ============================================================
# MERGE TABLES
# ============================================================

sample_master = (
    pd.concat(sample_tables, ignore_index=True)
    if sample_tables else pd.DataFrame()
)

patient_master = (
    pd.concat(patient_tables, ignore_index=True)
    if patient_tables else pd.DataFrame()
)

metadata_master = (
    pd.concat(metadata_tables, ignore_index=True)
    if metadata_tables else pd.DataFrame()
)

qc_master = (
    pd.concat(qc_tables, ignore_index=True)
    if qc_tables else pd.DataFrame()
)

inventory = pd.DataFrame(inventory_rows)

# ============================================================
# MERGE CENTRAL DATASET-LEVEL METADATA
# ============================================================

dataset_metadata = pd.DataFrame()

if DATASET_METADATA_PATH.exists():
    dataset_metadata = pd.read_csv(DATASET_METADATA_PATH)

    if "dataset_id" not in dataset_metadata.columns:
        raise ValueError(
            "dataset_metadata.csv must contain a dataset_id column."
        )

    if not metadata_master.empty:

        # Rename dataset-level fields before merging so they do not
        # collide with sample-level Step 3 metadata columns.
        dataset_fields = [
            "treatment_status",
            "preservation_method",
            "atlas_role",
            "dataset_notes",
        ]

        rename_map = {
            c: f"{c}__dataset"
            for c in dataset_fields
            if c in dataset_metadata.columns
        }

        dataset_metadata_merge = dataset_metadata.rename(
            columns=rename_map
        )

        metadata_master = metadata_master.merge(
            dataset_metadata_merge,
            on="dataset_id",
            how="left"
        )

        def missing_value(x):
            if pd.isna(x):
                return True
            return str(x).strip().lower() in {
                "",
                "nan",
                "none",
                "na",
                "unknown",
            }

        # Prefer specific sample-level values when available.
        # Otherwise, fill from dataset-level metadata.
        for field in dataset_fields:
            dataset_field = f"{field}__dataset"

            if dataset_field not in metadata_master.columns:
                continue

            if field not in metadata_master.columns:
                metadata_master[field] = metadata_master[dataset_field]
            else:
                metadata_master[field] = metadata_master.apply(
                    lambda r: (
                        r[dataset_field]
                        if missing_value(r[field])
                        else r[field]
                    ),
                    axis=1
                )

            metadata_master = metadata_master.drop(
                columns=[dataset_field]
            )

# ============================================================
# DUPLICATE / ID QC
# ============================================================

if not metadata_master.empty:

    metadata_master["global_sample_key"] = (
        metadata_master["dataset_id"].astype(str)
        + "::"
        + metadata_master["sample_id"].astype(str)
    )

    metadata_master["duplicate_global_sample_key"] = (
        metadata_master["global_sample_key"].duplicated(
            keep=False
        )
    )

    metadata_master["sample_id_reused_across_datasets"] = (
        metadata_master["sample_id"].duplicated(
            keep=False
        )
    )

# ============================================================
# BUILD SAMPLE-LEVEL QC LOOKUP
# ============================================================

qc_lookup = pd.DataFrame()

if not qc_master.empty and "sample_id" in qc_master.columns:

    qc_cols = [
        c for c in [
            "dataset_id",
            "sample_id",
            "any_integration_qc_flag",
            "integration_qc_flags",
            "qc_flags",
        ]
        if c in qc_master.columns
    ]

    qc_lookup = (
        qc_master[qc_cols]
        .drop_duplicates(subset=["dataset_id", "sample_id"])
        .copy()
    )

# ============================================================
# BUILD SAMPLE HARMONIZATION TABLE
# ============================================================

harmonization = pd.DataFrame()

if not metadata_master.empty:

    keep = [
        c for c in [
            "dataset_id",
            "sample_id",
            "patient_id",
            "disease_stage",
            "condition",
            "tissue_site",
            "platform",
            "cohort",
            "n_spots_integration",
            "treatment_status",
            "preservation_method",
            "atlas_role",
            "dataset_notes",
        ]
        if c in metadata_master.columns
    ]

    harmonization = metadata_master[keep].copy()

    if "disease_stage" in harmonization.columns:
        harmonization["canonical_atlas_group"] = harmonization.apply(
            lambda r: canonical_group(
                r.get("disease_stage", ""),
                r.get("condition", "")
            ),
            axis=1
        )
    else:
        harmonization["canonical_atlas_group"] = ""

    # Fields to review/fill centrally
    if "treatment_status" not in harmonization.columns:
        harmonization["treatment_status"] = ""

    if "preservation_method" not in harmonization.columns:
        harmonization["preservation_method"] = ""

    if "atlas_role" not in harmonization.columns:
        harmonization["atlas_role"] = ""

    if "dataset_notes" not in harmonization.columns:
        harmonization["dataset_notes"] = ""

    # All samples remain included unless there is an explicit
    # biological/technical reason for exclusion.
    # Distinguish healthy donor normal from tumor-adjacent normal.
    def get_normal_subtype(row):
        if row.get("canonical_atlas_group", "") != "Normal":
            return ""

        condition = str(row.get("condition", "")).strip().lower()
        stage = str(row.get("disease_stage", "")).strip().lower()

        if "adjacent" in condition or "adjacent" in stage:
            return "Adjacent"

        if condition in {"healthy", "normal"} or stage in {"healthy", "normal"}:
            return "Healthy"

        return "Unspecified_Normal"

    harmonization["normal_subtype"] = harmonization.apply(
        get_normal_subtype,
        axis=1
    )

    harmonization["include_in_primary_atlas"] = True
    harmonization["exclusion_reason"] = ""
    harmonization["harmonization_notes"] = ""

    # Carry Step 3 QC information forward.
    if not qc_lookup.empty:
        harmonization = harmonization.merge(
            qc_lookup,
            on=["dataset_id", "sample_id"],
            how="left"
        )

    if "any_integration_qc_flag" not in harmonization.columns:
        harmonization["any_integration_qc_flag"] = False

    harmonization["sensitivity_analysis_flag"] = (
        harmonization["any_integration_qc_flag"]
        .astype(str)
        .str.lower()
        .isin(["true", "1", "yes"])
    )

    if "patient_id" in harmonization.columns:
        harmonization["inference_unit"] = np.where(
            harmonization["patient_id"]
            .astype(str)
            .str.strip()
            .isin(["", "nan", "None", "NA"]),
            "sample",
            "patient"
        )
    else:
        harmonization["inference_unit"] = "sample"

# ============================================================
# DATASET / GROUP INVENTORY
# ============================================================

group_inventory = pd.DataFrame()

if not harmonization.empty:

    tmp = harmonization.copy()

    tmp["canonical_atlas_group_display"] = (
        tmp["canonical_atlas_group"]
        .replace("", "UNRESOLVED")
    )

    group_inventory = (
        tmp.groupby(
            ["canonical_atlas_group_display", "dataset_id"],
            dropna=False
        )
        .agg(
            n_samples=("sample_id", "nunique"),
            n_patients_with_ids=(
                "patient_id",
                lambda x: len({
                    str(v).strip()
                    for v in x
                    if nonempty(v)
                })
            ) if "patient_id" in tmp.columns
            else ("sample_id", lambda x: 0),
        )
        .reset_index()
    )

# ============================================================
# COMPARISON READINESS TEMPLATE
# ============================================================

comparisons = pd.DataFrame([
    {
        "comparison_id": "injury_vs_panin",
        "group_1": "Non_neoplastic_control",
        "group_2": "PanIN",
        "biological_question":
            "Which composition changes distinguish generic pancreatic injury from PanIN-associated neoplasia?",
        "status": "pending_harmonization",
    },
    {
        "comparison_id": "injury_vs_ipmn",
        "group_1": "Non_neoplastic_control",
        "group_2": "IPMN",
        "biological_question":
            "Which composition changes distinguish generic pancreatic injury from IPMN-associated neoplasia?",
        "status": "pending_harmonization",
    },
    {
        "comparison_id": "panin_vs_ipmn",
        "group_1": "PanIN",
        "group_2": "IPMN",
        "biological_question":
            "Which cellular programs are shared or distinct between the two precursor routes?",
        "status": "pending_harmonization",
    },
    {
        "comparison_id": "panin_vs_primary_pdac",
        "group_1": "PanIN",
        "group_2": "Primary_PDAC",
        "biological_question":
            "Which PanIN-associated composition programs persist or change in invasive PDAC?",
        "status": "pending_harmonization",
    },
    {
        "comparison_id": "ipmn_vs_primary_pdac",
        "group_1": "IPMN",
        "group_2": "Primary_PDAC",
        "biological_question":
            "Which IPMN-associated composition programs persist or change in invasive PDAC?",
        "status": "pending_harmonization",
    },
    {
        "comparison_id": "primary_vs_metastasis",
        "group_1": "Primary_PDAC",
        "group_2": "Metastasis",
        "biological_question":
            "Which composition programs change with metastatic progression?",
        "status": "pending_harmonization",
    },
])

# ============================================================
# SAVE
# ============================================================

sample_master.to_csv(
    OUTPUT_ROOT / "atlas_sample_celltype_master.csv",
    index=False
)

if not patient_master.empty:
    patient_master.to_csv(
        OUTPUT_ROOT / "atlas_patient_celltype_master.csv",
        index=False
    )

metadata_master.to_csv(
    OUTPUT_ROOT / "atlas_metadata_master.csv",
    index=False
)

qc_master.to_csv(
    OUTPUT_ROOT / "atlas_integration_qc_master.csv",
    index=False
)

inventory.to_csv(
    OUTPUT_ROOT / "atlas_dataset_inventory.csv",
    index=False
)

group_inventory.to_csv(
    OUTPUT_ROOT / "atlas_group_inventory.csv",
    index=False
)

harmonization.to_csv(
    METADATA_ROOT / "atlas_sample_harmonization.csv",
    index=False
)

comparisons.to_csv(
    METADATA_ROOT / "atlas_comparison_plan.csv",
    index=False
)

run_info = {
    "step": "04_atlas_harmonization",
    "datasets_discovered": len(dataset_dirs),
    "datasets_with_sample_summaries":
        len(sample_tables),
    "datasets_with_patient_summaries":
        len(patient_tables),
    "samples_in_master_table":
        int(sample_master["sample_id"].nunique())
        if not sample_master.empty else 0,
    "formal_cross_dataset_statistics_performed": False,
    "note":
        "This step builds and QC-checks atlas-level master tables. "
        "No biological hypothesis testing is performed.",
}

with open(
    OUTPUT_ROOT / "atlas_integration_run_info.json",
    "w"
) as f:
    json.dump(run_info, f, indent=2)

# ============================================================
# REPORT
# ============================================================

print("\n" + "=" * 80)
print("STEP 4 HARMONIZATION BUILD COMPLETE")
print("=" * 80)

print("\nDataset inventory:")
print(inventory.to_string(index=False))

if not group_inventory.empty:
    print("\nCurrent atlas-group inventory:")
    print(group_inventory.to_string(index=False))

print("\nIMPORTANT:")
print(
    "Review and complete:\n"
    "06_ATLAS_INTEGRATION/metadata/"
    "atlas_sample_harmonization.csv"
)

print(
    "\nDo not run cross-dataset statistics until "
    "harmonization and metadata review are complete."
)
