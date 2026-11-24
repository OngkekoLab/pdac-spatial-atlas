#!/usr/bin/env python3

from pathlib import Path
import pandas as pd

ROOT = Path(
    "/expanse/lustre/scratch/rchhabra1/temp_project/"
    "PancSpatial/PDAC_lab_handoff"
)

SEARCH_ROOTS = [
    ROOT / "05_SUBMITTED_RESULTS" / "Cell_Type_Abundance_Tables",
    ROOT / "05_SUBMITTED_RESULTS",
]

OUT = (
    ROOT
    / "07_ANALYSIS"
    / "06_SPATIAL_NEIGHBORHOODS"
    / "results"
)

CELL_TYPES = [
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

rows = []
seen = set()

for root in SEARCH_ROOTS:
    if not root.exists():
        continue

    for p in root.rglob("*_abundance_mean.csv"):

        if p in seen:
            continue

        seen.add(p)

        sample_id = p.name.replace(
            "_abundance_mean.csv",
            "",
        )

        # infer dataset from path
        dataset_id = None

        for part in p.parts:
            if (
                part.startswith("GSE")
                or part.startswith("syn")
                or part == "Elhossiny"
            ):
                dataset_id = part

        try:
            x = pd.read_csv(
                p,
                nrows=5,
            )

            cols = list(x.columns)

            prefix = "meanscell_abundance_w_sf_"

            normalized_cell_columns = {
                c[len(prefix):]: c
                for c in cols
                if c.startswith(prefix)
            }

            found = [
                c for c in CELL_TYPES
                if (
                    c in cols
                    or c in normalized_cell_columns
                )
            ]

            id_candidates = [
                c for c in cols
                if c.lower() in [
                    "barcode",
                    "spot",
                    "spot_id",
                    "index",
                    "unnamed: 0",
                ]
            ]

            status = (
                "READY"
                if len(found) == 14
                else "REVIEW"
            )

            error = ""

        except Exception as e:

            cols = []
            found = []
            id_candidates = []
            status = "ERROR"
            error = str(e)

        rows.append({
            "dataset_id": dataset_id,
            "sample_id": sample_id,
            "path": str(p),
            "n_celltypes_found": len(found),
            "celltypes_found": ";".join(found),
            "id_columns": ";".join(id_candidates),
            "status": status,
            "error": error,
        })


df = pd.DataFrame(rows)

if df.empty:
    raise RuntimeError(
        "No *_abundance_mean.csv files found."
    )

df = df.sort_values(
    ["dataset_id", "sample_id"]
)

df.to_csv(
    OUT / "uploaded_abundance_inventory.csv",
    index=False,
)

summary = (
    df.groupby("dataset_id")
    .agg(
        n_samples=("sample_id", "nunique"),
        n_ready=("status", lambda x: (x == "READY").sum()),
        min_celltypes=("n_celltypes_found", "min"),
        max_celltypes=("n_celltypes_found", "max"),
    )
    .reset_index()
)

summary["all_samples_ready"] = (
    summary["n_samples"]
    == summary["n_ready"]
)

summary.to_csv(
    OUT / "uploaded_abundance_dataset_summary.csv",
    index=False,
)

print("=" * 100)
print("UPLOADED ABUNDANCE TABLE SUMMARY")
print("=" * 100)

print(
    summary.to_string(index=False)
)

print("\nAny non-ready samples:")

bad = df[
    df["status"] != "READY"
]

if bad.empty:
    print("NONE")
else:
    print(
        bad[
            [
                "dataset_id",
                "sample_id",
                "n_celltypes_found",
                "status",
                "path",
            ]
        ].to_string(index=False)
    )

print("\nSaved:")
print(
    OUT / "uploaded_abundance_inventory.csv"
)
print(
    OUT / "uploaded_abundance_dataset_summary.csv"
)
