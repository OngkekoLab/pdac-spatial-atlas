#!/usr/bin/env python3

from pathlib import Path
import pandas as pd

ROOT = Path(
    "/expanse/lustre/scratch/rchhabra1/temp_project/"
    "PancSpatial/PDAC_lab_handoff"
)

COORD_ROOT = (
    ROOT
    / "05_SUBMITTED_RESULTS"
    / "Spatial_Coordinate_Files"
)

ABUND_ROOT = (
    ROOT
    / "05_SUBMITTED_RESULTS"
    / "Cell_Type_Abundance_Tables"
)

OUT = (
    ROOT
    / "07_ANALYSIS"
    / "06_SPATIAL_NEIGHBORHOODS"
    / "results"
    / "input_audit"
)

OUT.mkdir(parents=True, exist_ok=True)

# ============================================================
# ALL COORDINATE-DIRECTORY FILES
# ============================================================

rows = []

for path in sorted(COORD_ROOT.rglob("*")):

    if not path.is_file():
        continue

    rel = path.relative_to(COORD_ROOT)

    dataset_id = (
        rel.parts[0]
        if len(rel.parts) >= 2
        else "UNKNOWN"
    )

    rows.append({
        "dataset_id": dataset_id,
        "relative_path": str(rel),
        "filename": path.name,
        "suffix": path.suffix.lower(),
        "size_bytes": path.stat().st_size,
    })

files = pd.DataFrame(rows)

print("\n" + "=" * 110)
print("ALL FILES UNDER Spatial_Coordinate_Files")
print("=" * 110)

if files.empty:
    print("No files found.")
else:

    summary = (
        files.groupby(
            ["dataset_id", "suffix"],
            dropna=False
        )
        .size()
        .rename("n_files")
        .reset_index()
    )

    print(summary.to_string(index=False))

    print(f"\nTOTAL FILES: {len(files)}")


# ============================================================
# PRINT PATHS BY DATASET
# ============================================================

if not files.empty:

    for ds in sorted(files["dataset_id"].unique()):

        print("\n" + "=" * 110)
        print(ds)
        print("=" * 110)

        sub = files[
            files["dataset_id"] == ds
        ]

        for p in sub["relative_path"]:
            print(p)


# ============================================================
# INSPECT CSV/TSV HEADERS
# ============================================================

header_rows = []

if not files.empty:

    tabular = files[
        files["suffix"].isin(
            [".csv", ".tsv", ".txt"]
        )
    ]

    for _, row in tabular.iterrows():

        path = COORD_ROOT / row["relative_path"]

        try:

            if path.suffix.lower() == ".tsv":
                df = pd.read_csv(
                    path,
                    sep="\t",
                    nrows=3
                )
            else:
                df = pd.read_csv(
                    path,
                    nrows=3
                )

            header_rows.append({
                "dataset_id":
                    row["dataset_id"],

                "relative_path":
                    row["relative_path"],

                "columns":
                    " | ".join(
                        map(str, df.columns)
                    ),

                "n_preview_rows":
                    len(df),
            })

        except Exception as e:

            # Try headerless CSV
            try:

                df = pd.read_csv(
                    path,
                    header=None,
                    nrows=3
                )

                header_rows.append({
                    "dataset_id":
                        row["dataset_id"],

                    "relative_path":
                        row["relative_path"],

                    "columns":
                        "HEADERLESS:"
                        + str(df.shape[1])
                        + "_COLS",

                    "n_preview_rows":
                        len(df),
                })

            except Exception as e2:

                header_rows.append({
                    "dataset_id":
                        row["dataset_id"],

                    "relative_path":
                        row["relative_path"],

                    "columns":
                        "READ_ERROR: "
                        + str(e2)[:150],

                    "n_preview_rows":
                        0,
                })


headers = pd.DataFrame(header_rows)

print("\n" + "=" * 110)
print("TABULAR FILE HEADERS")
print("=" * 110)

if not headers.empty:

    for ds in sorted(
        headers["dataset_id"].unique()
    ):

        print("\n---", ds, "---")

        sub = headers[
            headers["dataset_id"] == ds
        ]

        for _, r in sub.iterrows():

            print(
                "\nFILE:",
                r["relative_path"]
            )

            print(
                "COLUMNS:",
                r["columns"]
            )


# ============================================================
# ABUNDANCE IDS FOR COMPARISON
# ============================================================

abund_rows = []

for path in sorted(
    ABUND_ROOT.rglob(
        "*_abundance_mean.csv"
    )
):

    rel = path.relative_to(
        ABUND_ROOT
    )

    dataset_id = (
        rel.parts[0]
        if len(rel.parts) >= 2
        else "UNKNOWN"
    )

    sample_id = (
        path.name
        .replace(
            "_abundance_mean.csv",
            ""
        )
    )

    abund_rows.append({
        "dataset_id":
            dataset_id,

        "sample_id":
            sample_id,

        "relative_path":
            str(rel),
    })


abund = pd.DataFrame(
    abund_rows
)

print("\n" + "=" * 110)
print("ABUNDANCE SAMPLE IDS")
print("=" * 110)

if not abund.empty:

    for ds in sorted(
        abund["dataset_id"].unique()
    ):

        ids = (
            abund.loc[
                abund["dataset_id"] == ds,
                "sample_id"
            ]
            .tolist()
        )

        print(
            f"\n{ds} ({len(ids)}):"
        )

        print(
            ", ".join(ids)
        )


# ============================================================
# SAVE
# ============================================================

files.to_csv(
    OUT
    / "all_coordinate_directory_files.csv",
    index=False
)

headers.to_csv(
    OUT
    / "coordinate_tabular_headers.csv",
    index=False
)

abund.to_csv(
    OUT
    / "abundance_sample_ids.csv",
    index=False
)

print("\nSaved:")
print(
    OUT
    / "all_coordinate_directory_files.csv"
)
print(
    OUT
    / "coordinate_tabular_headers.csv"
)
print(
    OUT
    / "abundance_sample_ids.csv"
)
