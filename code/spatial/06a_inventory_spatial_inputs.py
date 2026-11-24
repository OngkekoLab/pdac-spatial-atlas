#!/usr/bin/env python3

from pathlib import Path
import pandas as pd

ROOT = Path(
    "/expanse/lustre/scratch/rchhabra1/temp_project/"
    "PancSpatial/PDAC_lab_handoff"
)

WORKSPACES = ROOT / "04_DATASET_WORKSPACES"

OUT = (
    ROOT
    / "07_ANALYSIS"
    / "06_SPATIAL_NEIGHBORHOODS"
    / "results"
)

OUT.mkdir(parents=True, exist_ok=True)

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

COORDINATE_PAIRS = [
    ("array_row", "array_col"),
    ("row", "col"),
    ("x", "y"),
    ("X", "Y"),
    ("pxl_row_in_fullres", "pxl_col_in_fullres"),
    ("imagecol", "imagerow"),
    ("spatial_x", "spatial_y"),
]

ID_COLUMNS = [
    "barcode",
    "spot_id",
    "spot",
    "obs_name",
    "sample_id",
]

KEYWORDS = [
    "cell2loc",
    "cell2location",
    "abundance",
    "deconv",
    "spot",
    "spatial",
    "integration",
]

EXTENSIONS = [
    ".csv",
    ".csv.gz",
    ".tsv",
    ".tsv.gz",
    ".txt",
    ".parquet",
]

rows = []

def read_columns(path):
    name = path.name.lower()

    try:
        if name.endswith(".parquet"):
            return list(
                pd.read_parquet(path).columns
            )

        sep = "\t" if (
            name.endswith(".tsv")
            or name.endswith(".tsv.gz")
            or name.endswith(".txt")
        ) else ","

        x = pd.read_csv(
            path,
            sep=sep,
            nrows=3,
        )

        return list(x.columns)

    except Exception:
        return None


for dataset_dir in sorted(WORKSPACES.iterdir()):

    if not dataset_dir.is_dir():
        continue

    dataset_id = dataset_dir.name

    for path in dataset_dir.rglob("*"):

        if not path.is_file():
            continue

        name_lower = path.name.lower()

        if not any(
            name_lower.endswith(ext)
            for ext in EXTENSIONS
        ):
            continue

        # prioritize likely spatial/deconvolution files
        keyword_hit = any(
            k in str(path).lower()
            for k in KEYWORDS
        )

        cols = read_columns(path)

        if cols is None:
            continue

        cell_hits = [
            c for c in CELL_TYPES
            if c in cols
        ]

        coord_hits = []

        for c1, c2 in COORDINATE_PAIRS:
            if c1 in cols and c2 in cols:
                coord_hits.append(
                    f"{c1}+{c2}"
                )

        id_hits = [
            c for c in ID_COLUMNS
            if c in cols
        ]

        # Keep anything plausibly useful.
        if (
            keyword_hit
            or len(cell_hits) >= 3
            or len(coord_hits) > 0
        ):

            rows.append({
                "dataset_id":
                    dataset_id,

                "path":
                    str(path),

                "filename":
                    path.name,

                "n_columns":
                    len(cols),

                "n_reference_celltypes":
                    len(cell_hits),

                "reference_celltypes_found":
                    ";".join(cell_hits),

                "coordinate_pairs_found":
                    ";".join(coord_hits),

                "id_columns_found":
                    ";".join(id_hits),

                "keyword_hit":
                    keyword_hit,

                "all_columns":
                    ";".join(
                        map(str, cols)
                    ),
            })


inventory = pd.DataFrame(rows)

if inventory.empty:
    raise RuntimeError(
        "No plausible spatial files were found."
    )

# Ranking:
# prefer files containing many reference cell types,
# coordinates, and relevant filenames.
inventory["has_coordinates"] = (
    inventory[
        "coordinate_pairs_found"
    ].astype(str).str.len() > 0
)

inventory["candidate_score"] = (
    inventory["n_reference_celltypes"] * 10
    + inventory["has_coordinates"].astype(int) * 20
    + inventory["keyword_hit"].astype(int) * 5
)

inventory = inventory.sort_values(
    [
        "dataset_id",
        "candidate_score",
    ],
    ascending=[
        True,
        False,
    ],
)

inventory.to_csv(
    OUT / "spatial_input_inventory.csv",
    index=False,
)

# ============================================================
# PRINT BEST CANDIDATES
# ============================================================

print("=" * 120)
print("STEP 6A — SPATIAL INPUT INVENTORY")
print("=" * 120)

for dataset_id in sorted(
    inventory["dataset_id"].unique()
):

    x = inventory[
        inventory["dataset_id"]
        == dataset_id
    ].head(8)

    print(
        "\n"
        + "=" * 120
    )

    print(dataset_id)

    print(
        "=" * 120
    )

    print(
        x[
            [
                "filename",
                "n_reference_celltypes",
                "coordinate_pairs_found",
                "id_columns_found",
                "candidate_score",
                "path",
            ]
        ].to_string(
            index=False
        )
    )

# ============================================================
# DATASET-LEVEL READINESS
# ============================================================

summary_rows = []

for dataset_id, x in inventory.groupby(
    "dataset_id"
):

    best = x.iloc[0]

    summary_rows.append({
        "dataset_id":
            dataset_id,

        "best_candidate_file":
            best["path"],

        "n_reference_celltypes":
            best[
                "n_reference_celltypes"
            ],

        "coordinate_pairs_found":
            best[
                "coordinate_pairs_found"
            ],

        "id_columns_found":
            best[
                "id_columns_found"
            ],

        "candidate_score":
            best[
                "candidate_score"
            ],

        "spatial_input_ready":
            (
                best[
                    "n_reference_celltypes"
                ] >= 10
                and bool(
                    best[
                        "coordinate_pairs_found"
                    ]
                )
            ),
    })

summary = pd.DataFrame(
    summary_rows
)

summary.to_csv(
    OUT
    / "spatial_input_readiness_summary.csv",
    index=False,
)

print(
    "\n\n"
    + "=" * 120
)

print(
    "BEST CANDIDATE PER DATASET"
)

print(
    "=" * 120
)

print(
    summary.to_string(
        index=False
    )
)

print(
    "\nSaved:"
)

print(
    OUT
    / "spatial_input_inventory.csv"
)

print(
    OUT
    / "spatial_input_readiness_summary.csv"
)
