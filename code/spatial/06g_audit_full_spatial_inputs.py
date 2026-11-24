#!/usr/bin/env python3

from pathlib import Path
import pandas as pd
import re

ROOT = Path(
    "/expanse/lustre/scratch/rchhabra1/temp_project/"
    "PancSpatial/PDAC_lab_handoff"
)

ABUND_ROOT = ROOT / "05_SUBMITTED_RESULTS" / "Cell_Type_Abundance_Tables"
COORD_ROOT = ROOT / "05_SUBMITTED_RESULTS" / "Spatial_Coordinate_Files"

OUT = (
    ROOT
    / "07_ANALYSIS"
    / "06_SPATIAL_NEIGHBORHOODS"
    / "results"
    / "input_audit"
)
OUT.mkdir(parents=True, exist_ok=True)


def abundance_sample_id(path):
    return re.sub(
        r"_abundance_mean\.csv$",
        "",
        path.name
    )


def coordinate_sample_id(path):
    if path.name in {
        "tissue_positions.csv",
        "tissue_positions_list.csv",
    }:
        if path.parent.name == "spatial":
            return path.parent.parent.name
        return path.parent.name

    stem = path.stem
    stem = re.sub(
        r"(_spatial_coordinates|_coordinates|_tissue_positions.*)$",
        "",
        stem,
        flags=re.I,
    )
    return stem


# ============================================================
# ABUNDANCE INVENTORY
# ============================================================

abund_rows = []

for path in sorted(
    ABUND_ROOT.rglob("*_abundance_mean.csv")
):
    rel = path.relative_to(ABUND_ROOT)

    dataset_id = (
        rel.parts[0]
        if len(rel.parts) >= 2
        else "UNKNOWN"
    )

    abund_rows.append({
        "dataset_id": dataset_id,
        "sample_id": abundance_sample_id(path),
        "abundance_path": str(path),
    })

abund = pd.DataFrame(abund_rows)

print("\n" + "=" * 100)
print("ABUNDANCE TABLE INVENTORY")
print("=" * 100)

if abund.empty:
    print("No abundance files found.")
else:
    print(
        abund.groupby("dataset_id")
        .size()
        .rename("n_abundance_files")
        .to_string()
    )

    print(f"\nTOTAL abundance files: {len(abund)}")


# ============================================================
# COORDINATE INVENTORY
# ============================================================

coordinate_candidates = []
seen = set()

patterns = [
    "tissue_positions.csv",
    "tissue_positions_list.csv",
    "*spatial*coordinate*.csv",
    "*coordinate*.csv",
]

for pattern in patterns:
    for path in COORD_ROOT.rglob(pattern):
        if path.is_file():
            key = str(path.resolve())

            if key not in seen:
                seen.add(key)
                coordinate_candidates.append(path)


coord_rows = []

for path in sorted(coordinate_candidates):
    rel = path.relative_to(COORD_ROOT)

    dataset_id = (
        rel.parts[0]
        if len(rel.parts) >= 2
        else "UNKNOWN"
    )

    coord_rows.append({
        "dataset_id": dataset_id,
        "sample_id": coordinate_sample_id(path),
        "coordinate_path": str(path),
        "coordinate_filename": path.name,
    })

coords = pd.DataFrame(coord_rows)

print("\n" + "=" * 100)
print("COORDINATE FILE INVENTORY")
print("=" * 100)

if coords.empty:
    print("No coordinate candidates found.")
else:
    print(
        coords.groupby("dataset_id")
        .size()
        .rename("n_coordinate_files")
        .to_string()
    )

    print(f"\nTOTAL coordinate candidates: {len(coords)}")


# ============================================================
# DATASET SUMMARY
# ============================================================

datasets = sorted(
    set(abund["dataset_id"]) if not abund.empty else set()
    |
    set(coords["dataset_id"]) if not coords.empty else set()
)

summary_rows = []

for ds in datasets:
    a = (
        abund[abund["dataset_id"] == ds]
        if not abund.empty
        else pd.DataFrame()
    )

    c = (
        coords[coords["dataset_id"] == ds]
        if not coords.empty
        else pd.DataFrame()
    )

    summary_rows.append({
        "dataset_id": ds,
        "n_abundance_files": len(a),
        "n_coordinate_files": len(c),
    })

summary = pd.DataFrame(summary_rows)

print("\n" + "=" * 100)
print("DATASET SUMMARY")
print("=" * 100)

if not summary.empty:
    print(summary.to_string(index=False))


# ============================================================
# SAMPLE PAIRING
# ============================================================

pair_rows = []
all_keys = set()

if not abund.empty:
    all_keys |= set(
        zip(
            abund["dataset_id"],
            abund["sample_id"],
        )
    )

if not coords.empty:
    all_keys |= set(
        zip(
            coords["dataset_id"],
            coords["sample_id"],
        )
    )

for dataset_id, sample_id in sorted(all_keys):

    aa = (
        abund[
            (abund["dataset_id"] == dataset_id)
            &
            (abund["sample_id"] == sample_id)
        ]
        if not abund.empty
        else pd.DataFrame()
    )

    cc = (
        coords[
            (coords["dataset_id"] == dataset_id)
            &
            (coords["sample_id"] == sample_id)
        ]
        if not coords.empty
        else pd.DataFrame()
    )

    pair_rows.append({
        "dataset_id": dataset_id,
        "sample_id": sample_id,
        "has_abundance": len(aa) > 0,
        "has_coordinate": len(cc) > 0,
        "n_abundance_matches": len(aa),
        "n_coordinate_matches": len(cc),
    })

pairs = pd.DataFrame(pair_rows)

print("\n" + "=" * 100)
print("POTENTIAL MISMATCHES")
print("=" * 100)

if not pairs.empty:
    mismatch = pairs[
        ~(
            pairs["has_abundance"]
            &
            pairs["has_coordinate"]
        )
    ]

    if mismatch.empty:
        print("No obvious sample-name mismatches detected.")
    else:
        print(
            mismatch[
                [
                    "dataset_id",
                    "sample_id",
                    "has_abundance",
                    "has_coordinate",
                ]
            ].to_string(index=False)
        )


# ============================================================
# SAVE
# ============================================================

abund.to_csv(
    OUT / "abundance_inventory.csv",
    index=False,
)

coords.to_csv(
    OUT / "coordinate_inventory.csv",
    index=False,
)

summary.to_csv(
    OUT / "dataset_input_summary.csv",
    index=False,
)

pairs.to_csv(
    OUT / "sample_input_pairing_audit.csv",
    index=False,
)

print("\nSaved:")
print(OUT / "abundance_inventory.csv")
print(OUT / "coordinate_inventory.csv")
print(OUT / "dataset_input_summary.csv")
print(OUT / "sample_input_pairing_audit.csv")
