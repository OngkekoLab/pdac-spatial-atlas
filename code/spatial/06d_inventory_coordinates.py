#!/usr/bin/env python3

from pathlib import Path
import pandas as pd

ROOT = Path(
    "/expanse/lustre/scratch/rchhabra1/temp_project/"
    "PancSpatial/PDAC_lab_handoff"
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
)

rows = []

for p in sorted(ABUND_ROOT.rglob("*_abundance_mean.csv")):

    dataset_id = p.parents[1].name
    sample_id = p.name.replace(
        "_abundance_mean.csv", ""
    )

    # Search likely workspace/raw/processed areas for this sample
    candidates = []

    search_roots = [
        ROOT / "04_DATASET_WORKSPACES",
        ROOT / "05_SUBMITTED_RESULTS",
        ROOT.parent,
    ]

    patterns = [
        f"*{sample_id}*.h5ad",
        "tissue_positions.csv",
        "tissue_positions_list.csv",
        "tissue_positions*.csv",
    ]

    for sr in search_roots:
        if not sr.exists():
            continue

        # h5ad containing sample name
        for q in sr.rglob(f"*{sample_id}*.h5ad"):
            candidates.append(("h5ad", q))

        # tissue position files only if path appears sample-related
        for q in sr.rglob("tissue_positions*.csv"):
            if sample_id.lower() in str(q).lower():
                candidates.append(("positions_csv", q))

    # deduplicate
    seen = set()
    unique = []

    for typ, q in candidates:
        s = str(q)
        if s not in seen:
            seen.add(s)
            unique.append((typ, q))

    rows.append({
        "dataset_id": dataset_id,
        "sample_id": sample_id,
        "n_coordinate_candidates": len(unique),
        "candidate_types": ";".join(
            sorted(set(x[0] for x in unique))
        ),
        "candidate_paths": " || ".join(
            str(x[1]) for x in unique[:10]
        ),
        "coordinate_source_found":
            len(unique) > 0,
    })

df = pd.DataFrame(rows)

df.to_csv(
    OUT / "coordinate_source_inventory.csv",
    index=False,
)

summary = (
    df.groupby("dataset_id")
    .agg(
        n_abundance_samples=("sample_id", "nunique"),
        n_with_coordinate_source=(
            "coordinate_source_found",
            "sum",
        ),
    )
    .reset_index()
)

summary["n_missing_coordinate_source"] = (
    summary["n_abundance_samples"]
    - summary["n_with_coordinate_source"]
)

print("=" * 100)
print("STEP 6D — COORDINATE SOURCE INVENTORY")
print("=" * 100)

print(summary.to_string(index=False))

missing = df[
    ~df["coordinate_source_found"]
]

print("\nMissing coordinate sources:")

if missing.empty:
    print("NONE")
else:
    print(
        missing[
            ["dataset_id", "sample_id"]
        ].to_string(index=False)
    )

print("\nSaved:")
print(OUT / "coordinate_source_inventory.csv")
