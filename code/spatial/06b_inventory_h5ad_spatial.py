#!/usr/bin/env python3

from pathlib import Path
import anndata as ad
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

rows = []

for dataset_dir in sorted(WORKSPACES.iterdir()):

    if not dataset_dir.is_dir():
        continue

    dataset_id = dataset_dir.name

    if dataset_id == "EXAMPLE_DATASET":
        continue

    h5ads = list(dataset_dir.rglob("*.h5ad"))

    for p in h5ads:

        try:
            a = ad.read_h5ad(
                p,
                backed="r"
            )

            obs_cols = list(a.obs.columns)
            obsm_keys = list(a.obsm.keys())
            uns_keys = list(a.uns.keys())

            spatial_shape = ""

            if "spatial" in a.obsm:
                try:
                    spatial_shape = str(
                        a.obsm["spatial"].shape
                    )
                except Exception:
                    spatial_shape = "present"

            # Look for abundance-like objects in obsm
            abundance_keys = [
                k for k in obsm_keys
                if any(
                    term in k.lower()
                    for term in [
                        "abundance",
                        "cell",
                        "q05",
                        "mean",
                    ]
                )
            ]

            rows.append({
                "dataset_id": dataset_id,
                "path": str(p),
                "filename": p.name,
                "n_obs": a.n_obs,
                "n_vars": a.n_vars,
                "has_spatial_obsm":
                    "spatial" in obsm_keys,
                "spatial_shape":
                    spatial_shape,
                "obsm_keys":
                    ";".join(obsm_keys),
                "abundance_like_obsm_keys":
                    ";".join(abundance_keys),
                "obs_columns":
                    ";".join(obs_cols),
                "uns_keys":
                    ";".join(uns_keys),
            })

            a.file.close()

        except Exception as e:

            rows.append({
                "dataset_id": dataset_id,
                "path": str(p),
                "filename": p.name,
                "error": str(e),
            })

df = pd.DataFrame(rows)

df.to_csv(
    OUT / "h5ad_spatial_inventory.csv",
    index=False,
)

print("=" * 110)
print("STEP 6B — H5AD SPATIAL INVENTORY")
print("=" * 110)

if df.empty:
    print("No h5ad files found.")
else:

    for dataset_id in sorted(
        df["dataset_id"].dropna().unique()
    ):

        x = df[
            df["dataset_id"] == dataset_id
        ].copy()

        print("\n" + "=" * 110)
        print(dataset_id)
        print("=" * 110)

        cols = [
            c for c in [
                "filename",
                "n_obs",
                "has_spatial_obsm",
                "spatial_shape",
                "abundance_like_obsm_keys",
                "path",
            ]
            if c in x.columns
        ]

        print(
            x[cols]
            .to_string(index=False)
        )

print("\nSaved:")
print(
    OUT / "h5ad_spatial_inventory.csv"
)
