#!/usr/bin/env python3

from pathlib import Path
import re
import numpy as np
import pandas as pd

from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix


# ============================================================
# PATHS
# ============================================================

ROOT = Path(
    "/expanse/lustre/scratch/rchhabra1/temp_project/"
    "PancSpatial/PDAC_lab_handoff"
)

ABUND_ROOT = (
    ROOT
    / "05_SUBMITTED_RESULTS"
    / "Cell_Type_Abundance_Tables"
)

COORD_ROOT = (
    ROOT
    / "05_SUBMITTED_RESULTS"
    / "Spatial_Coordinate_Files"
)

GSE254829_WORKSPACE = (
    ROOT
    / "04_DATASET_WORKSPACES"
    / "GSE254829"
)

OUT = (
    ROOT
    / "07_ANALYSIS"
    / "06_SPATIAL_NEIGHBORHOODS"
    / "results"
    / "full_spatial_input_recovery_v4"
)

OUT.mkdir(
    parents=True,
    exist_ok=False,
)


# ============================================================
# SETTINGS
# ============================================================

RADIUS_MULTIPLIERS = [
    1.20,
    1.35,
    1.50,
]

PRIMARY_RADIUS = 1.35

MIN_MATCHED_SPOTS = 50

MIN_MATCH_FRACTION = 0.80

ABUND_PREFIX = (
    "meanscell_abundance_w_sf_"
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


# ============================================================
# BASIC HELPERS
# ============================================================

def abundance_sample_id(path):
    return re.sub(
        r"_abundance_mean\.csv$",
        "",
        path.name,
    )


def normalize_barcode(x):
    """
    abundance spot IDs are often:
        SAMPLE__BARCODE
        ROI__BARCODE

    Coordinate tables generally contain only BARCODE.
    """
    x = str(x)

    if "__" in x:
        x = x.split("__")[-1]

    return x


# ============================================================
# ABUNDANCE LOADER
# ============================================================

def load_abundance(path):

    df = pd.read_csv(path)

    if "spot_id" not in df.columns:
        raise ValueError(
            "spot_id column missing"
        )

    rename = {}

    for ct in CELL_TYPES:

        raw = ABUND_PREFIX + ct

        if raw not in df.columns:
            raise ValueError(
                f"Missing abundance column: {raw}"
            )

        rename[raw] = ct

    df = df.rename(
        columns=rename
    )

    df["barcode"] = (
        df["spot_id"]
        .astype(str)
        .map(normalize_barcode)
    )

    # Remove duplicate normalized barcodes
    # only if they occur.
    if df["barcode"].duplicated().any():
        raise ValueError(
            "Duplicate normalized barcodes "
            "in abundance table."
        )

    total = (
        df[CELL_TYPES]
        .sum(axis=1)
    )

    valid = total > 0

    df = df.loc[
        valid
    ].copy()

    total = total.loc[
        valid
    ]

    # Within-spot cell-type proportions
    df[CELL_TYPES] = (
        df[CELL_TYPES]
        .div(total, axis=0)
    )

    return df


# ============================================================
# COORDINATE LOADER
# ============================================================

def load_coordinates(path):

    path = Path(path)

    # --------------------------------------------
    # First try headered table
    # --------------------------------------------

    try:
        x = pd.read_csv(path)

        cols = set(
            map(str, x.columns)
        )

        # Standard modern Visium
        if {
            "barcode",
            "pxl_row_in_fullres",
            "pxl_col_in_fullres",
        }.issubset(cols):

            out = pd.DataFrame({
                "barcode":
                    x["barcode"].astype(str),

                "x":
                    pd.to_numeric(
                        x["pxl_col_in_fullres"],
                        errors="coerce",
                    ),

                "y":
                    pd.to_numeric(
                        x["pxl_row_in_fullres"],
                        errors="coerce",
                    ),
            })

            if "in_tissue" in x.columns:
                out["in_tissue"] = (
                    pd.to_numeric(
                        x["in_tissue"],
                        errors="coerce",
                    )
                )
            else:
                out["in_tissue"] = 1

            out = out[
                out["in_tissue"] == 1
            ].copy()

            out = out.dropna(
                subset=["x", "y"]
            )

            return out

        # GSE272362 custom coordinates
        if {
            "barcode",
            "imagecol",
            "imagerow",
        }.issubset(cols):

            out = pd.DataFrame({
                "barcode":
                    x["barcode"].astype(str),

                "x":
                    pd.to_numeric(
                        x["imagecol"],
                        errors="coerce",
                    ),

                "y":
                    pd.to_numeric(
                        x["imagerow"],
                        errors="coerce",
                    ),

                "in_tissue":
                    1,
            })

            out = out.dropna(
                subset=["x", "y"]
            )

            return out

    except Exception:
        pass


    # --------------------------------------------
    # Classic headerless Space Ranger table
    # --------------------------------------------

    x = pd.read_csv(
        path,
        header=None,
    )

    if x.shape[1] < 6:
        raise ValueError(
            f"Unsupported coordinate format "
            f"({x.shape[1]} columns)"
        )

    x = x.iloc[:, :6].copy()

    x.columns = [
        "barcode",
        "in_tissue",
        "array_row",
        "array_col",
        "pxl_row",
        "pxl_col",
    ]

    # Detect accidental header row
    header_mask = (
        x["barcode"]
        .astype(str)
        .str.lower()
        .eq("barcode")
    )

    x = x.loc[
        ~header_mask
    ].copy()

    x["in_tissue"] = (
        pd.to_numeric(
            x["in_tissue"],
            errors="coerce",
        )
    )

    x["x"] = (
        pd.to_numeric(
            x["pxl_col"],
            errors="coerce",
        )
    )

    x["y"] = (
        pd.to_numeric(
            x["pxl_row"],
            errors="coerce",
        )
    )

    x = x[
        x["in_tissue"] == 1
    ].copy()

    x = x.dropna(
        subset=["x", "y"]
    )

    return x[
        [
            "barcode",
            "x",
            "y",
            "in_tissue",
        ]
    ]


# ============================================================
# FIND COORDINATE FILE
# ============================================================

def find_coord_file(
    dataset_id,
    sample_id,
):

    ds_root = (
        COORD_ROOT
        / dataset_id
    )

    # --------------------------------------------
    # GSE254829:
    # coordinate files already exist centrally
    # --------------------------------------------

    if dataset_id == "GSE254829":
        # Reconstructed coordinates are QC-retained spots only, not the
        # original Space Ranger position table. Keep them in the V3 output.
        p = OUT / "recovered_coordinates" / sample_id / "tissue_positions.csv"
        if p.is_file():
            return p, "GSE254829_verified_h5ad_coordinates"
        return None, "missing_verified_GSE254829_coordinates"


    # --------------------------------------------
    # GSE233293 uses SAMPLE_spatial directory
    # --------------------------------------------

    if dataset_id == "GSE233293":

        candidates = [
            ds_root
            / f"{sample_id}_spatial"
            / "tissue_positions_list.csv",

            ds_root
            / f"{sample_id}_spatial"
            / "tissue_positions.csv",
        ]

        for p in candidates:
            if p.exists():
                return p, "GSE233293_spatial_suffix"


    # --------------------------------------------
    # GSE272362 custom flat coordinate files
    # --------------------------------------------

    if dataset_id == "GSE272362":

        p = (
            ds_root
            / f"{sample_id}_spatial_coords.csv"
        )

        if p.exists():
            return p, "GSE272362_custom"


    # --------------------------------------------
    # Standard directory layout
    # --------------------------------------------

    directory_candidates = [
        ds_root
        / sample_id
        / "spatial"
        / "tissue_positions.csv",

        ds_root
        / sample_id
        / "spatial"
        / "tissue_positions_list.csv",

        ds_root
        / sample_id
        / "spatial"
        / "tissue_positions_source.csv",

        # Some datasets, including GSE294669,
        # store the position table directly inside
        # the sample directory rather than /spatial/.
        ds_root
        / sample_id
        / "tissue_positions.csv",

        ds_root
        / sample_id
        / "tissue_positions_list.csv",

        ds_root
        / sample_id
        / "tissue_positions_source.csv",
    ]

    for p in directory_candidates:
        if p.exists():
            return p, "standard_directory"


    # --------------------------------------------
    # Flat file layouts
    # --------------------------------------------

    flat_candidates = [
        ds_root
        / f"{sample_id}_tissue_positions.csv",

        ds_root
        / f"{sample_id}_tissue_positions_list.csv",

        ds_root
        / f"{sample_id}_tissue_positions_source.csv",
    ]

    for p in flat_candidates:
        if p.exists():
            return p, "flat_file"


    return None, "no_coordinate_match"


# ============================================================
# GRAPH
# ============================================================

def build_graph(
    coords,
    radius_multiplier,
):

    tree = cKDTree(
        coords
    )

    distances, _ = tree.query(
        coords,
        k=2,
    )

    nearest = (
        distances[:, 1]
    )

    nearest = nearest[
        np.isfinite(nearest)
        &
        (nearest > 0)
    ]

    if len(nearest) == 0:
        raise ValueError(
            "Could not calculate "
            "nearest-neighbor distance."
        )

    median_nn = float(
        np.median(nearest)
    )

    radius = (
        median_nn
        * radius_multiplier
    )

    pairs = list(
        tree.query_pairs(
            radius
        )
    )

    if len(pairs) == 0:
        raise ValueError(
            "No graph edges."
        )

    rows = []
    cols = []

    for i, j in pairs:
        rows.extend(
            [i, j]
        )
        cols.extend(
            [j, i]
        )

    adjacency = csr_matrix(
        (
            np.ones(
                len(rows),
                dtype=float,
            ),
            (
                rows,
                cols,
            ),
        ),
        shape=(
            len(coords),
            len(coords),
        ),
    )

    degree = np.asarray(
        adjacency.sum(axis=1)
    ).ravel()

    return (
        adjacency,
        degree,
        median_nn,
        radius,
    )


# ============================================================
# SPATIAL METRIC
# ============================================================

def neighborhood_exposure(
    source,
    target,
    adjacency,
    degree,
):

    valid = (
        degree > 0
    )

    neighbor_target = np.zeros(
        len(target),
        dtype=float,
    )

    neighbor_target[valid] = (
        adjacency[valid]
        @ target
    ) / degree[valid]

    weights = (
        source.copy()
    )

    weights[~valid] = 0

    denom = weights.sum()

    if denom <= 0:
        return np.nan

    return float(
        np.dot(
            weights,
            neighbor_target,
        )
        / denom
    )


def spatial_metric(
    source,
    target,
    adjacency,
    degree,
):

    observed = (
        neighborhood_exposure(
            source,
            target,
            adjacency,
            degree,
        )
    )

    valid = (
        degree > 0
    )

    # Expected target abundance under
    # random within-sample spatial mixing.
    expected = float(
        np.mean(
            target[valid]
        )
    )

    if (
        np.isfinite(expected)
        and expected > 0
    ):
        ratio = (
            observed / expected
        )
    else:
        ratio = np.nan

    if (
        np.isfinite(ratio)
        and ratio > 0
    ):
        log2_ratio = float(
            np.log2(ratio)
        )
    else:
        log2_ratio = np.nan

    return (
        observed,
        expected,
        ratio,
        log2_ratio,
    )


# ============================================================
# RUN ALL ABUNDANCE FILES
# ============================================================

effect_rows = []
qc_rows = []
excluded_rows = []

# Preserve all originally submitted abundance files; recover only the
# eight missing Bell sections from their exact final workspace directories.
# Pilot/test backup directories are intentionally never searched.
RECOVERY_IDS = (
    "GSM8058242", "GSM8058243", "GSM8058244", "GSM8058247",
    "GSM8058248", "GSM8058250", "GSM8058254", "GSM8058255",
)

# Freeze the previously validated V3 input inventory; add only Shirley's two files.
V3 = OUT.parent / "full_spatial_input_recovery_v3"
prior = pd.read_csv(V3 / "spatial_input_provenance.csv", dtype=str)
if len(prior) != 176 or prior.duplicated(["dataset_id", "sample_id"]).any():
    raise RuntimeError("Unexpected V3 input inventory")
inputs = {(r.dataset_id, r.sample_id): (Path(r.abundance_path), r.source) for r in prior.itertuples(index=False)}
for sid in ("GSM8915489", "GSM8915496"):
    key = ("GSE294669", sid)
    if key in inputs:
        raise RuntimeError(f"Already in V3: {key}")
    path = ROOT / "08_REVISION" / "inputs" / "GSE294669" / f"{sid}_abundance_mean.csv"
    inputs[key] = (path, "recovered_from_original_analyst")
for key, (path, source) in inputs.items():
    if not path.is_file():
        raise FileNotFoundError(path)

meta = pd.read_csv(
    ROOT / "06_ATLAS_INTEGRATION" / "frozen" / "PDAC_ATLAS_V1"
    / "atlas_sample_harmonization.csv"
)
if meta.duplicated(["dataset_id", "sample_id"]).any():
    raise RuntimeError("Duplicate atlas metadata keys")
atlas_spots = meta.set_index(["dataset_id", "sample_id"])["n_spots_integration"]

for sid in ("GSM8915489", "GSM8915496"):
    key = ("GSE294669", sid)
    path = inputs[key][0]
    ab = pd.read_csv(path)
    required = ["spot_id"] + [ABUND_PREFIX + ct for ct in CELL_TYPES]
    if not set(required).issubset(ab.columns):
        raise ValueError(f"Wrong posterior mean schema: {path}")
    values = ab[required[1:]].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any() or (values.sum(axis=1) <= 0).any():
        raise ValueError(f"Invalid abundance values: {path}")
    if len(ab) != atlas_spots.loc[key]:
        raise ValueError(f"Wrong row count for {key}: {len(ab)} vs {atlas_spots.loc[key]}")
    if ab.spot_id.astype(str).map(normalize_barcode).duplicated().any():
        raise ValueError(f"Duplicate barcodes: {path}")

inventory = pd.DataFrame([
    {"dataset_id": ds, "sample_id": sid, "abundance_path": str(path), "source": source}
    for (ds, sid), (path, source) in sorted(inputs.items())
])
inventory.to_csv(OUT / "spatial_input_provenance.csv", index=False)
print(f"Found {len(inputs)} unique abundance inputs.")
print(inventory.groupby(["dataset_id", "source"]).size().to_string())

# ============================================================
# RECONSTRUCT BELL COORDINATES FROM MATCHED ANNData OBSERVATIONS
# ============================================================

def read_bell_coordinates(path):
    import anndata as ad
    a = ad.read_h5ad(path, backed="r")
    try:
        if "spatial" not in a.obsm:
            raise ValueError(f"No spatial coordinates: {path}")
        xy = np.asarray(a.obsm["spatial"], dtype=float)
        barcodes = pd.Index([normalize_barcode(b) for b in a.obs_names], name="barcode")
        if xy.shape != (len(barcodes), 2) or not np.isfinite(xy).all():
            raise ValueError(f"Invalid spatial coordinate array: {path}")
        if barcodes.has_duplicates or (barcodes == "").any():
            raise ValueError(f"Invalid or duplicate normalized barcodes: {path}")
        return pd.DataFrame(xy, index=barcodes, columns=["x", "y"])
    finally:
        a.file.close()


def recover_bell_coordinates(sid, abundance_path, expected_n):
    processed = GSE254829_WORKSPACE / "data" / "processed" / "GSE254829" / f"{sid}_processed.h5ad"
    mapped = GSE254829_WORKSPACE / "results" / "cell2location" / sid / f"{sid}_cell2location.h5ad"
    a = read_bell_coordinates(processed)
    b = read_bell_coordinates(mapped)
    if set(a.index) != set(b.index):
        raise ValueError(f"{sid}: processed and mapped barcode sets differ")
    if not np.array_equal(a.loc[b.index].to_numpy(), b.to_numpy()):
        raise ValueError(f"{sid}: processed and mapped coordinates differ by barcode")
    if len(b) != expected_n:
        raise ValueError(f"{sid}: h5ad n={len(b)} differs from V1 atlas n={expected_n}")
    ab = pd.read_csv(abundance_path, usecols=["spot_id"])
    ab_ids = pd.Index(ab["spot_id"].astype(str).map(normalize_barcode))
    if ab_ids.has_duplicates or set(ab_ids) != set(b.index):
        raise ValueError(f"{sid}: abundance CSV and h5ad barcode sets differ")
    if b.duplicated().any():
        raise ValueError(f"{sid}: duplicate spatial positions in h5ad")
    dest = OUT / "recovered_coordinates" / sid / "tissue_positions.csv"
    dest.parent.mkdir(parents=True, exist_ok=True)
    # Convention: AnnData spatial[:,0] is x, [:,1] is y. An axis swap
    # would not affect the Euclidean distance metric; verify V1 below.
    coords = b.reset_index().rename(columns={"x": "pxl_col_in_fullres", "y": "pxl_row_in_fullres"})
    coords["in_tissue"] = 1
    coords.to_csv(dest, index=False)
    return {"dataset_id": "GSE254829", "sample_id": sid,
            "n_spots": len(b), "full_barcode_agreement": True,
            "full_coordinate_agreement": True, "abundance_barcode_agreement": True,
            "processed_h5ad": str(processed), "cell2location_h5ad": str(mapped),
            "abundance_path": str(abundance_path), "coordinate_path": str(dest)}


bell_rows = []
for (ds, sid), (path, source) in sorted(inputs.items()):
    if ds == "GSE254829":
        bell_rows.append(recover_bell_coordinates(sid, path, atlas_spots.loc[(ds, sid)]))
        print(f"Verified and reconstructed coordinates: {sid}")
if len(bell_rows) != 14:
    raise RuntimeError(f"Expected 14 Bell coordinate tables; found {len(bell_rows)}")
pd.DataFrame(bell_rows).to_csv(OUT / "bell_coordinate_recovery_audit.csv", index=False)


for (dataset_id, sample_id), (abundance_path, input_source) in sorted(inputs.items()):

    print()
    print("=" * 90)
    print(
        dataset_id,
        sample_id,
    )
    print("=" * 90)

    coord_path, coord_rule = (
        find_coord_file(
            dataset_id,
            sample_id,
        )
    )

    if coord_path is None:

        print(
            "EXCLUDE:",
            coord_rule,
        )

        excluded_rows.append({
            "dataset_id":
                dataset_id,

            "sample_id":
                sample_id,

            "reason":
                coord_rule,

            "abundance_path":
                str(abundance_path),
        })

        continue


    try:

        abundance = (
            load_abundance(
                abundance_path
            )
        )

        coords = (
            load_coordinates(
                coord_path
            )
        )

    except Exception as e:

        print(
            "EXCLUDE: load error:",
            str(e),
        )

        excluded_rows.append({
            "dataset_id":
                dataset_id,

            "sample_id":
                sample_id,

            "reason":
                "load_error: "
                + str(e),

            "abundance_path":
                str(abundance_path),

            "coordinate_path":
                str(coord_path),
        })

        continue


    # Ensure string barcodes
    coords["barcode"] = (
        coords["barcode"]
        .astype(str)
        .map(normalize_barcode)
    )

    if coords["barcode"].duplicated().any():

        print(
            "EXCLUDE: duplicate coordinate barcodes"
        )

        excluded_rows.append({
            "dataset_id":
                dataset_id,

            "sample_id":
                sample_id,

            "reason":
                "duplicate_coordinate_barcodes",

            "coordinate_path":
                str(coord_path),
        })

        continue


    merged = abundance.merge(
        coords,
        on="barcode",
        how="inner",
        validate="one_to_one",
    )

    n_abund = len(
        abundance
    )

    n_coord = len(
        coords
    )

    n_match = len(
        merged
    )

    match_fraction = (
        n_match / n_abund
        if n_abund > 0
        else np.nan
    )

    print(
        f"coordinate rule: {coord_rule}"
    )

    print(
        f"abundance spots: {n_abund}"
    )

    print(
        f"coordinate spots: {n_coord}"
    )

    print(
        f"matched spots: {n_match}"
    )

    print(
        f"match fraction: "
        f"{match_fraction:.3f}"
    )


    if (
        n_match
        < MIN_MATCHED_SPOTS
    ):

        excluded_rows.append({
            "dataset_id":
                dataset_id,

            "sample_id":
                sample_id,

            "reason":
                "too_few_matched_spots",

            "n_matched":
                n_match,

            "match_fraction":
                match_fraction,
        })

        print(
            "EXCLUDE: too few matched spots"
        )

        continue


    if (
        match_fraction
        < MIN_MATCH_FRACTION
    ):

        excluded_rows.append({
            "dataset_id":
                dataset_id,

            "sample_id":
                sample_id,

            "reason":
                "low_barcode_match_fraction",

            "n_matched":
                n_match,

            "match_fraction":
                match_fraction,
        })

        print(
            "EXCLUDE: low barcode match fraction"
        )

        continue


    xy = (
        merged[
            ["x", "y"]
        ]
        .astype(float)
        .to_numpy()
    )


    epithelial = (
        merged[
            "Ductal_Normal"
        ].to_numpy()
        +
        merged[
            "Ductal_Metaplastic"
        ].to_numpy()
        +
        merged[
            "Malignant_Epithelial"
        ].to_numpy()
    )

    caf = (
        merged["CAF"]
        .to_numpy()
    )

    myeloid = (
        merged["Macrophage"]
        .to_numpy()
        +
        merged["Monocyte"]
        .to_numpy()
    )

    targets = {
        "epithelial_CAF":
            caf,

        "epithelial_myeloid":
            myeloid,
    }


    for radius_multiplier in (
        RADIUS_MULTIPLIERS
    ):

        try:

            (
                adjacency,
                degree,
                median_nn,
                radius,
            ) = build_graph(
                xy,
                radius_multiplier,
            )

        except Exception as e:

            excluded_rows.append({
                "dataset_id":
                    dataset_id,

                "sample_id":
                    sample_id,

                "reason":
                    "graph_error: "
                    + str(e),

                "radius_multiplier":
                    radius_multiplier,
            })

            continue


        qc_rows.append({
            "dataset_id":
                dataset_id,

            "sample_id":
                sample_id,

            "coordinate_rule":
                coord_rule,

            "coordinate_path":
                str(coord_path),

            "radius_multiplier":
                radius_multiplier,

            "is_primary_radius":
                (
                    radius_multiplier
                    ==
                    PRIMARY_RADIUS
                ),

            "n_abundance_spots":
                n_abund,

            "n_coordinate_spots":
                n_coord,

            "n_matched_spots":
                n_match,

            "match_fraction":
                match_fraction,

            "median_nn_distance":
                median_nn,

            "radius":
                radius,

            "n_edges":
                int(
                    adjacency.nnz / 2
                ),

            "mean_degree":
                float(
                    np.mean(degree)
                ),

            "median_degree":
                float(
                    np.median(degree)
                ),

            "pct_isolated":
                float(
                    np.mean(
                        degree == 0
                    )
                ),

            "mean_epithelial":
                float(
                    np.mean(epithelial)
                ),

            "mean_CAF":
                float(
                    np.mean(caf)
                ),

            "mean_myeloid":
                float(
                    np.mean(myeloid)
                ),
        })


        for (
            metric_name,
            target,
        ) in targets.items():

            (
                observed,
                expected,
                enrichment_ratio,
                log2_enrichment,
            ) = spatial_metric(
                epithelial,
                target,
                adjacency,
                degree,
            )

            effect_rows.append({
                "dataset_id":
                    dataset_id,

                "sample_id":
                    sample_id,

                "metric":
                    metric_name,

                "radius_multiplier":
                    radius_multiplier,

                "is_primary_radius":
                    (
                        radius_multiplier
                        ==
                        PRIMARY_RADIUS
                    ),

                "n_spots":
                    n_match,

                "observed_exposure":
                    observed,

                "expected_exposure":
                    expected,

                "enrichment_ratio":
                    enrichment_ratio,

                "log2_enrichment":
                    log2_enrichment,
            })


# ============================================================
# RESULTS
# ============================================================

effects = pd.DataFrame(
    effect_rows
)

qc = pd.DataFrame(
    qc_rows
)

excluded = pd.DataFrame(
    excluded_rows
)


effects_path = (
    OUT
    / "full_spatial_neighborhood_effects.csv"
)

qc_path = (
    OUT
    / "full_spatial_graph_qc.csv"
)

excluded_path = (
    OUT
    / "full_spatial_excluded_samples.csv"
)


effects.to_csv(
    effects_path,
    index=False,
)

qc.to_csv(
    qc_path,
    index=False,
)

excluded.to_csv(
    excluded_path,
    index=False,
)


# ============================================================
# RADIUS STABILITY
# ============================================================

stability_rows = []

if not effects.empty:

    for (
        dataset_id,
        sample_id,
        metric,
    ), sub in effects.groupby(
        [
            "dataset_id",
            "sample_id",
            "metric",
        ]
    ):

        primary = sub[
            sub[
                "radius_multiplier"
            ]
            ==
            PRIMARY_RADIUS
        ]

        if primary.empty:
            continue

        primary_ratio = float(
            primary.iloc[0][
                "enrichment_ratio"
            ]
        )

        ratios = (
            sub[
                "enrichment_ratio"
            ]
            .astype(float)
            .to_numpy()
        )

        log2_vals = (
            sub[
                "log2_enrichment"
            ]
            .astype(float)
            .to_numpy()
        )

        finite = log2_vals[
            np.isfinite(
                log2_vals
            )
        ]

        if len(finite):
            signs = np.sign(
                finite
            )

            direction_stable = (
                len(
                    np.unique(signs)
                )
                <= 1
            )
        else:
            direction_stable = False

        stability_rows.append({
            "dataset_id":
                dataset_id,

            "sample_id":
                sample_id,

            "metric":
                metric,

            "primary_enrichment_ratio":
                primary_ratio,

            "min_ratio":
                float(
                    np.nanmin(ratios)
                ),

            "max_ratio":
                float(
                    np.nanmax(ratios)
                ),

            "ratio_range":
                float(
                    np.nanmax(ratios)
                    -
                    np.nanmin(ratios)
                ),

            "direction_stable_across_radii":
                direction_stable,
        })


stability = pd.DataFrame(
    stability_rows
)

stability_path = (
    OUT
    / "full_spatial_radius_stability.csv"
)

stability.to_csv(
    stability_path,
    index=False,
)


# ============================================================
# PRINT SUMMARY
# ============================================================

print()
print("=" * 110)
print("FULL SPATIAL ANALYSIS SUMMARY")
print("=" * 110)

primary_qc = (
    qc[
        qc[
            "radius_multiplier"
        ]
        ==
        PRIMARY_RADIUS
    ]
    if not qc.empty
    else pd.DataFrame()
)

if not primary_qc.empty:

    summary = (
        primary_qc
        .groupby("dataset_id")
        .agg(
            n_samples=(
                "sample_id",
                "nunique",
            ),
            median_match_fraction=(
                "match_fraction",
                "median",
            ),
            median_degree=(
                "median_degree",
                "median",
            ),
            median_pct_isolated=(
                "pct_isolated",
                "median",
            ),
        )
        .reset_index()
    )

    print(
        summary.to_string(
            index=False
        )
    )


print()
print("=" * 110)
print("PRIMARY EFFECT COUNTS")
print("=" * 110)

primary_effects = (
    effects[
        effects[
            "radius_multiplier"
        ]
        ==
        PRIMARY_RADIUS
    ]
    if not effects.empty
    else pd.DataFrame()
)

if not primary_effects.empty:

    print(
        primary_effects
        .groupby(
            [
                "dataset_id",
                "metric",
            ]
        )
        .agg(
            n_samples=(
                "sample_id",
                "nunique",
            ),
            median_enrichment=(
                "enrichment_ratio",
                "median",
            ),
        )
        .reset_index()
        .to_string(
            index=False
        )
    )


print()
print("=" * 110)
print("EXCLUSIONS")
print("=" * 110)

if excluded.empty:

    print(
        "No samples excluded."
    )

else:

    print(
        excluded[
            [
                c
                for c in [
                    "dataset_id",
                    "sample_id",
                    "reason",
                    "n_matched",
                    "match_fraction",
                ]
                if c in excluded.columns
            ]
        ].to_string(
            index=False
        )
    )


print()
print("Saved:")
print(effects_path)
print(qc_path)
print(stability_path)
print(excluded_path)


# ============================================================
# VALIDATE AGAINST THE EXISTING V1 SPATIAL OUTPUTS
# ============================================================
# Do not use disease labels or run inference during this comparison.
old_dir = V3
old_path = old_dir / "full_spatial_neighborhood_effects.csv"
if not old_path.is_file():
    raise FileNotFoundError(f"V1 baseline missing: {old_path}")
old = pd.read_csv(old_path)
keys = ["dataset_id", "sample_id", "metric", "radius_multiplier"]
cols = ["n_spots", "observed_exposure", "expected_exposure", "enrichment_ratio", "log2_enrichment"]
if old.duplicated(keys).any() or effects.duplicated(keys).any():
    raise RuntimeError("Duplicate spatial effect keys")
comparison = old[keys + cols].merge(effects[keys + cols], on=keys, how="left", suffixes=("_v3", "_v4"), indicator=True, validate="one_to_one")
comparison["reproduced"] = comparison["_merge"].eq("both")
for c in cols:
    comparison[c + "_matches"] = np.isclose(comparison[c + "_v3"], comparison[c + "_v4"], rtol=1e-9, atol=1e-10, equal_nan=True)
    comparison["reproduced"] &= comparison[c + "_matches"]
comparison.to_csv(OUT / "v3_reproduction_check.csv", index=False)
print("\nV3 spatial effect reproduction by dataset (all original radii):")
print(comparison.groupby("dataset_id")["reproduced"].agg(["sum", "count"]).to_string())
if not comparison["reproduced"].all():
    raise RuntimeError("V3 effects did not all reproduce; inspect v3_reproduction_check.csv.")
print("All V3 spatial effect rows reproduced within numerical tolerance.")

# Require the full expected output before running the annotation analysis.
if len(old) != 1056 or len(effects) != 1068 or effects[["dataset_id", "sample_id"]].drop_duplicates().shape[0] != 178 or not excluded.empty:
    raise RuntimeError("Unexpected spatial coverage; inspect outputs before proceeding")
if not np.isfinite(effects["log2_enrichment"]).all():
    raise RuntimeError("Nonfinite spatial effects")
print("Validated V4: 178 sections; 1068 effect rows; 1056 V3 rows reproduced.")
