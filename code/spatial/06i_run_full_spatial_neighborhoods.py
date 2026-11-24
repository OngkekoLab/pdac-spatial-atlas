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
    / "full_spatial"
)

OUT.mkdir(
    parents=True,
    exist_ok=True,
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

        manifest = (
            GSE254829_WORKSPACE
            / "metadata"
            / "sample_manifest.csv"
        )

        if not manifest.exists():
            return None, "missing_GSE254829_manifest"

        m = pd.read_csv(
            manifest,
            dtype=str,
        )

        hit = m[
            m["sample_id"] == sample_id
        ]

        if hit.empty:
            return None, "sample_not_in_GSE254829_manifest"

        raw_rel = Path(
            hit.iloc[0]["path"]
        )

        raw_dir = (
            GSE254829_WORKSPACE
            / raw_rel
        )

        candidates = [
            raw_dir
            / "spatial"
            / "tissue_positions.csv",

            raw_dir
            / "spatial"
            / "tissue_positions_list.csv",
        ]

        for p in candidates:
            if p.exists():
                return p, "GSE254829_workspace"

        return None, "no_GSE254829_coordinate_file"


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

abundance_files = sorted(
    ABUND_ROOT.rglob(
        "*_abundance_mean.csv"
    )
)

print(
    f"Found {len(abundance_files)} "
    f"abundance tables."
)


for abundance_path in abundance_files:

    rel = abundance_path.relative_to(
        ABUND_ROOT
    )

    if len(rel.parts) < 2:
        continue

    dataset_id = (
        rel.parts[0]
    )

    sample_id = (
        abundance_sample_id(
            abundance_path
        )
    )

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
