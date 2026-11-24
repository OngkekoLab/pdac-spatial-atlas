#!/usr/bin/env python3

from pathlib import Path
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

WORKSPACE = ROOT / "04_DATASET_WORKSPACES" / "GSE254829"

ABUND_ROOT = (
    ROOT
    / "05_SUBMITTED_RESULTS"
    / "Cell_Type_Abundance_Tables"
    / "GSE254829"
)

MANIFEST = (
    WORKSPACE
    / "metadata"
    / "sample_manifest.csv"
)

OUT = (
    ROOT
    / "07_ANALYSIS"
    / "06_SPATIAL_NEIGHBORHOODS"
    / "results"
    / "metric_validation_GSE254829"
)

OUT.mkdir(parents=True, exist_ok=True)


# ============================================================
# SETTINGS
# ============================================================

RADIUS_MULTIPLIERS = [1.20, 1.35, 1.50]

PRIMARY_RADIUS_MULTIPLIER = 1.35

# Used only to estimate expected exposure under random
# within-sample spatial mixing. NOT used for inference.
N_NULL_PERMUTATIONS = 500

RANDOM_SEED = 20261103

ABUND_PREFIX = "meanscell_abundance_w_sf_"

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
# IO HELPERS
# ============================================================

def load_abundance(path, sample_id):

    df = pd.read_csv(path)

    if "spot_id" not in df.columns:
        raise ValueError(
            f"{sample_id}: spot_id column missing"
        )

    rename = {}

    for ct in CELL_TYPES:

        raw_col = ABUND_PREFIX + ct

        if raw_col not in df.columns:
            raise ValueError(
                f"{sample_id}: missing {raw_col}"
            )

        rename[raw_col] = ct

    df = df.rename(columns=rename)

    df["barcode"] = (
        df["spot_id"]
        .astype(str)
        .str.split("__")
        .str[-1]
    )

    # Convert absolute cell2location abundance estimates
    # into within-spot composition.
    totals = df[CELL_TYPES].sum(axis=1)

    valid = totals > 0

    df = df.loc[valid].copy()

    totals = totals.loc[valid]

    df[CELL_TYPES] = (
        df[CELL_TYPES]
        .div(totals, axis=0)
    )

    return df


def load_positions(path):

    # Try classic headerless Space Ranger format.
    try:

        p = pd.read_csv(
            path,
            header=None,
        )

        if p.shape[1] >= 6:

            p = p.iloc[:, :6]

            p.columns = [
                "barcode",
                "in_tissue",
                "array_row",
                "array_col",
                "pxl_row",
                "pxl_col",
            ]

            if str(
                p.iloc[0]["barcode"]
            ).lower() not in [
                "barcode",
                "barcodes",
            ]:
                return p

    except Exception:
        pass

    # New headered Space Ranger format.
    p = pd.read_csv(path)

    p = p.rename(
        columns={
            "pxl_row_in_fullres": "pxl_row",
            "pxl_col_in_fullres": "pxl_col",
        }
    )

    required = [
        "barcode",
        "in_tissue",
        "array_row",
        "array_col",
        "pxl_row",
        "pxl_col",
    ]

    missing = [
        c for c in required
        if c not in p.columns
    ]

    if missing:
        raise ValueError(
            f"Missing coordinate columns: {missing}"
        )

    return p[required]


# ============================================================
# GRAPH
# ============================================================

def build_graph(coords, radius_multiplier):

    tree = cKDTree(coords)

    distances, _ = tree.query(
        coords,
        k=2,
    )

    nearest_neighbor = distances[:, 1]

    finite_nn = nearest_neighbor[
        np.isfinite(nearest_neighbor)
    ]

    median_nn = float(
        np.median(finite_nn)
    )

    radius = (
        median_nn
        * radius_multiplier
    )

    pairs = list(
        tree.query_pairs(
            r=radius
        )
    )

    if len(pairs) == 0:
        raise ValueError(
            "No spatial edges identified"
        )

    rows = []
    cols = []

    for i, j in pairs:

        rows.extend([i, j])
        cols.extend([j, i])

    A = csr_matrix(
        (
            np.ones(
                len(rows),
                dtype=float,
            ),
            (rows, cols),
        ),
        shape=(
            len(coords),
            len(coords),
        ),
    )

    degree = np.asarray(
        A.sum(axis=1)
    ).ravel()

    return (
        A,
        degree,
        median_nn,
        radius,
    )


# ============================================================
# SPATIAL EFFECT
# ============================================================

def neighborhood_exposure(
    source,
    target,
    adjacency,
    degree,
):

    valid = degree > 0

    neighbor_target = np.zeros(
        len(target),
        dtype=float,
    )

    neighbor_target[valid] = (
        adjacency[valid] @ target
    ) / degree[valid]

    source_weights = source.copy()

    source_weights[~valid] = 0

    denominator = source_weights.sum()

    if denominator <= 0:
        return np.nan

    return float(
        np.dot(
            source_weights,
            neighbor_target,
        )
        / denominator
    )


def estimate_expected_exposure(
    source,
    target,
    adjacency,
    degree,
    rng,
):

    null_values = np.empty(
        N_NULL_PERMUTATIONS,
        dtype=float,
    )

    for i in range(
        N_NULL_PERMUTATIONS
    ):

        shuffled_target = rng.permutation(
            target
        )

        null_values[i] = (
            neighborhood_exposure(
                source,
                shuffled_target,
                adjacency,
                degree,
            )
        )

    return {
        "expected_exposure":
            float(
                np.nanmean(
                    null_values
                )
            ),

        "null_sd":
            float(
                np.nanstd(
                    null_values,
                    ddof=1,
                )
            ),
    }


def calculate_metric(
    source,
    target,
    adjacency,
    degree,
    rng,
):

    observed = neighborhood_exposure(
        source,
        target,
        adjacency,
        degree,
    )

    null_result = (
        estimate_expected_exposure(
            source,
            target,
            adjacency,
            degree,
            rng,
        )
    )

    expected = (
        null_result[
            "expected_exposure"
        ]
    )

    if (
        np.isfinite(expected)
        and expected > 0
    ):
        enrichment_ratio = (
            observed / expected
        )
    else:
        enrichment_ratio = np.nan

    # Symmetric log effect:
    # 0 = neutral
    # >0 = enrichment
    # <0 = depletion
    if (
        np.isfinite(
            enrichment_ratio
        )
        and enrichment_ratio > 0
    ):
        log2_enrichment = float(
            np.log2(
                enrichment_ratio
            )
        )
    else:
        log2_enrichment = np.nan

    return {
        "observed_exposure":
            observed,

        "expected_exposure":
            expected,

        "enrichment_ratio":
            enrichment_ratio,

        "log2_enrichment":
            log2_enrichment,

        "null_sd":
            null_result["null_sd"],
    }


# ============================================================
# LOAD SAMPLE MANIFEST
# ============================================================

manifest = pd.read_csv(
    MANIFEST,
    dtype=str,
)

manifest_map = dict(
    zip(
        manifest["sample_id"],
        manifest["path"],
    )
)


# ============================================================
# RUN
# ============================================================

rng = np.random.default_rng(
    RANDOM_SEED
)

effect_rows = []
graph_rows = []

abundance_files = sorted(
    ABUND_ROOT.rglob(
        "*_abundance_mean.csv"
    )
)

print(
    f"Found {len(abundance_files)} abundance tables."
)


for abundance_path in abundance_files:

    sample_id = (
        abundance_path.name
        .replace(
            "_abundance_mean.csv",
            "",
        )
    )

    print()
    print("=" * 80)
    print(sample_id)
    print("=" * 80)

    if sample_id not in manifest_map:

        print(
            "SKIP: sample not found in manifest"
        )
        continue

    sample_raw = (
        WORKSPACE
        / Path(
            manifest_map[sample_id]
        )
    )

    candidates = [
        sample_raw
        / "spatial"
        / "tissue_positions.csv",

        sample_raw
        / "spatial"
        / "tissue_positions_list.csv",
    ]

    positions_path = next(
        (
            p for p in candidates
            if p.exists()
        ),
        None,
    )

    if positions_path is None:

        print(
            "SKIP: no spatial positions"
        )
        continue

    abundance = load_abundance(
        abundance_path,
        sample_id,
    )

    positions = load_positions(
        positions_path
    )

    positions["barcode"] = (
        positions["barcode"]
        .astype(str)
    )

    positions["in_tissue"] = (
        pd.to_numeric(
            positions["in_tissue"],
            errors="coerce",
        )
    )

    positions = positions[
        positions["in_tissue"] == 1
    ].copy()

    merged = abundance.merge(
        positions,
        on="barcode",
        how="inner",
        validate="one_to_one",
    )

    n_abundance = len(
        abundance
    )

    n_matched = len(
        merged
    )

    match_fraction = (
        n_matched / n_abundance
        if n_abundance > 0
        else np.nan
    )

    print(
        f"Matched {n_matched}/{n_abundance} "
        f"({match_fraction:.3f})"
    )

    if n_matched < 10:
        print(
            "SKIP: insufficient matched spots"
        )
        continue

    coords = (
        merged[
            [
                "pxl_col",
                "pxl_row",
            ]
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

        (
            A,
            degree,
            median_nn,
            radius,
        ) = build_graph(
            coords,
            radius_multiplier,
        )

        graph_rows.append({
            "dataset_id":
                "GSE254829",

            "sample_id":
                sample_id,

            "radius_multiplier":
                radius_multiplier,

            "n_spots":
                n_matched,

            "match_fraction":
                match_fraction,

            "median_nn_distance":
                median_nn,

            "radius":
                radius,

            "n_edges":
                int(
                    A.nnz / 2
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
        })

        for (
            metric_name,
            target,
        ) in targets.items():

            result = (
                calculate_metric(
                    epithelial,
                    target,
                    A,
                    degree,
                    rng,
                )
            )

            effect_rows.append({
                "dataset_id":
                    "GSE254829",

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
                        PRIMARY_RADIUS_MULTIPLIER
                    ),

                "n_spots":
                    n_matched,

                "observed_exposure":
                    result[
                        "observed_exposure"
                    ],

                "expected_exposure":
                    result[
                        "expected_exposure"
                    ],

                "enrichment_ratio":
                    result[
                        "enrichment_ratio"
                    ],

                "log2_enrichment":
                    result[
                        "log2_enrichment"
                    ],

                "mean_epithelial":
                    float(
                        np.mean(
                            epithelial
                        )
                    ),

                "mean_target":
                    float(
                        np.mean(
                            target
                        )
                    ),
            })


# ============================================================
# SAVE RAW VALIDATION RESULTS
# ============================================================

effects = pd.DataFrame(
    effect_rows
)

graph_qc = pd.DataFrame(
    graph_rows
)

effects_path = (
    OUT
    / "GSE254829_spatial_metric_radius_sensitivity.csv"
)

graph_path = (
    OUT
    / "GSE254829_spatial_graph_radius_sensitivity.csv"
)

effects.to_csv(
    effects_path,
    index=False,
)

graph_qc.to_csv(
    graph_path,
    index=False,
)


# ============================================================
# SUMMARIZE STABILITY
# ============================================================

stability_rows = []

if not effects.empty:

    for (
        sample_id,
        metric,
    ), sub in effects.groupby(
        [
            "sample_id",
            "metric",
        ]
    ):

        primary = sub[
            sub[
                "radius_multiplier"
            ]
            ==
            PRIMARY_RADIUS_MULTIPLIER
        ]

        primary_ratio = (
            primary[
                "enrichment_ratio"
            ].iloc[0]
            if len(primary)
            else np.nan
        )

        ratios = (
            sub[
                "enrichment_ratio"
            ]
            .astype(float)
            .to_numpy()
        )

        log2_values = (
            sub[
                "log2_enrichment"
            ]
            .astype(float)
            .to_numpy()
        )

        # Direction relative to neutral ratio = 1
        signs = np.sign(
            log2_values
        )

        finite_signs = signs[
            np.isfinite(signs)
        ]

        direction_stable = (
            len(
                np.unique(
                    finite_signs
                )
            )
            <= 1
        )

        stability_rows.append({
            "dataset_id":
                "GSE254829",

            "sample_id":
                sample_id,

            "metric":
                metric,

            "primary_enrichment_ratio":
                primary_ratio,

            "min_enrichment_ratio":
                float(
                    np.nanmin(
                        ratios
                    )
                ),

            "max_enrichment_ratio":
                float(
                    np.nanmax(
                        ratios
                    )
                ),

            "range_enrichment_ratio":
                float(
                    np.nanmax(
                        ratios
                    )
                    -
                    np.nanmin(
                        ratios
                    )
                ),

            "direction_stable_across_radii":
                bool(
                    direction_stable
                ),
        })


stability = pd.DataFrame(
    stability_rows
)

stability_path = (
    OUT
    / "GSE254829_spatial_metric_stability_summary.csv"
)

stability.to_csv(
    stability_path,
    index=False,
)


# ============================================================
# PRINT RESULTS
# ============================================================

print()
print("=" * 100)
print("PRIMARY SPATIAL EFFECTS — RADIUS 1.35")
print("=" * 100)

primary = effects[
    effects[
        "radius_multiplier"
    ]
    ==
    PRIMARY_RADIUS_MULTIPLIER
].copy()

if not primary.empty:

    print(
        primary[
            [
                "sample_id",
                "metric",
                "n_spots",
                "observed_exposure",
                "expected_exposure",
                "enrichment_ratio",
                "log2_enrichment",
            ]
        ]
        .sort_values(
            [
                "sample_id",
                "metric",
            ]
        )
        .to_string(
            index=False
        )
    )


print()
print("=" * 100)
print("RADIUS SENSITIVITY")
print("=" * 100)

if not stability.empty:

    print(
        stability[
            [
                "sample_id",
                "metric",
                "primary_enrichment_ratio",
                "min_enrichment_ratio",
                "max_enrichment_ratio",
                "range_enrichment_ratio",
                "direction_stable_across_radii",
            ]
        ]
        .sort_values(
            [
                "sample_id",
                "metric",
            ]
        )
        .to_string(
            index=False
        )
    )


print()
print("=" * 100)
print("PRIMARY GRAPH QC — RADIUS 1.35")
print("=" * 100)

primary_qc = graph_qc[
    graph_qc[
        "radius_multiplier"
    ]
    ==
    PRIMARY_RADIUS_MULTIPLIER
].copy()

if not primary_qc.empty:

    print(
        primary_qc[
            [
                "sample_id",
                "n_spots",
                "match_fraction",
                "median_degree",
                "mean_degree",
                "pct_isolated",
            ]
        ]
        .sort_values(
            "sample_id"
        )
        .to_string(
            index=False
        )
    )


print()
print("Saved:")
print(effects_path)
print(graph_path)
print(stability_path)
