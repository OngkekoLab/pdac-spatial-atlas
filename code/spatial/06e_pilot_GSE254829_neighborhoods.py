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

WORKSPACE = (
    ROOT
    / "04_DATASET_WORKSPACES"
    / "GSE254829"
)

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
    / "pilot_GSE254829"
)

OUT.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# SETTINGS
# ============================================================

N_PERM = 200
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
# HELPERS
# ============================================================

def load_abundance(path, sample_id):

    x = pd.read_csv(path)

    if "spot_id" not in x.columns:
        raise ValueError(
            f"{sample_id}: spot_id missing"
        )

    rename = {}

    for ct in CELL_TYPES:

        raw = ABUND_PREFIX + ct

        if raw not in x.columns:
            raise ValueError(
                f"{sample_id}: missing abundance column {raw}"
            )

        rename[raw] = ct

    x = x.rename(columns=rename)

    x["barcode"] = (
        x["spot_id"]
        .astype(str)
        .str.split("__")
        .str[-1]
    )

    # Convert absolute cell2location abundance to
    # within-location proportions.
    total = x[CELL_TYPES].sum(axis=1)

    valid = total > 0

    x = x.loc[valid].copy()

    total = total.loc[valid]

    x[CELL_TYPES] = (
        x[CELL_TYPES]
        .div(total, axis=0)
    )

    return x


def load_positions(path):

    # Old Space Ranger format: headerless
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

            # If first row was actually a header,
            # this catches it.
            if str(p.iloc[0]["barcode"]).lower() in [
                "barcode",
                "barcodes",
            ]:
                raise ValueError

            return p

    except Exception:
        pass

    # New Space Ranger format: headered
    p = pd.read_csv(path)

    rename = {
        "pxl_row_in_fullres": "pxl_row",
        "pxl_col_in_fullres": "pxl_col",
    }

    p = p.rename(columns=rename)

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
            f"Position table missing columns: {missing}"
        )

    return p[required]


def build_graph(coords):

    tree = cKDTree(coords)

    dists, _ = tree.query(
        coords,
        k=2,
    )

    nn_dist = dists[:, 1]

    median_nn = float(
        np.median(
            nn_dist[np.isfinite(nn_dist)]
        )
    )

    # First-ring radius.
    # Slightly above expected nearest-neighbor spacing
    # to tolerate coordinate variation without bridging
    # large tissue gaps.
    radius = median_nn * 1.35

    pairs = list(
        tree.query_pairs(
            r=radius
        )
    )

    if not pairs:
        raise ValueError(
            "No spatial neighbor pairs identified."
        )

    rows = []
    cols = []

    for i, j in pairs:

        rows.extend([i, j])
        cols.extend([j, i])

    data = np.ones(
        len(rows),
        dtype=float,
    )

    A = csr_matrix(
        (
            data,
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

    return A, degree, median_nn, radius


def exposure_score(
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

    weights = source.copy()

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


def permutation_test(
    source,
    target,
    adjacency,
    degree,
    rng,
):

    observed = exposure_score(
        source,
        target,
        adjacency,
        degree,
    )

    null = np.empty(
        N_PERM,
        dtype=float,
    )

    for b in range(N_PERM):

        perm_target = rng.permutation(
            target
        )

        null[b] = exposure_score(
            source,
            perm_target,
            adjacency,
            degree,
        )

    null_mean = float(
        np.nanmean(null)
    )

    null_sd = float(
        np.nanstd(
            null,
            ddof=1,
        )
    )

    if null_sd > 0:

        z = (
            observed
            - null_mean
        ) / null_sd

    else:
        z = np.nan

    if null_mean > 0:

        enrichment_ratio = (
            observed
            / null_mean
        )

    else:
        enrichment_ratio = np.nan

    # Empirical two-sided permutation p-value.
    center = null_mean

    obs_dev = abs(
        observed - center
    )

    null_dev = np.abs(
        null - center
    )

    p_empirical = (
        1
        + np.sum(
            null_dev >= obs_dev
        )
    ) / (
        N_PERM + 1
    )

    return {
        "observed": observed,
        "null_mean": null_mean,
        "null_sd": null_sd,
        "z_score": z,
        "enrichment_ratio":
            enrichment_ratio,
        "permutation_p":
            p_empirical,
    }


# ============================================================
# LOAD MANIFEST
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
# RUN SAMPLES
# ============================================================

rng = np.random.default_rng(
    RANDOM_SEED
)

summary_rows = []
qc_rows = []

files = sorted(
    ABUND_ROOT.rglob(
        "*_abundance_mean.csv"
    )
)

print(
    f"Found {len(files)} abundance tables."
)


for abundance_path in files:

    sample_id = (
        abundance_path.name
        .replace(
            "_abundance_mean.csv",
            "",
        )
    )

    print(
        "\n" + "=" * 80
    )
    print(sample_id)
    print("=" * 80)

    if sample_id not in manifest_map:

        print(
            "SKIP: sample absent from manifest"
        )

        continue

    raw_rel = Path(
        manifest_map[sample_id]
    )

    sample_raw = (
        WORKSPACE
        / raw_rel
    )

    position_candidates = [
        sample_raw
        / "spatial"
        / "tissue_positions.csv",

        sample_raw
        / "spatial"
        / "tissue_positions_list.csv",
    ]

    positions_path = None

    for candidate in position_candidates:

        if candidate.exists():

            positions_path = candidate
            break

    if positions_path is None:

        print(
            "SKIP: no tissue positions file"
        )

        continue

    abund = load_abundance(
        abundance_path,
        sample_id,
    )

    pos = load_positions(
        positions_path
    )

    pos["barcode"] = (
        pos["barcode"]
        .astype(str)
    )

    # Use tissue locations only.
    pos["in_tissue"] = pd.to_numeric(
        pos["in_tissue"],
        errors="coerce",
    )

    pos = pos[
        pos["in_tissue"] == 1
    ].copy()

    merged = abund.merge(
        pos,
        on="barcode",
        how="inner",
        validate="one_to_one",
    )

    n_abundance = len(abund)
    n_positions = len(pos)
    n_matched = len(merged)

    match_fraction = (
        n_matched
        / n_abundance
        if n_abundance
        else np.nan
    )

    print(
        f"abundance spots: {n_abundance}"
    )

    print(
        f"matched spots:   {n_matched}"
    )

    print(
        f"match fraction:  {match_fraction:.3f}"
    )

    if n_matched < 10:

        print(
            "SKIP: insufficient matched spots"
        )

        continue

    coords = merged[
        [
            "pxl_col",
            "pxl_row",
        ]
    ].astype(float).to_numpy()

    A, degree, median_nn, radius = (
        build_graph(coords)
    )

    epithelial = (
        merged["Ductal_Normal"].to_numpy()
        + merged["Ductal_Metaplastic"].to_numpy()
        + merged["Malignant_Epithelial"].to_numpy()
    )

    caf = (
        merged["CAF"]
        .to_numpy()
    )

    myeloid = (
        merged["Macrophage"].to_numpy()
        + merged["Monocyte"].to_numpy()
    )

    epithelial_caf = permutation_test(
        epithelial,
        caf,
        A,
        degree,
        rng,
    )

    epithelial_myeloid = permutation_test(
        epithelial,
        myeloid,
        A,
        degree,
        rng,
    )

    for metric_name, result in [
        (
            "epithelial_CAF",
            epithelial_caf,
        ),
        (
            "epithelial_myeloid",
            epithelial_myeloid,
        ),
    ]:

        summary_rows.append({
            "dataset_id":
                "GSE254829",

            "sample_id":
                sample_id,

            "metric":
                metric_name,

            "n_spots":
                n_matched,

            "observed":
                result["observed"],

            "null_mean":
                result["null_mean"],

            "null_sd":
                result["null_sd"],

            "z_score":
                result["z_score"],

            "enrichment_ratio":
                result["enrichment_ratio"],

            "permutation_p":
                result["permutation_p"],

            "n_permutations":
                N_PERM,

            "mean_epithelial_proportion":
                float(
                    np.mean(epithelial)
                ),

            "mean_CAF_proportion":
                float(
                    np.mean(caf)
                ),

            "mean_myeloid_proportion":
                float(
                    np.mean(myeloid)
                ),
        })

    qc_rows.append({
        "dataset_id":
            "GSE254829",

        "sample_id":
            sample_id,

        "abundance_path":
            str(abundance_path),

        "positions_path":
            str(positions_path),

        "n_abundance_spots":
            n_abundance,

        "n_position_spots":
            n_positions,

        "n_matched_spots":
            n_matched,

        "match_fraction":
            match_fraction,

        "median_nn_distance":
            median_nn,

        "neighbor_radius":
            radius,

        "n_edges":
            int(A.nnz / 2),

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


# ============================================================
# SAVE
# ============================================================

summary = pd.DataFrame(
    summary_rows
)

qc = pd.DataFrame(
    qc_rows
)

summary.to_csv(
    OUT
    / "GSE254829_pilot_neighborhood_scores.csv",
    index=False,
)

qc.to_csv(
    OUT
    / "GSE254829_pilot_spatial_graph_qc.csv",
    index=False,
)

print(
    "\n"
    + "=" * 100
)

print(
    "PILOT NEIGHBORHOOD RESULTS"
)

print(
    "=" * 100
)

if summary.empty:

    print(
        "No samples successfully analyzed."
    )

else:

    print(
        summary[
            [
                "sample_id",
                "metric",
                "n_spots",
                "z_score",
                "enrichment_ratio",
                "permutation_p",
            ]
        ].to_string(
            index=False
        )
    )

print(
    "\n"
    + "=" * 100
)

print(
    "SPATIAL GRAPH QC"
)

print(
    "=" * 100
)

if not qc.empty:

    print(
        qc[
            [
                "sample_id",
                "n_matched_spots",
                "match_fraction",
                "median_degree",
                "pct_isolated",
            ]
        ].to_string(
            index=False
        )
    )

print("\nSaved:")
print(
    OUT
    / "GSE254829_pilot_neighborhood_scores.csv"
)

print(
    OUT
    / "GSE254829_pilot_spatial_graph_qc.csv"
)
