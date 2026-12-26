#!/usr/bin/env python3

from pathlib import Path
import re
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu


# ============================================================
# PATHS
# ============================================================

ROOT = Path(
    "/expanse/lustre/scratch/rchhabra1/temp_project/"
    "PancSpatial/PDAC_lab_handoff"
)

SPATIAL = (
    ROOT
    / "07_ANALYSIS"
    / "06_SPATIAL_NEIGHBORHOODS"
    / "results"
    / "full_spatial"
    / "full_spatial_neighborhood_effects.csv"
)

META = (
    ROOT
    / "06_ATLAS_INTEGRATION"
    / "frozen"
    / "PDAC_ATLAS_V1"
    / "atlas_sample_harmonization.csv"
)

OUT = (
    ROOT
    / "07_ANALYSIS"
    / "06_SPATIAL_NEIGHBORHOODS"
    / "results"
    / "disease_comparisons"
)

OUT.mkdir(
    parents=True,
    exist_ok=True
)

PRIMARY_RADIUS = 1.35


# ============================================================
# HELPERS
# ============================================================

def clean_string(x):

    if pd.isna(x):
        return ""

    return str(x).strip()


def norm(x):

    x = clean_string(x).lower()

    x = re.sub(
        r"[^a-z0-9]+",
        "_",
        x
    )

    return x.strip("_")


def to_bool(x):

    if isinstance(x, bool):
        return x

    return norm(x) in {
        "true",
        "1",
        "yes",
        "y"
    }


def canonical_analysis_group(row):

    group = norm(
        row.get(
            "canonical_atlas_group",
            ""
        )
    )

    subtype = norm(
        row.get(
            "normal_subtype",
            ""
        )
    )

    treatment = norm(
        row.get(
            "treatment_status",
            ""
        )
    )

    # ----------------------------------------
    # Normal tissue
    # ----------------------------------------

    if group == "normal":

        if subtype == "healthy":
            return "Healthy"

        if subtype in {
            "adjacent",
            "adjacent_normal",
            "tumor_adjacent"
        }:
            return "Adjacent_Normal"

        return "Normal_Other"


    # ----------------------------------------
    # Comparators / precursors
    # ----------------------------------------

    if group in {
        "cp",
        "chronic_pancreatitis"
    }:
        return "CP"

    if group in {
        "t2d",
        "type_2_diabetes",
        "type2_diabetes"
    }:
        return "T2D"

    if group == "panin":
        return "PanIN"

    if group == "ipmn":
        return "IPMN"


    # ----------------------------------------
    # Primary PDAC
    # ----------------------------------------

    if group in {
        "primary_pdac",
        "pdac",
        "primary"
    }:

        # Explicitly treatment-naive only.
        if (
            "treatment_naive" in treatment
            or
            treatment == "naive"
        ):
            return "Primary_PDAC_TreatmentNaive"

        if (
            "post_neoadjuvant" in treatment
            or
            "neoadjuvant" in treatment
        ):
            return "Primary_PDAC_PostNeoadjuvant"

        if (
            "treated" in treatment
            or
            "refractory" in treatment
        ):
            return "Primary_PDAC_Treated"

        return "Primary_PDAC_TreatmentUnknown"


    # ----------------------------------------
    # Metastasis
    # ----------------------------------------

    if group in {
        "metastasis",
        "metastatic",
        "metastatic_pdac"
    }:
        return "Metastasis"

    return clean_string(
        row.get(
            "canonical_atlas_group",
            ""
        )
    )


def analysis_unit_id(row):

    dataset = clean_string(
        row["dataset_id"]
    )

    patient = clean_string(
        row.get(
            "patient_id",
            ""
        )
    )

    if (
        patient
        and norm(patient)
        not in {
            "na",
            "nan",
            "none",
            "unknown",
            "not_available"
        }
    ):
        return (
            dataset
            + "::PATIENT::"
            + patient
        )

    return (
        dataset
        + "::SAMPLE::"
        + clean_string(
            row["sample_id"]
        )
    )


# ============================================================
# LOAD
# ============================================================

spatial = pd.read_csv(
    SPATIAL
)

meta = pd.read_csv(
    META
)


# ============================================================
# PRIMARY RADIUS ONLY
# ============================================================

spatial = spatial[
    np.isclose(
        spatial[
            "radius_multiplier"
        ].astype(float),
        PRIMARY_RADIUS
    )
].copy()


# ============================================================
# METADATA UNIQUENESS
# ============================================================

dup = meta.duplicated(
    subset=[
        "dataset_id",
        "sample_id"
    ],
    keep=False
)

if dup.any():

    bad = meta.loc[
        dup,
        [
            "dataset_id",
            "sample_id"
        ]
    ]

    raise RuntimeError(
        "Duplicate metadata keys found:\n"
        + bad.to_string(
            index=False
        )
    )


# ============================================================
# JOIN
# ============================================================

joined = spatial.merge(
    meta,
    on=[
        "dataset_id",
        "sample_id"
    ],
    how="left",
    validate="many_to_one",
    indicator=True
)

unmatched = joined[
    joined["_merge"]
    !=
    "both"
].copy()

if not unmatched.empty:

    print(
        "\nWARNING: spatial samples "
        "without frozen metadata:"
    )

    print(
        unmatched[
            [
                "dataset_id",
                "sample_id"
            ]
        ]
        .drop_duplicates()
        .to_string(
            index=False
        )
    )


joined = joined[
    joined["_merge"]
    ==
    "both"
].copy()

joined = joined.drop(
    columns="_merge"
)


# ============================================================
# PRIMARY ATLAS FILTER
# ============================================================

joined[
    "include_primary"
] = joined[
    "include_in_primary_atlas"
].map(to_bool)

primary = joined[
    joined[
        "include_primary"
    ]
].copy()


# ============================================================
# ANALYSIS GROUP
# ============================================================

primary[
    "analysis_group"
] = primary.apply(
    canonical_analysis_group,
    axis=1
)

primary[
    "analysis_unit_id"
] = primary.apply(
    analysis_unit_id,
    axis=1
)


# ============================================================
# SAMPLE-LEVEL TABLE
# ============================================================

sample_cols = [
    "dataset_id",
    "sample_id",
    "patient_id",
    "analysis_unit_id",
    "analysis_group",
    "canonical_atlas_group",
    "normal_subtype",
    "treatment_status",
    "metric",
    "enrichment_ratio",
    "log2_enrichment",
    "any_integration_qc_flag",
    "sensitivity_analysis_flag",
    "inference_unit",
]

sample_table = primary[
    [
        c
        for c in sample_cols
        if c in primary.columns
    ]
].copy()


# ============================================================
# COLLAPSE REPEATED SLIDES TO ANALYSIS UNIT
# ============================================================

unit = (
    primary
    .groupby(
        [
            "dataset_id",
            "analysis_unit_id",
            "analysis_group",
            "metric",
        ],
        dropna=False
    )
    .agg(
        patient_id=(
            "patient_id",
            "first"
        ),

        n_spatial_samples=(
            "sample_id",
            "nunique"
        ),

        mean_log2_enrichment=(
            "log2_enrichment",
            "mean"
        ),

        median_log2_enrichment=(
            "log2_enrichment",
            "median"
        ),

        mean_enrichment_ratio=(
            "enrichment_ratio",
            "mean"
        ),
    )
    .reset_index()
)


# ============================================================
# GROUP INVENTORY
# ============================================================

inventory = (
    unit
    .groupby(
        [
            "analysis_group",
            "metric"
        ]
    )
    .agg(
        n_analysis_units=(
            "analysis_unit_id",
            "nunique"
        ),

        n_datasets=(
            "dataset_id",
            "nunique"
        ),

        median_log2_enrichment=(
            "mean_log2_enrichment",
            "median"
        ),

        mean_log2_enrichment=(
            "mean_log2_enrichment",
            "mean"
        ),
    )
    .reset_index()
)


# ============================================================
# FROZEN COMPARISONS
# ============================================================

COMPARISONS = [
    (
        "healthy_vs_cp",
        "Healthy",
        "CP"
    ),

    (
        "panin_vs_ipmn",
        "PanIN",
        "IPMN"
    ),

    (
        "panin_vs_pdac_strict_naive",
        "PanIN",
        "Primary_PDAC_TreatmentNaive"
    ),

    (
        "ipmn_vs_pdac_strict_naive",
        "IPMN",
        "Primary_PDAC_TreatmentNaive"
    ),
]


contrast_rows = []
pair_rows = []
loo_rows = []


for (
    comparison_id,
    group1,
    group2
) in COMPARISONS:

    for metric in sorted(
        unit[
            "metric"
        ].unique()
    ):

        sub = unit[
            unit[
                "metric"
            ]
            ==
            metric
        ].copy()

        g1 = sub[
            sub[
                "analysis_group"
            ]
            ==
            group1
        ].copy()

        g2 = sub[
            sub[
                "analysis_group"
            ]
            ==
            group2
        ].copy()

        x = (
            g1[
                "mean_log2_enrichment"
            ]
            .dropna()
            .astype(float)
            .to_numpy()
        )

        y = (
            g2[
                "mean_log2_enrichment"
            ]
            .dropna()
            .astype(float)
            .to_numpy()
        )


        # ------------------------------------
        # Overall effect
        # ------------------------------------

        if (
            len(x) > 0
            and
            len(y) > 0
        ):

            median1 = float(
                np.median(x)
            )

            median2 = float(
                np.median(y)
            )

            mean1 = float(
                np.mean(x)
            )

            mean2 = float(
                np.mean(y)
            )

            delta_median = (
                median2
                -
                median1
            )

            delta_mean = (
                mean2
                -
                mean1
            )

            try:

                mw = mannwhitneyu(
                    x,
                    y,
                    alternative="two-sided",
                    method="auto"
                )

                p_value = float(
                    mw.pvalue
                )

                u_stat = float(
                    mw.statistic
                )

            except Exception:

                p_value = np.nan
                u_stat = np.nan

        else:

            median1 = np.nan
            median2 = np.nan
            mean1 = np.nan
            mean2 = np.nan
            delta_median = np.nan
            delta_mean = np.nan
            p_value = np.nan
            u_stat = np.nan


        # ------------------------------------
        # Dataset-level summaries
        # ------------------------------------

        ds1 = (
            g1
            .groupby(
                "dataset_id"
            )[
                "mean_log2_enrichment"
            ]
            .median()
        )

        ds2 = (
            g2
            .groupby(
                "dataset_id"
            )[
                "mean_log2_enrichment"
            ]
            .median()
        )


        pair_deltas = []

        for d1, v1 in ds1.items():

            for d2, v2 in ds2.items():

                delta = float(
                    v2 - v1
                )

                pair_deltas.append(
                    delta
                )

                pair_rows.append({
                    "comparison_id":
                        comparison_id,

                    "metric":
                        metric,

                    "group_1":
                        group1,

                    "group_2":
                        group2,

                    "dataset_group1":
                        d1,

                    "dataset_group2":
                        d2,

                    "group1_dataset_median":
                        float(v1),

                    "group2_dataset_median":
                        float(v2),

                    "delta_group2_minus_group1":
                        delta,
                })


        overall_sign = (
            np.sign(
                delta_median
            )
            if np.isfinite(
                delta_median
            )
            else np.nan
        )

        if (
            len(pair_deltas) > 0
            and
            np.isfinite(
                overall_sign
            )
            and
            overall_sign != 0
        ):

            pair_signs = np.sign(
                np.asarray(
                    pair_deltas
                )
            )

            direction_agreement = float(
                np.mean(
                    pair_signs
                    ==
                    overall_sign
                )
            )

        else:

            direction_agreement = np.nan


        # ------------------------------------
        # Leave-one-dataset-out
        # ------------------------------------

        all_datasets = sorted(
            set(
                g1[
                    "dataset_id"
                ]
            )
            |
            set(
                g2[
                    "dataset_id"
                ]
            )
        )

        loo_signs = []

        for drop_ds in all_datasets:

            a = (
                g1[
                    g1[
                        "dataset_id"
                    ]
                    !=
                    drop_ds
                ][
                    "mean_log2_enrichment"
                ]
                .dropna()
                .astype(float)
                .to_numpy()
            )

            b = (
                g2[
                    g2[
                        "dataset_id"
                    ]
                    !=
                    drop_ds
                ][
                    "mean_log2_enrichment"
                ]
                .dropna()
                .astype(float)
                .to_numpy()
            )

            if (
                len(a) == 0
                or
                len(b) == 0
            ):

                loo_delta = np.nan
                same_direction = np.nan

            else:

                loo_delta = float(
                    np.median(b)
                    -
                    np.median(a)
                )

                if (
                    np.isfinite(
                        overall_sign
                    )
                    and
                    overall_sign != 0
                ):

                    same_direction = bool(
                        np.sign(
                            loo_delta
                        )
                        ==
                        overall_sign
                    )

                    loo_signs.append(
                        same_direction
                    )

                else:

                    same_direction = np.nan


            loo_rows.append({
                "comparison_id":
                    comparison_id,

                "metric":
                    metric,

                "dropped_dataset":
                    drop_ds,

                "n_group1_remaining":
                    len(a),

                "n_group2_remaining":
                    len(b),

                "loo_delta_median":
                    loo_delta,

                "same_direction_as_full":
                    same_direction,
            })


        if len(loo_signs):

            loo_agreement = float(
                np.mean(
                    loo_signs
                )
            )

            loo_n = len(
                loo_signs
            )

            loo_same_n = int(
                np.sum(
                    loo_signs
                )
            )

        else:

            loo_agreement = np.nan
            loo_n = 0
            loo_same_n = 0


        contrast_rows.append({
            "comparison_id":
                comparison_id,

            "metric":
                metric,

            "group_1":
                group1,

            "group_2":
                group2,

            "n_group1_analysis_units":
                len(x),

            "n_group2_analysis_units":
                len(y),

            "n_group1_datasets":
                len(ds1),

            "n_group2_datasets":
                len(ds2),

            "group1_median_log2":
                median1,

            "group2_median_log2":
                median2,

            "delta_median_group2_minus_group1":
                delta_median,

            "group1_mean_log2":
                mean1,

            "group2_mean_log2":
                mean2,

            "delta_mean_group2_minus_group1":
                delta_mean,

            "mannwhitney_u":
                u_stat,

            "mannwhitney_p":
                p_value,

            "n_dataset_pairs":
                len(pair_deltas),

            "dataset_pair_direction_agreement":
                direction_agreement,

            "loo_same_direction_n":
                loo_same_n,

            "loo_evaluable_n":
                loo_n,

            "loo_direction_agreement":
                loo_agreement,
        })


# ============================================================
# OUTPUT TABLES
# ============================================================

contrasts = pd.DataFrame(
    contrast_rows
)

# Bonferroni correction across the 8 prespecified primary spatial tests
# (4 disease contrasts × 2 spatial metrics)
valid_p = contrasts["mannwhitney_p"].notna()

contrasts["mannwhitney_p_bonferroni"] = np.nan
contrasts.loc[
    valid_p,
    "mannwhitney_p_bonferroni"
] = np.minimum(
    contrasts.loc[valid_p, "mannwhitney_p"] * 8,
    1.0
)

dataset_pairs = pd.DataFrame(
    pair_rows
)

loo = pd.DataFrame(
    loo_rows
)


sample_table.to_csv(
    OUT
    / "spatial_sample_metadata_joined.csv",
    index=False
)

unit.to_csv(
    OUT
    / "spatial_analysis_unit_effects.csv",
    index=False
)

inventory.to_csv(
    OUT
    / "spatial_group_inventory.csv",
    index=False
)

contrasts.to_csv(
    OUT
    / "spatial_primary_contrasts.csv",
    index=False
)

dataset_pairs.to_csv(
    OUT
    / "spatial_dataset_pair_directionality.csv",
    index=False
)

loo.to_csv(
    OUT
    / "spatial_leave_one_dataset_out.csv",
    index=False
)

if not unmatched.empty:

    unmatched[
        [
            "dataset_id",
            "sample_id"
        ]
    ].drop_duplicates().to_csv(
        OUT
        / "spatial_unmatched_metadata.csv",
        index=False
    )


# ============================================================
# PRINT
# ============================================================

print()
print("=" * 120)
print("ANALYSIS GROUP INVENTORY")
print("=" * 120)

print(
    inventory.to_string(
        index=False
    )
)


print()
print("=" * 120)
print("PRIMARY SPATIAL CONTRASTS")
print("delta = group 2 minus group 1")
print("=" * 120)

show_cols = [
    "comparison_id",
    "metric",
    "n_group1_analysis_units",
    "n_group2_analysis_units",
    "n_group1_datasets",
    "n_group2_datasets",
    "group1_median_log2",
    "group2_median_log2",
    "delta_median_group2_minus_group1",
    "mannwhitney_p",
    "mannwhitney_p_bonferroni",
    "dataset_pair_direction_agreement",
    "loo_same_direction_n",
    "loo_evaluable_n",
    "loo_direction_agreement",
]

print(
    contrasts[
        show_cols
    ].to_string(
        index=False
    )
)


print()
print("=" * 120)
print("TREATMENT / GROUP CHECK")
print("=" * 120)

check = (
    primary[
        [
            "dataset_id",
            "analysis_group",
            "treatment_status"
        ]
    ]
    .drop_duplicates()
    .sort_values(
        [
            "analysis_group",
            "dataset_id"
        ]
    )
)

print(
    check.to_string(
        index=False
    )
)


print()
print("Saved outputs to:")
print(OUT)
