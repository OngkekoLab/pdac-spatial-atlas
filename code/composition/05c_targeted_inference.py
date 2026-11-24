#!/usr/bin/env python3

from pathlib import Path
import itertools
import math
import numpy as np
import pandas as pd

ROOT = Path(
    "/expanse/lustre/scratch/rchhabra1/temp_project/"
    "PancSpatial/PDAC_lab_handoff"
)

RESULT_ROOT = ROOT / "07_ANALYSIS" / "05A_COMPOSITION" / "results"

CONSISTENCY = (
    RESULT_ROOT
    / "cross_cohort_consistency"
    / "cross_cohort_consistency_summary.csv"
)

OUT = RESULT_ROOT / "targeted_inference"
OUT.mkdir(parents=True, exist_ok=True)

# ============================================================
# PRE-SPECIFIED TARGETED SIGNALS
# ============================================================

targets = [
    # Injury state
    ("healthy_vs_cp", "Acinar"),
    ("healthy_vs_cp", "CAF"),
    ("healthy_vs_cp", "Macrophage"),

    # Metabolic non-neoplastic comparator
    ("healthy_vs_t2d", "Ductal_Metaplastic"),
    ("healthy_vs_t2d", "Plasma"),

    # Injury -> IPMN
    ("cp_vs_ipmn", "Malignant_Epithelial"),
    ("cp_vs_ipmn", "CAF"),
    ("cp_vs_ipmn", "Macrophage"),
    ("cp_vs_ipmn", "Plasma"),

    # Precursor-route distinction
    ("panin_vs_ipmn", "Malignant_Epithelial"),
    ("panin_vs_ipmn", "Macrophage"),

    # PanIN -> invasive PDAC
    ("panin_vs_pdac_strict_naive", "Malignant_Epithelial"),
    ("panin_vs_pdac_strict_naive", "Acinar"),

    # IPMN -> invasive PDAC
    ("ipmn_vs_pdac_strict_naive", "CAF"),
    ("ipmn_vs_pdac_strict_naive", "Macrophage"),
]

comparison_groups = {
    "healthy_vs_cp": (
        "Healthy_Normal",
        "CP",
    ),
    "healthy_vs_t2d": (
        "Healthy_Normal",
        "T2D",
    ),
    "cp_vs_ipmn": (
        "CP",
        "IPMN",
    ),
    "panin_vs_ipmn": (
        "PanIN",
        "IPMN",
    ),
    "panin_vs_pdac_strict_naive": (
        "PanIN",
        "Primary_PDAC_TreatmentNaive",
    ),
    "ipmn_vs_pdac_strict_naive": (
        "IPMN",
        "Primary_PDAC_TreatmentNaive",
    ),
}

# ============================================================
# EXACT COHORT-LABEL PERMUTATION
# ============================================================

def exact_permutation_test(group1_values, group2_values):
    """
    Exact two-sided permutation test using dataset-level means.

    Statistic:
        mean(group2) - mean(group1)

    Cohort/dataset is the unit of permutation.
    """

    x = np.asarray(group1_values, dtype=float)
    y = np.asarray(group2_values, dtype=float)

    n1 = len(x)
    n2 = len(y)

    pooled = np.concatenate([x, y])

    observed = y.mean() - x.mean()

    stats = []

    for idx_group1 in itertools.combinations(
        range(len(pooled)),
        n1,
    ):
        idx_group1 = set(idx_group1)

        perm_x = np.array([
            pooled[i]
            for i in range(len(pooled))
            if i in idx_group1
        ])

        perm_y = np.array([
            pooled[i]
            for i in range(len(pooled))
            if i not in idx_group1
        ])

        stat = perm_y.mean() - perm_x.mean()
        stats.append(stat)

    stats = np.asarray(stats)

    # Exact two-sided p-value.
    p = np.mean(
        np.abs(stats) >= abs(observed) - 1e-12
    )

    return {
        "observed_difference": observed,
        "exact_permutation_p": p,
        "n_possible_labelings": len(stats),
        "minimum_attainable_p": (
            2 / len(stats)
            if n1 == n2
            else 1 / len(stats)
        ) if len(stats) > 1 else np.nan,
    }


# ============================================================
# SMALL-SAMPLE STANDARDIZED EFFECT
# ============================================================

def hedges_g(x, y):
    """
    Hedges g for descriptive standardized effect.
    Positive = higher in group2.
    """

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    n1 = len(x)
    n2 = len(y)

    if n1 < 2 or n2 < 2:
        return np.nan

    s1 = np.var(x, ddof=1)
    s2 = np.var(y, ddof=1)

    pooled_var = (
        ((n1 - 1) * s1 + (n2 - 1) * s2)
        / (n1 + n2 - 2)
    )

    if pooled_var <= 0:
        return np.nan

    d = (y.mean() - x.mean()) / np.sqrt(pooled_var)

    df = n1 + n2 - 2

    correction = (
        1 - (3 / (4 * df - 1))
        if df > 0
        else np.nan
    )

    return d * correction


# ============================================================
# LOAD CONSISTENCY TABLE
# ============================================================

consistency = pd.read_csv(CONSISTENCY)

rows = []
dataset_rows = []

for comparison_id, cell_type in targets:

    group1, group2 = comparison_groups[comparison_id]

    p = (
        RESULT_ROOT
        / comparison_id
        / f"{comparison_id}_dataset_summary.csv"
    )

    ds = pd.read_csv(p)

    ct = ds[
        ds["cell_type"].eq(cell_type)
    ].copy()

    g1 = ct[
        ct["comparison_group"].eq(group1)
    ].copy()

    g2 = ct[
        ct["comparison_group"].eq(group2)
    ].copy()

    x = g1["mean_proportion"].to_numpy()
    y = g2["mean_proportion"].to_numpy()

    if len(x) == 0 or len(y) == 0:
        print(
            f"WARNING: insufficient groups for "
            f"{comparison_id} / {cell_type}"
        )
        continue

    perm = exact_permutation_test(x, y)

    cons = consistency[
        (consistency["comparison_id"] == comparison_id)
        & (consistency["cell_type"] == cell_type)
    ]

    if len(cons):
        cons = cons.iloc[0]

        directional_agreement = cons[
            "directional_agreement"
        ]

        dominant_direction = cons[
            "dominant_direction"
        ]

        median_pairwise_difference = cons[
            "median_pairwise_difference"
        ]

        n_within_dataset_pairs = cons[
            "n_within_dataset_pairs"
        ]

        consistency_class = cons[
            "consistency_class"
        ]

    else:
        directional_agreement = np.nan
        dominant_direction = ""
        median_pairwise_difference = np.nan
        n_within_dataset_pairs = 0
        consistency_class = ""

    # --------------------------------------------------------
    # Evidence classification
    # --------------------------------------------------------

    # This classification intentionally does NOT require p<0.05.
    # With tiny numbers of independent cohorts, exact tests can
    # have coarse attainable p-values.
    if (
        directional_agreement == 1.0
        and min(len(x), len(y)) >= 2
        and abs(
            median_pairwise_difference
        ) >= 0.02
    ):
        evidence_class = (
            "strong_descriptive_cross_cohort"
        )

    elif (
        directional_agreement >= 0.80
        and abs(
            median_pairwise_difference
        ) >= 0.02
    ):
        evidence_class = (
            "moderate_descriptive_cross_cohort"
        )

    elif (
        directional_agreement >= 0.65
    ):
        evidence_class = (
            "suggestive_or_small_effect"
        )

    else:
        evidence_class = "cohort_sensitive"

    rows.append({
        "comparison_id": comparison_id,
        "cell_type": cell_type,

        "group1": group1,
        "group2": group2,

        "n_group1_datasets": len(x),
        "n_group2_datasets": len(y),

        "group1_dataset_mean":
            np.mean(x),

        "group2_dataset_mean":
            np.mean(y),

        "difference_group2_minus_group1":
            perm["observed_difference"],

        "hedges_g_group2_minus_group1":
            hedges_g(x, y),

        "exact_cohort_permutation_p":
            perm["exact_permutation_p"],

        "n_possible_labelings":
            perm["n_possible_labelings"],

        "minimum_attainable_two_sided_p":
            perm["minimum_attainable_p"],

        "directional_agreement":
            directional_agreement,

        "dominant_direction":
            dominant_direction,

        "median_pairwise_difference":
            median_pairwise_difference,

        "n_within_dataset_pairs":
            n_within_dataset_pairs,

        "consistency_class":
            consistency_class,

        "evidence_class":
            evidence_class,
    })

    for _, r in ct.iterrows():
        dataset_rows.append({
            "comparison_id": comparison_id,
            "cell_type": cell_type,
            "dataset_id": r["dataset_id"],
            "comparison_group":
                r["comparison_group"],
            "n_analysis_units":
                r["n_analysis_units"],
            "mean_proportion":
                r["mean_proportion"],
        })

# ============================================================
# SAVE
# ============================================================

result = pd.DataFrame(rows)

dataset_detail = pd.DataFrame(dataset_rows)

# False-discovery correction is deliberately NOT applied here
# because these are a small pre-specified targeted set, and the
# exact cohort permutation tests have very coarse p-values.
# Formal manuscript inference can be revised later.

result.to_csv(
    OUT / "targeted_cross_cohort_inference.csv",
    index=False,
)

dataset_detail.to_csv(
    OUT / "targeted_dataset_level_values.csv",
    index=False,
)

# ============================================================
# REPORT
# ============================================================

print("=" * 110)
print("STEP 5C — TARGETED CROSS-COHORT INFERENCE")
print("=" * 110)

show_cols = [
    "comparison_id",
    "cell_type",
    "difference_group2_minus_group1",
    "directional_agreement",
    "exact_cohort_permutation_p",
    "minimum_attainable_two_sided_p",
    "hedges_g_group2_minus_group1",
    "evidence_class",
]

print(
    result[show_cols]
    .sort_values(
        [
            "evidence_class",
            "directional_agreement",
        ],
        ascending=[True, False],
    )
    .to_string(index=False)
)

print(
    "\nIMPORTANT: cohort-level p-values are secondary evidence. "
    "Small numbers of independent datasets make the exact "
    "permutation distribution coarse."
)
