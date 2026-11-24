#!/usr/bin/env python3

from pathlib import Path
import itertools
import numpy as np
import pandas as pd

ROOT = Path(
    "/expanse/lustre/scratch/rchhabra1/temp_project/"
    "PancSpatial/PDAC_lab_handoff"
)

RESULT_ROOT = ROOT / "07_ANALYSIS" / "05A_COMPOSITION" / "results"
OUT = RESULT_ROOT / "cross_cohort_consistency"
OUT.mkdir(parents=True, exist_ok=True)

# ============================================================
# COMPARISONS
# ============================================================

comparisons = {
    "healthy_vs_cp": (
        "Healthy_Normal",
        "CP",
    ),
    "healthy_vs_t2d": (
        "Healthy_Normal",
        "T2D",
    ),
    "cp_vs_panin": (
        "CP",
        "PanIN",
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
# CLASSIFICATION
# ============================================================

def consistency_label(prop_same_direction, n_pairs):
    """
    Directional consistency only.
    This is descriptive, not statistical evidence.
    """

    if n_pairs < 2:
        return "insufficient_cohort_pairs"

    if prop_same_direction >= 0.80:
        return "highly_consistent"

    if prop_same_direction >= 0.65:
        return "directionally_consistent"

    return "mixed_cohort_effect"

# ============================================================
# RUN
# ============================================================

all_pairwise = []
all_summary = []

for comparison_id, (group1, group2) in comparisons.items():

    p = (
        RESULT_ROOT
        / comparison_id
        / f"{comparison_id}_dataset_summary.csv"
    )

    if not p.exists():
        print(f"WARNING: missing {p}")
        continue

    df = pd.read_csv(p)

    print("\n" + "=" * 90)
    print(comparison_id.upper())
    print("=" * 90)

    for cell_type in sorted(df["cell_type"].unique()):

        ct = df[df["cell_type"] == cell_type].copy()

        g1 = ct[ct["comparison_group"] == group1]
        g2 = ct[ct["comparison_group"] == group2]

        if g1.empty or g2.empty:
            continue

        pair_rows = []

        # Every cohort from group 1 is compared with every cohort
        # from group 2, giving cohorts equal weight.
        for (_, r1), (_, r2) in itertools.product(
            g1.iterrows(),
            g2.iterrows(),
        ):

            diff = (
                r2["mean_proportion"]
                - r1["mean_proportion"]
            )

            pair_rows.append({
                "comparison_id": comparison_id,
                "cell_type": cell_type,

                "group1": group1,
                "group1_dataset": r1["dataset_id"],
                "group1_mean_proportion":
                    r1["mean_proportion"],

                "group2": group2,
                "group2_dataset": r2["dataset_id"],
                "group2_mean_proportion":
                    r2["mean_proportion"],

                "difference_group2_minus_group1": diff,

                "direction": (
                    "higher_in_group2"
                    if diff > 0
                    else (
                        "lower_in_group2"
                        if diff < 0
                        else "equal"
                    )
                ),

                "same_dataset_comparison":
                    r1["dataset_id"] == r2["dataset_id"],
            })

        pairs = pd.DataFrame(pair_rows)

        if pairs.empty:
            continue

        n_pairs = len(pairs)

        n_positive = int(
            (pairs["difference_group2_minus_group1"] > 0).sum()
        )

        n_negative = int(
            (pairs["difference_group2_minus_group1"] < 0).sum()
        )

        n_equal = int(
            (pairs["difference_group2_minus_group1"] == 0).sum()
        )

        dominant_direction = (
            "higher_in_group2"
            if n_positive > n_negative
            else (
                "lower_in_group2"
                if n_negative > n_positive
                else "mixed"
            )
        )

        dominant_count = max(n_positive, n_negative)

        prop_same_direction = (
            dominant_count / n_pairs
            if n_pairs > 0
            else np.nan
        )

        diffs = pairs[
            "difference_group2_minus_group1"
        ]

        # Within-dataset comparisons are especially valuable
        # because they reduce cross-study technical confounding.
        within = pairs[
            pairs["same_dataset_comparison"]
        ]

        summary = {
            "comparison_id": comparison_id,
            "cell_type": cell_type,
            "group1": group1,
            "group2": group2,

            "n_group1_datasets":
                g1["dataset_id"].nunique(),

            "n_group2_datasets":
                g2["dataset_id"].nunique(),

            "n_cross_cohort_pairs": n_pairs,

            "n_higher_in_group2": n_positive,
            "n_lower_in_group2": n_negative,
            "n_equal": n_equal,

            "dominant_direction": dominant_direction,
            "directional_agreement":
                prop_same_direction,

            "median_pairwise_difference":
                diffs.median(),

            "mean_pairwise_difference":
                diffs.mean(),

            "min_pairwise_difference":
                diffs.min(),

            "max_pairwise_difference":
                diffs.max(),

            "median_abs_pairwise_difference":
                diffs.abs().median(),

            "n_within_dataset_pairs":
                len(within),

            "within_dataset_mean_difference": (
                within[
                    "difference_group2_minus_group1"
                ].mean()
                if len(within)
                else np.nan
            ),

            "consistency_class":
                consistency_label(
                    prop_same_direction,
                    n_pairs,
                ),
        }

        all_pairwise.append(pairs)
        all_summary.append(summary)

# ============================================================
# SAVE
# ============================================================

pairwise = pd.concat(
    all_pairwise,
    ignore_index=True,
)

summary = pd.DataFrame(all_summary)

# Ranking helper:
# high agreement first, then larger absolute effect.
summary["abs_median_pairwise_difference"] = (
    summary["median_pairwise_difference"].abs()
)

summary = summary.sort_values(
    [
        "comparison_id",
        "directional_agreement",
        "abs_median_pairwise_difference",
    ],
    ascending=[True, False, False],
)

pairwise.to_csv(
    OUT / "all_cross_cohort_pairwise_effects.csv",
    index=False,
)

summary.to_csv(
    OUT / "cross_cohort_consistency_summary.csv",
    index=False,
)

# ============================================================
# AACR CANDIDATE TABLE
# ============================================================

candidate = summary[
    summary["consistency_class"].isin([
        "highly_consistent",
        "directionally_consistent",
    ])
].copy()

candidate = candidate.sort_values(
    [
        "consistency_class",
        "directional_agreement",
        "abs_median_pairwise_difference",
    ],
    ascending=[True, False, False],
)

candidate.to_csv(
    OUT / "candidate_consistent_signals.csv",
    index=False,
)

# ============================================================
# REPORT
# ============================================================

print("\n" + "=" * 90)
print("STEP 5B COMPLETE — CROSS-COHORT CONSISTENCY")
print("=" * 90)

for comparison_id in comparisons:

    x = summary[
        summary["comparison_id"] == comparison_id
    ].copy()

    if x.empty:
        continue

    print("\n" + comparison_id.upper())

    show = x[
        [
            "cell_type",
            "dominant_direction",
            "directional_agreement",
            "median_pairwise_difference",
            "n_cross_cohort_pairs",
            "n_within_dataset_pairs",
            "consistency_class",
        ]
    ].head(14)

    print(show.to_string(index=False))

print(
    "\nNOTE: These are descriptive cross-cohort direction checks, "
    "not hypothesis tests."
)
