#!/usr/bin/env python3

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(
    "/expanse/lustre/scratch/rchhabra1/temp_project/"
    "PancSpatial/PDAC_lab_handoff"
)

RESULT_ROOT = ROOT / "07_ANALYSIS" / "05A_COMPOSITION" / "results"
OUT = RESULT_ROOT / "leave_one_cohort_out"
OUT.mkdir(parents=True, exist_ok=True)

# ============================================================
# TARGET SIGNALS
# ============================================================

targets = [
    # Injury benchmark
    ("healthy_vs_cp", "Acinar"),
    ("healthy_vs_cp", "CAF"),
    ("healthy_vs_cp", "Macrophage"),

    # Precursor distinction
    ("panin_vs_ipmn", "Malignant_Epithelial"),
    ("panin_vs_ipmn", "Macrophage"),

    # PanIN -> invasive PDAC
    ("panin_vs_pdac_strict_naive", "Malignant_Epithelial"),

    # IPMN -> invasive PDAC
    ("ipmn_vs_pdac_strict_naive", "CAF"),
    ("ipmn_vs_pdac_strict_naive", "Macrophage"),
]

comparison_groups = {
    "healthy_vs_cp": (
        "Healthy_Normal",
        "CP",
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
# HELPERS
# ============================================================

def compute_effect(df, group1, group2):
    g1 = df[
        df["comparison_group"] == group1
    ]["mean_proportion"].to_numpy(dtype=float)

    g2 = df[
        df["comparison_group"] == group2
    ]["mean_proportion"].to_numpy(dtype=float)

    if len(g1) == 0 or len(g2) == 0:
        return np.nan, len(g1), len(g2)

    diff = np.mean(g2) - np.mean(g1)

    return diff, len(g1), len(g2)


def direction(diff):
    if pd.isna(diff):
        return "not_estimable"
    if diff > 0:
        return "higher_in_group2"
    if diff < 0:
        return "lower_in_group2"
    return "equal"


# ============================================================
# RUN
# ============================================================

all_rows = []
summary_rows = []

for comparison_id, cell_type in targets:

    group1, group2 = comparison_groups[comparison_id]

    p = (
        RESULT_ROOT
        / comparison_id
        / f"{comparison_id}_dataset_summary.csv"
    )

    df = pd.read_csv(p)

    df = df[
        df["cell_type"] == cell_type
    ].copy()

    if df.empty:
        print(
            f"WARNING: no data for "
            f"{comparison_id} / {cell_type}"
        )
        continue

    full_effect, full_n1, full_n2 = compute_effect(
        df,
        group1,
        group2,
    )

    full_direction = direction(full_effect)

    datasets = sorted(
        df["dataset_id"].dropna().unique()
    )

    target_rows = []

    # --------------------------------------------------------
    # Full model
    # --------------------------------------------------------

    target_rows.append({
        "comparison_id": comparison_id,
        "cell_type": cell_type,
        "left_out_dataset": "NONE_FULL_ANALYSIS",

        "group1": group1,
        "group2": group2,

        "n_group1_datasets": full_n1,
        "n_group2_datasets": full_n2,

        "difference_group2_minus_group1":
            full_effect,

        "direction": full_direction,

        "direction_matches_full":
            True,
    })

    # --------------------------------------------------------
    # Leave one dataset out
    # --------------------------------------------------------

    for dataset_id in datasets:

        sub = df[
            df["dataset_id"] != dataset_id
        ].copy()

        diff, n1, n2 = compute_effect(
            sub,
            group1,
            group2,
        )

        d = direction(diff)

        estimable = (
            n1 > 0
            and n2 > 0
            and not pd.isna(diff)
        )

        matches = (
            d == full_direction
            if estimable
            else np.nan
        )

        target_rows.append({
            "comparison_id": comparison_id,
            "cell_type": cell_type,
            "left_out_dataset": dataset_id,

            "group1": group1,
            "group2": group2,

            "n_group1_datasets": n1,
            "n_group2_datasets": n2,

            "difference_group2_minus_group1":
                diff,

            "direction": d,

            "direction_matches_full":
                matches,
        })

    target_df = pd.DataFrame(target_rows)

    target_df.to_csv(
        OUT
        / f"{comparison_id}__{cell_type}"
          "_leave_one_cohort_out.csv",
        index=False,
    )

    all_rows.append(target_df)

    sensitivity = target_df[
        target_df["left_out_dataset"]
        != "NONE_FULL_ANALYSIS"
    ].copy()

    estimable = sensitivity[
        sensitivity["direction_matches_full"].notna()
    ]

    n_estimable = len(estimable)

    n_matching = int(
        estimable[
            "direction_matches_full"
        ].sum()
    ) if n_estimable else 0

    proportion_matching = (
        n_matching / n_estimable
        if n_estimable
        else np.nan
    )

    loo_effects = estimable[
        "difference_group2_minus_group1"
    ]

    if n_estimable == 0:
        robustness_class = "not_evaluable"

    elif proportion_matching == 1.0:
        robustness_class = (
            "direction_robust_to_all_evaluable_loo"
        )

    elif proportion_matching >= 0.80:
        robustness_class = (
            "mostly_direction_robust"
        )

    else:
        robustness_class = (
            "cohort_sensitive"
        )

    summary_rows.append({
        "comparison_id": comparison_id,
        "cell_type": cell_type,

        "group1": group1,
        "group2": group2,

        "full_difference_group2_minus_group1":
            full_effect,

        "full_direction": full_direction,

        "n_total_datasets":
            len(datasets),

        "n_evaluable_loo_runs":
            n_estimable,

        "n_direction_matching":
            n_matching,

        "proportion_direction_matching":
            proportion_matching,

        "min_loo_effect":
            loo_effects.min()
            if n_estimable
            else np.nan,

        "max_loo_effect":
            loo_effects.max()
            if n_estimable
            else np.nan,

        "median_loo_effect":
            loo_effects.median()
            if n_estimable
            else np.nan,

        "robustness_class":
            robustness_class,
    })

# ============================================================
# SAVE COMBINED OUTPUTS
# ============================================================

all_results = pd.concat(
    all_rows,
    ignore_index=True,
)

summary = pd.DataFrame(summary_rows)

all_results.to_csv(
    OUT / "all_leave_one_cohort_out_results.csv",
    index=False,
)

summary.to_csv(
    OUT / "leave_one_cohort_out_summary.csv",
    index=False,
)

# ============================================================
# REPORT
# ============================================================

print("=" * 110)
print("STEP 5D — LEAVE-ONE-COHORT-OUT ROBUSTNESS")
print("=" * 110)

show = summary[
    [
        "comparison_id",
        "cell_type",
        "full_difference_group2_minus_group1",
        "full_direction",
        "n_evaluable_loo_runs",
        "proportion_direction_matching",
        "min_loo_effect",
        "max_loo_effect",
        "robustness_class",
    ]
]

print(
    show.to_string(index=False)
)

print(
    "\nNOTE: A leave-one-cohort-out run is only "
    "evaluable when at least one cohort remains "
    "in both comparison groups."
)
