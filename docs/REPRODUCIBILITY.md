# Manuscript reproducibility

## Final figure scripts

| Figure | Script in code/revision | Main archived input directory under source_data/08_REVISION/results |
|---|---|---|
| 1 | 15_plot_figure1_revised.py | biological_integration_reproduced_v1/composition_revision_v1; panin_compositional_robustness_v1 |
| 2 | 33_plot_figure2_final.py | biological_integration_reproduced_v1/composition_revision_v1 |
| 3 | 34_plot_figure3_final.py | biological_integration_reproduced_v1/biological_integration_v1; panin_compositional_robustness_v1 |
| 4 | 32_plot_figure4_revised.py | panin_compositional_robustness_v1 |
| 5 | 36_plot_figure5_final.py | histology_concordance_v1; bell_lesion_expression_v1; elhossiny_lesion_expression_v1 |
| 6 | 35_plot_figure6_final.py | xenium_mixed_duct_quantification_v1; xenium_matched_roi_proposal_v1; xenium_mixed_duct_registration_v1; xenium_final_annotation_v1; xenium_roi_cellularity_qc_v1; external PanIN1144 morphology and experiment files |
| S1–S3 CSVs | 37_build_supplementary_tables.py | supplementary_inputs; corrected composition tables; regenerated Figure 2–4 source CSVs; frozen reference |

Use `bash code/reproduce_manuscript.sh --outdir ../pdac_reproduced` from the repository root. The wrapper sets the archived-data root explicitly, regenerates figures into a new output folder, constructs a temporary input tree for Script 37, compares all 13 regenerated CSVs to their archived counterparts at relative tolerance 1e-10 and absolute tolerance 1e-12, and checks the supplementary VERIFICATION.json record. The wrapper records the Python/package versions used for each execution.

To reproduce Figure 6, add `--xenium-dir /path/to/PanIN1144` where both `morphology_focus.ome.tif` and `experiment.xenium` exist. The original GSM8273023 deposition is not bundled. Figure 6 uses the frozen whole-section cell candidate annotation and blinded ROI membership; the graphic does not report tissue-area-normalized density differences, and the underlying geometric-area quantities are included only for QC and transparency.

## Archived-results validation performed

- Figure 1: 317 sections, 187 analysis units, and four paired individuals per cohort.
- Figure 2: six descriptive precursor-to-treatment-naive-PDAC contrasts recalculated and checked.
- Figure 3: 128 archived cohort summaries verified.
- Figure 4: 181 cohort summaries, 543 threshold summaries, and 256 baseline checks verified.
- Figure 5: 18 histology summaries, 18 expression summaries, and 64 cross-cohort score rows verified.
- Figure 6: membership, annotation rules, and candidate counts verified (primary rule: 3 of 43 vs 6 of 27 segmented cells).
- Supplementary CSVs: all 13 regenerated tables and the verification record matched the archived files within the stated tolerance.

These checks do not constitute independent biological validation or a claim of pixel-identical rendering across operating systems.

## Earlier pipeline code

The original preprocessing, deconvolution, integration, composition, spatial, and figure scripts document the historical analysis workflow. Some use original Expanse-specific paths or SLURM configurations; adapt input/output paths and scheduling resources to your own installation. Source annotation files and raw matrices must be obtained from the original sources as permitted. Parameter evidence and exceptions are recorded in Table S2, including eight configuration-only records. The complete original reference training inputs, model history, and exact final label map are not included; use the verified frozen signature matrix to reproduce downstream analyses instead.

The R/Xenium upstream annotation was performed using Seurat 5.3.0 in an R 4.3.3 environment. This environment is not required for the archived cell-level plotting workflow.

## Supplementary tables

The workbook named PDAC_Exploratory_Statistical_Source_Data.xlsx is Supplementary Table S3. The comparable numerical outputs are the machine-readable supplementary_tables/csv files. The script regenerates CSVs, not spreadsheet formatting.
