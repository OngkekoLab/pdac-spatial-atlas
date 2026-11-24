# PDAC Spatial Transcriptomics Atlas

Standardized computational workflow for building a multi-dataset pancreatic cancer spatial transcriptomics atlas spanning:

**Normal → PanIN/IPMN → Primary PDAC → Metastasis**

## Project Workflow

The project is organized into three major stages:

1. **Spatial transcriptomics preprocessing and quality control**
2. **Cell-type deconvolution using cell2location and PDAC Reference v1**
3. **Cross-dataset atlas integration and downstream spatial analysis**

Each spatial dataset is processed independently using standardized templates and reviewed before inclusion in the integrated atlas.

## Repository Structure

```text
PDAC_lab_handoff/
│
├── README.md
│
├── 01_INSTRUCTIONS/
├── 02_TEMPLATES/
├── 03_REFERENCE/
├── 04_DATASET_WORKSPACES/
├── 05_SUBMITTED_RESULTS/
└── 06_ATLAS_INTEGRATION/


### 01_INSTRUCTIONS

Detailed step-by-step protocols for:

- preprocessing and QC
- cell2location deconvolution
- future atlas integration

### 02_TEMPLATES

Shared analysis templates that should be copied and customized for each dataset.

Includes:

- `sample_manifest_template.csv`
- `deconvolution_config_template.csv`
- `01_preprocessing_template.py`
- `02_cell2location_template.py`
- `02_cell2location_template.sbatch`
- `preprocessing_environment.yml`
- `cell2location_environment.yml`
- `dataset_README_template.md`

Lab members should modify only the explicitly marked dataset-specific configuration sections unless a dataset genuinely requires a custom workflow.

### 03_REFERENCE

Contains the frozen single-cell reference used for all cell2location analyses:

`PDAC_reference_v1`

The shared reference includes:

- `PDAC_reference_v1_signatures.csv`
- `PDAC_reference_v1_training_genes.txt`
- reference documentation

The reference should not be independently modified or retrained for individual spatial datasets.

### 04_DATASET_WORKSPACES

Working folders for individual public spatial transcriptomics datasets.

Each dataset should maintain its own:

- metadata
- scripts
- QC results
- deconvolution results
- logs
- analysis notes

### 05_SUBMITTED_RESULTS

Standardized lightweight outputs submitted by analysts after preprocessing and deconvolution.

Only reviewed datasets should be promoted for atlas integration.

### 06_ATLAS_INTEGRATION

Reserved for cross-dataset analyses after preprocessing and deconvolution have been completed and reviewed.

Future analyses may include:

- cell-type composition across disease stages
- spatial neighborhood analyses
- tumor–stroma interactions
- immune organization
- primary–metastatic comparisons
- precursor-to-cancer progression
- survival or clinical validation where appropriate

## Standardized Reference

All spatial deconvolution uses:

**PDAC Reference v1**

The frozen broad reference contains 14 cell populations:

- Acinar
- B_cell
- CAF
- Dendritic
- Ductal_Metaplastic
- Ductal_Normal
- Endocrine
- Endothelial
- Fibroblast_PSC
- Macrophage
- Malignant_Epithelial
- Monocyte
- Plasma
- T_cell

Using one frozen reference across datasets helps maintain consistent cell-type definitions for downstream comparisons.

## Important Analysis Principles

- Treat each biological spatial slide/sample independently.
- Preserve patient and tissue metadata whenever available.
- Review QC rather than accepting default thresholds automatically.
- Preserve raw counts for cell2location.
- Do not use exploratory preprocessing clusters as final atlas cell types.
- Do not use preprocessing HVGs as the cell2location mapping gene set.
- Do not silently modify shared pipeline functions.
- Document all dataset-specific exceptions.
- Do not perform final cross-dataset biological comparisons until datasets have passed standardized preprocessing and deconvolution review.

## Environments

Two environment specifications are provided:

`preprocessing_environment.yml`

for Scanpy/Squidpy preprocessing and QC.

`cell2location_environment.yml`

for cell2location deconvolution.

## Data Availability

Large spatial transcriptomics datasets, processed `.h5ad` files, trained models, and other large intermediate files are not intended to be stored directly in the future GitHub repository.

Public data accession information and reproducible scripts should instead be provided so analyses can be recreated from the original data sources.

## Status

Current workflow:

- [x] Standardized preprocessing workflow
- [x] Frozen PDAC Reference v1
- [x] Standardized cell2location workflow
- [ ] Dataset-level preprocessing completion
- [ ] Dataset-level deconvolution completion
- [ ] Cross-dataset atlas integration
- [ ] Downstream spatial analyses
