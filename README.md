# PDAC Spatial Transcriptomics Atlas

Analysis resources for the manuscript **An integrated spatial transcriptomic atlas of human pancreatic disease reveals regional cellular differences in pancreatic intraepithelial neoplasia**.

The atlas harmonizes 13 Visium datasets (317 tissue sections, 187 patient–disease-state or sample-level analysis units) using a fixed 14-population pancreatic single-cell reference. It includes atlas-wide descriptive composition analyses, exploratory paired regional comparisons of PanIN-associated and normal duct regions in eight individuals, compositional sensitivity analyses, histological and transcriptional corroboration, and an illustrative single-duct Xenium comparison.

## Repository layout

```text
code/
  preprocessing/         Historical dataset-specific processing
  deconvolution/         Historical cell2location runs
  integration_prep/      Historical integration preparation
  atlas_integration/     Historical atlas construction
  composition/           Original atlas composition analyses
  spatial/               Original spatial neighborhood analyses
  figures/               Original figure code (not the revised manuscript)
  revision/              Revision analyses and final figure scripts
  reproduce_manuscript.sh
docs/
  REPRODUCIBILITY.md
metadata/                Original metadata and parameter audit tables
reference/               Frozen reference and exact training gene list
source_data/
  08_REVISION/results/   Archived inputs to revised figure scripts
  supplementary_inputs/  Archived metadata and supplementary-table inputs
supplementary_tables/    S1, S2, S3 workbooks and machine-readable CSVs
pdac_cell2loc_environment.yml
```

Use the revised scripts in `code/revision/` for the manuscript figures. The archived original scripts are retained to document earlier processing and analytical decisions; they do not necessarily use portable paths or represent the final figure versions.

## Reproduce the manuscript results from archived inputs

This lightweight workflow does not refit cell2location or repeat Xenium cell annotation. It regenerates Figures 1–5, their accompanying source tables, and the supplementary-table CSVs from the archived results, and checks the supplementary tables against the released CSVs. Figure 6 additionally requires the original Xenium morphology image.

Requirements: Python 3.9 or newer, NumPy, pandas, and Matplotlib. For Figure 6, install tifffile and imagecodecs as well. The historical cell2location environment specification is included separately for context; it is not necessary to install the full deconvolution stack simply to regenerate the figures.

From the repository root, in an appropriate Python environment:

```bash
bash code/reproduce_manuscript.sh --outdir ../pdac_reproduced
```

To also regenerate Figure 6 using the public source morphology data:

```bash
bash code/reproduce_manuscript.sh \
  --outdir ../pdac_reproduced_with_xenium \
  --xenium-dir /path/to/extracted/PanIN1144
```

The Xenium directory must contain `morphology_focus.ome.tif` and `experiment.xenium` from GSM8273023 (GSE267680). Do not rename the PanIN1144 directory. The script checks its archived ROI membership and fibroblast classification inputs against their recorded hashes and verifies the regional counts before rendering.

See [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) for figure-to-script mapping, archived input layout, and reproducibility scope.

## Spatial dataset sources

Visium datasets: Elhossiny (source study, Cancer Discovery, DOI: 10.1158/2159-8290.CD-25-2001), GSE229877, GSE233293, GSE254829, GSE264331, GSE272362, GSE274103, GSE274557, GSE278687, GSE282302, GSE294669, GSE327056, and syn61831984. The illustrative Xenium analysis uses GSM8273023 from GSE267680; three sections (GSM8273021–GSM8273023) were included in the annotation workflow.

Supplementary Table S1 provides the section-level cohort inventory and analysis-unit mappings. Supplementary Table S2 records computational parameters and their evidence status. Supplementary Table S3 contains exploratory statistical summaries and associated individual-level source data.

Raw spatial transcriptomics matrices, original morphology images, processed AnnData objects, and fitted deconvolution models are not distributed in this repository. Obtain source data from the original study repositories under their applicable access and redistribution conditions. The repository does not grant permission to redistribute third-party source data.

## Frozen reference

`reference/PDAC_reference_v1_signatures.csv` is the fixed matrix used for deconvolution across the atlas, with 12,036 genes and 14 broad cellular populations. `reference/PDAC_reference_v1_training_genes.txt` records the exact gene order.

SHA-256 of the signature matrix:

```text
6c565a44cae9a7c37b02ee27fc9816f8a49e3507266785d74e264838af8077b2
```

The recorded construction used scOh (Oh et al., Nat Commun, 2023; DOI: 10.1038/s41467-023-40895-6), Peng et al. (Cell Res, 2019; DOI: 10.1038/s41422-019-0195-y), and healthy endocrine cells from Segerstolpe et al. (Cell Metab, 2016; DOI: 10.1016/j.cmet.2016.08.020). The training census and some settings were recovered from retained build records, not independently verified original training logs. The original final label map, full training history, and exact filtering criteria were not recovered. The frozen matrix and training gene list were independently verified. See the reference provenance in Supplementary Table S2.

## Interpretation and reproducibility scope

Deconvolution values are model-dependent estimates, not direct cell counts or tissue densities. The paired PanIN analyses are exploratory and use individuals rather than spots as replicates. Sign-test P values are nominal and unadjusted for multiplicity; cohort bootstrap intervals with four individuals are descriptive. The Xenium example contains one duct from one individual, with provisional regional identities and unverified tissue area. Exterior-only neighborhood analyses did not consistently retain the original directional differences.

The manuscript figures and supplementary CSVs were regenerated on the original analysis environment using the archived inputs, with numerical checks against the archived summaries and all 13 supplementary CSVs. This is verification of archived-results reproduction, not a claim of independent end-to-end reanalysis from raw source data or reference retraining. Original scripts include site-specific HPC paths and may require environment, path, input, and configuration changes before reuse.

## Citation

Please cite the accompanying manuscript and the original source studies when using this resource. A versioned archive identifier should be added here when the final release is deposited.
