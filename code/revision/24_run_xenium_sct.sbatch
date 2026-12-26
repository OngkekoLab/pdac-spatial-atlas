#!/bin/bash
#SBATCH --job-name=xenium_sct24
#SBATCH --partition=shared
#SBATCH --account=csd670
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=xenium_sct24_%j.log
set -euo pipefail
export MAMBA_ROOT_PREFIX="$HOME/micromamba"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
cd /expanse/lustre/scratch/rchhabra1/temp_project/PancSpatial
MAMBA="$HOME/micromamba_install/bin/micromamba"
"$MAMBA" run -n pdac_xenium_r Rscript -e 'library(Seurat); library(mixtools); sessionInfo()'
"$MAMBA" run -n pdac_xenium_r Rscript PDAC_lab_handoff/08_REVISION/scripts/24_xenium_sct_annotation.R
