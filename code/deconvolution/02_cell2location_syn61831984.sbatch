#!/bin/bash
#SBATCH --job-name=pdac_cell2loc
#SBATCH --account=CSD670
#SBATCH --partition=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --constraint="lustre"
#SBATCH --array=0-11%4
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=a9do@ucsd.edu
#SBATCH --output=logs/cell2location_%A_%a.out
#SBATCH --error=logs/cell2location_%A_%a.err

set -euo pipefail
# Before submission: cd to WORKDIR and mkdir -p logs. SLURM opens logs
# before this script starts. Submit only after reviewing and transferring files.
WORKDIR="/expanse/lustre/scratch/ado1/temp_project/PDAC_Spatial_Transcriptomics_Atlas/04_DATASET_WORKSPACES/syn61831984"
PYTHON="/home/ado1/miniconda3/envs/pdac_cell2loc/bin/python"
SCRIPT="scripts/02_cell2location_syn61831984.py"
cd "$WORKDIR"
SAMPLES=(STPDAC11 STPDAC12 STPDAC13 STPDAC14 STIPMN11 STIPMN12 STIPMN21 STIPMN22 STIPMN31 STIPMN32 STIPMN33 STIPMN34)
TASK_ID="${SLURM_ARRAY_TASK_ID:?Run as a SLURM array}"
[[ "$TASK_ID" =~ ^([0-9]|1[01])$ ]] || { echo "Invalid array task: $TASK_ID" >&2; exit 1; }
SAMPLE_ID="${SAMPLES[$TASK_ID]}"
export DECONVOLUTION_CONFIG="metadata/deconvolution_jobs/${SAMPLE_ID}.csv"
[[ -f "$DECONVOLUTION_CONFIG" ]] || { echo "Missing config: $DECONVOLUTION_CONFIG" >&2; exit 1; }
export PYTHONNOUSERSITE=True
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
echo "Array ${SLURM_ARRAY_JOB_ID} task ${TASK_ID}: ${SAMPLE_ID}"
echo "Config: $DECONVOLUTION_CONFIG"
"$PYTHON" "$SCRIPT"
echo "CELL2LOCATION JOB COMPLETE: $SAMPLE_ID"
