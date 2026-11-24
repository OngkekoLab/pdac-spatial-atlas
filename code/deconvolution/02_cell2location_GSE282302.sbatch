#!/bin/bash

#SBATCH --job-name=pdac_cell2loc
#SBATCH --partition=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --output=logs/cell2location_%j.out
#SBATCH --error=logs/cell2location_%j.err
#SBATCH --mail-user=shy063@ucsd.edu
#SBATCH --mail-type=all
#SBATCH -A CSD670

set -euo pipefail

# =============================================================================
# CELL2LOCATION SLURM TEMPLATE
#
# Edit the following before submission:
#
# 1. --account
# 2. --partition if needed
# 3. WORKDIR
# 4. PYTHON
# 5. SCRIPT
#
# This file is only needed when running on a Slurm-based HPC.
# Users on another workstation/server can run the Python script directly.
# =============================================================================

# Directory containing metadata/, scripts/, results/, and logs/
WORKDIR="/expanse/lustre/scratch/syu14/temp_project/pancreatic/"

# Python executable from the environment containing cell2location
PYTHON="/home/syu14/.conda/envs/pancreatic_deconv/bin/python"

# Dataset-specific copy of the shared deconvolution template
SCRIPT="/expanse/lustre/scratch/syu14/temp_project/pancreatic/scripts/02_cell2location_GSE282302.py"

cd "$WORKDIR"

mkdir -p logs

export PYTHONNOUSERSITE=True

# CPU thread settings
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK

echo "============================================================"
echo "PDAC Cell2location Deconvolution"
echo "Job ID: ${SLURM_JOB_ID:-NA}"
echo "Node: $(hostname)"
echo "Start time: $(date)"
echo "Working directory: $(pwd)"
echo "Python: $PYTHON"
echo "Script: $SCRIPT"
echo "CPUs: ${SLURM_CPUS_PER_TASK:-NA}"
echo "============================================================"
echo

"$PYTHON" "$SCRIPT"

echo
echo "============================================================"
echo "End time: $(date)"
echo "CELL2LOCATION JOB COMPLETE"
echo "============================================================"
