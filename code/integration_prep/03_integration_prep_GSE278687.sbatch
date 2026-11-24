#!/bin/bash

#SBATCH --account=csd670
#SBATCH --partition=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --job-name=PDAC_step3
#SBATCH --output=logs/step3_%j.out
#SBATCH --error=logs/step3_%j.err

set -euo pipefail

WORKDIR="/path/to/PDAC_lab_handoff/04_DATASET_WORKSPACES/GSEXXXXXX"
PYTHON="/path/to/python"
SCRIPT="scripts/03_integration_prep_GSEXXXXXX.py"

cd "$WORKDIR"

echo "HOST: $(hostname)"
echo "START: $(date)"

"$PYTHON" "$SCRIPT"

echo "END: $(date)"
