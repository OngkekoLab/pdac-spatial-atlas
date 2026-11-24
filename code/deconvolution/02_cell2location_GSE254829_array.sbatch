#!/bin/bash
#SBATCH --account=csd670
#SBATCH --partition=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --array=0-13
#SBATCH --job-name=GSE254829_c2l
#SBATCH --output=logs/GSE254829_c2l_%A_%a.out
#SBATCH --error=logs/GSE254829_c2l_%A_%a.err

set -euo pipefail

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

WORKDIR="/expanse/lustre/scratch/rchhabra1/temp_project/PancSpatial/PDAC_lab_handoff/04_DATASET_WORKSPACES/GSE254829"
PYTHON="/home/rchhabra1/miniconda3/envs/pdac_cell2loc/bin/python"
CONFIG="$WORKDIR/metadata/deconvolution_config.csv"
MASTER_SCRIPT="$WORKDIR/scripts/02_cell2location_GSE254829.py"

cd "$WORKDIR"

SAMPLE_ID=$(
"$PYTHON" - <<PY
import pandas as pd
df = pd.read_csv("$CONFIG")
print(df.iloc[int("$SLURM_ARRAY_TASK_ID")]["sample_id"])
PY
)

echo "HOST: $(hostname)"
echo "START: $(date)"
echo "ARRAY TASK: $SLURM_ARRAY_TASK_ID"
echo "SAMPLE: $SAMPLE_ID"

TMP_CONFIG="$WORKDIR/metadata/.deconvolution_config_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.csv"

"$PYTHON" - <<PY
import pandas as pd
df = pd.read_csv("$CONFIG")
row = df.iloc[[int("$SLURM_ARRAY_TASK_ID")]]
row.to_csv("$TMP_CONFIG", index=False)
print(row.to_string(index=False))
PY

TMP_SCRIPT="$WORKDIR/scripts/.cell2location_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.py"

sed \
  "s#CONFIG_PATH = Path(\"metadata/deconvolution_config.csv\")#CONFIG_PATH = Path(\"metadata/.deconvolution_config_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.csv\")#" \
  "$MASTER_SCRIPT" > "$TMP_SCRIPT"

"$PYTHON" "$TMP_SCRIPT"

rm -f "$TMP_CONFIG" "$TMP_SCRIPT"

echo "END: $(date)"
