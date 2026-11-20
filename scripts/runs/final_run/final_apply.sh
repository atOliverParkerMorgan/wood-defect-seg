#!/bin/bash
# Step 4: final labels of the 31 logs from master, one log per task.
#SBATCH --job-name=fr-apply
#SBATCH --partition=cpu
#SBATCH --time=06:00:00
#SBATCH --exclusive
#SBATCH --mem=60G
#SBATCH --output=/home/morgaoli/final_run/logs/%x_%A_%a.log
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd ~/wood-defect-seg
export WOODSEG_DATA_ROOT=$PWD/data OMP_NUM_THREADS=4 MPLBACKEND=Agg
unset PYTHONPATH
poetry run python ~/final_run/final_apply.py "$SLURM_ARRAY_TASK_ID"
echo "== final apply $SLURM_ARRAY_TASK_ID done"
