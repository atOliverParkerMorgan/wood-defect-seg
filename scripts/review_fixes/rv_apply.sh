#!/bin/bash
# Rebuild the final labels of the 31 logs with the review-fixes code, one log per task.
#SBATCH --job-name=rv-apply
#SBATCH --partition=cpu
#SBATCH --time=06:00:00
#SBATCH --exclusive
#SBATCH --mem=60G
#SBATCH --output=/home/morgaoli/review_fix/logs/%x_%A_%a.log
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd ~/wood-defect-seg
export WOODSEG_DATA_ROOT=$PWD/data OMP_NUM_THREADS=4 MPLBACKEND=Agg PYTHONPATH=$HOME/wood-defect-seg-review/src
poetry run python ~/review_fix/rv_apply.py "$SLURM_ARRAY_TASK_ID"
echo "== rv apply $SLURM_ARRAY_TASK_ID done"
