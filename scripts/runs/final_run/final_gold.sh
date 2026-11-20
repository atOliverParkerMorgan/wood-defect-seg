#!/bin/bash
# Step 4: final gold of the 21 parts (CMD=final-gold) or the zero-labour score against it (CMD=final-score).
#SBATCH --job-name=fr-gold
#SBATCH --partition=cpu
#SBATCH --time=04:00:00
#SBATCH --exclusive
#SBATCH --mem=60G
#SBATCH --output=/home/morgaoli/final_run/logs/%x_%A_%a.log
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd ~/wood-defect-seg
export WOODSEG_DATA_ROOT=$PWD/data OMP_NUM_THREADS=4 MPLBACKEND=Agg
unset PYTHONPATH
poetry run wood-seg annotate "${CMD:-final-gold}" --index "$SLURM_ARRAY_TASK_ID"
echo "== ${CMD:-final-gold} $SLURM_ARRAY_TASK_ID done"
