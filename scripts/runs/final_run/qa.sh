#!/bin/bash
# Step 5: QA of one log (tasks 0-30) or one gold part (tasks 31-51) from master, one per task.
#SBATCH --job-name=fr-qa
#SBATCH --partition=cpu
#SBATCH --time=00:40:00
#SBATCH --exclusive
#SBATCH --mem=32G
#SBATCH --output=/home/morgaoli/final_run/logs/%x_%A_%a.log
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd ~/wood-defect-seg
export WOODSEG_DATA_ROOT=$PWD/data OMP_NUM_THREADS=4 MPLBACKEND=Agg
unset PYTHONPATH
i=$SLURM_ARRAY_TASK_ID
if [ "$i" -lt 31 ]; then kind=log; else kind=gold; i=$((i - 31)); fi
poetry run python ~/final_run/qa_log.py "$kind" "$i"
echo "== qa $kind $i done"
