#!/bin/bash
# Gold v4 again after 9c18e08 (the refined bark layer is unchanged).
#SBATCH --job-name=rv3-gold2
#SBATCH --partition=cpu
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --exclusive
#SBATCH --array=0-20
#SBATCH --output=/home/morgaoli/rv3/logs/%x_%a.log
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd ~/wood-defect-seg
export WOODSEG_DATA_ROOT=$PWD/data OMP_NUM_THREADS=4 MPLBACKEND=Agg PYTHONPATH=$HOME/wood-defect-seg-review2/src
PY=$(poetry env info -p)/bin/python; WS=$(dirname "$PY")/wood-seg
i=$SLURM_ARRAY_TASK_ID
"$WS" annotate final-gold --index "$i" --out data/raw/labels_final_v4 --report data/annotation/final_gold_v4 --gold-crack data/annotation/gold_crack_v3 2>&1 | tail -2
"$WS" annotate final-score --index "$i" --final data/raw/labels_final_v4 --out data/annotation/final_gold_v4 2>&1 | tail -2
echo "== done gold $i $(date)"
