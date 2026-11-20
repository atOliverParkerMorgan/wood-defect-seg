#!/bin/bash
# Round 5 (2026-11-14): the gold parts through the round-4 procedure (crack mouths; no pins or bark rulings on gold, so
# their refined layers of round 3 stand). labels_final_v7, scores in final_gold_v7.
#SBATCH --job-name=rv7-gold
#SBATCH --partition=cpu
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --exclusive
#SBATCH --array=0-20
#SBATCH --output=/home/morgaoli/rv7/logs/%x_%a.log
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd ~/wood-defect-seg
export WOODSEG_DATA_ROOT=$PWD/data OMP_NUM_THREADS=4 MPLBACKEND=Agg PYTHONPATH=$HOME/rv7/code/src
PY=$(poetry env info -p)/bin/python; WS=$(dirname "$PY")/wood-seg
i=$SLURM_ARRAY_TASK_ID
"$WS" annotate final-gold --index "$i" --out data/raw/labels_final_v7 --report data/annotation/final_gold_v7 --gold-crack data/annotation/gold_crack_v3 2>&1 | tail -2
"$WS" annotate final-score --index "$i" --final data/raw/labels_final_v7 --out data/annotation/final_gold_v7 2>&1 | tail -2
echo "== done gold $i $(date)"
