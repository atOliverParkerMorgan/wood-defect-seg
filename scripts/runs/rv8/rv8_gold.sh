#!/bin/bash
# Round 6 (2026-11-18): the gold parts through the round-4 procedure (crack mouths; no pins or bark rulings on gold, so
# their refined layers of round 3 stand). labels_final_v8, scores in final_gold_v8.
#SBATCH --job-name=rv8-gold
#SBATCH --partition=cpu
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --exclusive
#SBATCH --array=0-20
#SBATCH --output=/home/morgaoli/rv8/logs/%x_%a.log
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd ~/wood-defect-seg
export WOODSEG_DATA_ROOT=$PWD/data OMP_NUM_THREADS=4 MPLBACKEND=Agg PYTHONPATH=$HOME/rv8/code/src
PY=$(poetry env info -p)/bin/python; WS=$(dirname "$PY")/wood-seg
i=$SLURM_ARRAY_TASK_ID
"$WS" annotate final-gold --index "$i" --out data/raw/labels_final_v8 --report data/annotation/final_gold_v8 --gold-crack data/annotation/gold_crack_v3 2>&1 | tail -2
"$WS" annotate final-score --index "$i" --final data/raw/labels_final_v8 --out data/annotation/final_gold_v8 2>&1 | tail -2
echo "== done gold $i $(date)"
