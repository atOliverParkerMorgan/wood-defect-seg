#!/bin/bash
# Gold v2 of the 21 parts (CMD=final-gold) into data/raw/labels_final_v2, or the zero-labour score against it
# (CMD=final-score), with the review-fixes code (void step). The 2026-10-13 gold (labels_final) is not touched.
#SBATCH --job-name=rv-gold
#SBATCH --partition=cpu
#SBATCH --time=04:00:00
#SBATCH --mem=40G
#SBATCH --cpus-per-task=4
#SBATCH --output=/home/morgaoli/review_probe/logs/%x_%A_%a.log
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd ~/wood-defect-seg
export WOODSEG_DATA_ROOT=$PWD/data OMP_NUM_THREADS=4 MPLBACKEND=Agg PYTHONPATH=$HOME/wood-defect-seg-review/src
if [ "${CMD:-final-gold}" = final-gold ]; then
  poetry run wood-seg annotate final-gold --index "$SLURM_ARRAY_TASK_ID" --out data/raw/labels_final_v2 --report data/annotation/final_gold_v2
else
  poetry run wood-seg annotate final-score --index "$SLURM_ARRAY_TASK_ID" --final data/raw/labels_final_v2 --out data/annotation/final_gold_v2
fi
echo "== ${CMD:-final-gold} $SLURM_ARRAY_TASK_ID done"
