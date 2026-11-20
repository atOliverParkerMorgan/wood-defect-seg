#!/bin/bash
#SBATCH --job-name=rv5-render
#SBATCH --partition=serial
#SBATCH --time=00:25:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --output=/home/morgaoli/rv4/logs/%x_%j.log
export PATH="$HOME/.local/bin:$PATH"
PY=$(cd ~/wood-defect-seg && poetry env info -p)/bin/python
cd ~/wood-defect-seg
for i in 5 26; do
  /usr/bin/time -f "%e s %M KB" env REVIEW_REPO=$HOME/wood-defect-seg REVIEW_OUT=$HOME/rv5/try REVIEW_BEFORE=data/release/final_labels_2026-10-29 REVIEW_GOLD_NEW=data/raw/labels_final_v5 "$PY" $HOME/wood-defect-seg-review2/scripts/review2/render.py $i
done
ls -la ~/rv5/try/img ~/rv5/try/cases
