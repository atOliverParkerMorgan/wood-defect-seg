#!/bin/bash
#SBATCH --job-name=gold-diff
#SBATCH --partition=cpu
#SBATCH --exclusive
#SBATCH --time=0-01:00:00
#SBATCH --mem=32G
#SBATCH --output=/home/morgaoli/rv8/logs/%x_%j.log
export PATH="$HOME/.local/bin:$PATH"
cd ~/wood-defect-seg
$(poetry env info -p)/bin/python ~/rv8/run/gold_diff.py data/raw/labels_final_v8 ~/rv8/labels_final_v9_dry > ~/rv8/gold_diff_v8_v9.jsonl
echo "== done $(date)"
