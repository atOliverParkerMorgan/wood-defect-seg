#!/bin/bash
# Images for the final-label review page: 31 logs then 21 gold parts, one per task.
#SBATCH --job-name=rv-render
#SBATCH --partition=cpu
#SBATCH --time=01:00:00
#SBATCH --mem=24G
#SBATCH --output=/home/morgaoli/review_fix/logs/%x_%A_%a.log
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd ~/wood-defect-seg
export MPLBACKEND=Agg
$(poetry env info -p)/bin/python ~/review_fix/review_render.py "$SLURM_ARRAY_TASK_ID"
