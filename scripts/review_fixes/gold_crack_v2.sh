#!/bin/bash
#SBATCH --job-name=rv-goldcrack
#SBATCH --partition=cpu
#SBATCH --time=01:00:00
#SBATCH --mem=24G
#SBATCH --cpus-per-task=2
#SBATCH --output=/home/morgaoli/review_fix/logs/%x_%A_%a.log
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd ~/wood-defect-seg
export WOODSEG_DATA_ROOT=$PWD/data OMP_NUM_THREADS=2 MPLBACKEND=Agg PYTHONPATH=$HOME/wood-defect-seg-review/src
mkdir -p ~/review_fix/gold_crack_v2_labels
poetry run python ~/review_fix/gold_crack_v2.py "$SLURM_ARRAY_TASK_ID"
