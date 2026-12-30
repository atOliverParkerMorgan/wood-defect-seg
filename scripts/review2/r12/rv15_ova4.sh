#!/bin/bash
# Round 12 overview (2026-12-17): overview.py (shell + core views) on every log's round-11 build, one log per task.
#   sbatch --array=0-30%10 rv15_overview.sh
#SBATCH --job-name=rv15-ova
#SBATCH --partition=cpu
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --exclusive
#SBATCH --output=/home/morgaoli/rv15/logs/%x_%A_%a.log
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd ~/wood-defect-seg
PY=$(poetry env info -p)/bin/python
case=$(python3 -c "import os; r='data/annotation/cases'; print(sorted(d for d in os.listdir(r) if os.path.exists(f'{r}/{d}/meta.json'))[$SLURM_ARRAY_TASK_ID])")
export LABELS=~/rv15/after/$case.nii.gz; echo "== $case $(date)"
MPLBACKEND=Agg OMP_NUM_THREADS=4 "$PY" ~/rv15/r12/overview.py "$case" ~/rv15/ova4
echo "== done $case $(date)"
