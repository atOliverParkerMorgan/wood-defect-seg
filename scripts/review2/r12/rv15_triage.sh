#!/bin/bash
# Round 12 triage (2026-12-17): triage.py on every log's round-11 build, one log per task, a node to itself.
#   sbatch --array=0-30%10 rv15_triage.sh
#SBATCH --job-name=rv15-tri
#SBATCH --partition=cpu
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --exclusive
#SBATCH --output=/home/morgaoli/rv15/logs/%x_%A_%a.log
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd ~/wood-defect-seg
PY=$(poetry env info -p)/bin/python
case=$(python3 -c "import os; r='data/annotation/cases'; print(sorted(d for d in os.listdir(r) if os.path.exists(f'{r}/{d}/meta.json'))[$SLURM_ARRAY_TASK_ID])")
echo "== $case $(date)"
MPLBACKEND=Agg OMP_NUM_THREADS=8 "$PY" ~/rv15/r12/triage.py "$case" ~/rv15/triage
echo "== done $case $(date)"
