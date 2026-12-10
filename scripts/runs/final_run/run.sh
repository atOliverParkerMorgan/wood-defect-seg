#!/bin/bash
# Run one python command from the data repo with the final-labels worktree code, on an exclusive node.
#SBATCH --job-name=fr-run
#SBATCH --partition=cpu
#SBATCH --time=02:00:00
#SBATCH --exclusive
#SBATCH --mem=60G
#SBATCH --output=/home/morgaoli/final_run/logs/%x_%j.log
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd ~/wood-defect-seg
export WOODSEG_DATA_ROOT=$PWD/data OMP_NUM_THREADS=4 MPLBACKEND=Agg PYTHONPATH=${CODE:-$HOME/wood-defect-seg-final}/src
PY=$(poetry env info -p)/bin/python
for spec in "$@"; do $PY $spec & done; wait
