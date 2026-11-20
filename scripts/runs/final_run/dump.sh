#!/bin/bash
#SBATCH --job-name=fr-dump
#SBATCH --partition=cpu
#SBATCH --time=01:00:00
#SBATCH --exclusive
#SBATCH --mem=60G
#SBATCH --output=/home/morgaoli/final_run/logs/%x_%j.log
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd ~/wood-defect-seg
export WOODSEG_DATA_ROOT=$PWD/data OMP_NUM_THREADS=2 PYTHONPATH=$HOME/wood-defect-seg-final/src
PY=$(poetry env info -p)/bin/python
# each argument is "name z1 z2 ..." quoted
for spec in "$@"; do $PY ~/final_run/dump_slices.py $spec & done; wait
