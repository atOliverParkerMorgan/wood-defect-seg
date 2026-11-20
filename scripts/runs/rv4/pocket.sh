#!/bin/bash
#SBATCH --job-name=rv4-pocket
#SBATCH --partition=cpu
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=60G
#SBATCH --output=/home/morgaoli/rv4/logs/%x_%j.log
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd ~/wood-defect-seg
export WOODSEG_DATA_ROOT=$PWD/data MPLBACKEND=Agg PYTHONPATH=$HOME/wood-defect-seg-review2/src
PY=$(poetry env info -p)/bin/python
"$PY" ~/rv4/run/pocket_diag.py ~/rv4/pocket_$1.json "$1"
