#!/bin/bash
#SBATCH --job-name=rv4-diag
#SBATCH --partition=cpu
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=60G
#SBATCH --output=/home/morgaoli/rv4/logs/%x_%j.log
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd ~/wood-defect-seg
export WOODSEG_DATA_ROOT=$PWD/data MPLBACKEND=Agg PYTHONPATH=$HOME/wood-defect-seg-review2/src
PY=$(poetry env info -p)/bin/python
what=$1; shift
if [ "$what" = bark ]; then "$PY" ~/rv4/run/bark_polar.py ~/rv4/polar "$@"; else "$PY" ~/rv4/run/void_diag.py ~/rv4/void_$1.json "$@"; fi
