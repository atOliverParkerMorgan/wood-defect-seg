#!/bin/bash
#SBATCH --job-name=rv8-sheet
#SBATCH --partition=cpu
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --output=/home/morgaoli/rv8/logs/%x_%j.log
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd ~/wood-defect-seg
export WOODSEG_DATA_ROOT=$PWD/data PYTHONPATH=$HOME/rv8/code/src
PY=$(poetry env info -p)/bin/python
rm -rf ~/rv8/sheets; mkdir -p ~/rv8/sheets
"$PY" ~/rv8/run/ba_sheet.py ~/rv8/sheets DUB_4 97,340,549,897,1036
"$PY" ~/rv8/run/ba_sheet.py ~/rv8/sheets DUB_4 mouths
"$PY" ~/rv8/run/ba_sheet.py ~/rv8/sheets DUB_16 mouths
"$PY" ~/rv8/run/ba_sheet.py ~/rv8/sheets DUB_2 1312
