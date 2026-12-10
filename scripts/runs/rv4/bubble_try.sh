#!/bin/bash
#SBATCH --job-name=rv4-btry
#SBATCH --partition=cpu
#SBATCH --time=00:40:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=60G
#SBATCH --exclusive
#SBATCH --output=/home/morgaoli/rv4/logs/%x_%j.log
export PATH="$HOME/.local/bin:$PATH"
PY=$(cd ~/wood-defect-seg && poetry env info -p)/bin/python
export PYTHONPATH=$HOME/wood-defect-seg-review2/src
cd ~/wood-defect-seg
"$PY" ~/rv4/run/bubble_try.py DUB_14 DUB_10
