#!/bin/bash
#SBATCH --job-name=rv4-bubble
#SBATCH --partition=cpu
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=60G
#SBATCH --exclusive
#SBATCH --output=/home/morgaoli/rv4/logs/%x_%j.log
export PATH="$HOME/.local/bin:$PATH"
PY=$(cd ~/wood-defect-seg && poetry env info -p)/bin/python
export PYTHONPATH=$HOME/wood-defect-seg-review2/src
cd ~/wood-defect-seg
"$PY" ~/rv4/run/bubble_diag.py ~/rv4/bubbles.json DUB_14 DUB_16 DUB_4 DUB_2 DUB_10 DUB_13 DUB_15 DUB_18 DUB_23
