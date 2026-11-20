#!/bin/bash
#SBATCH --job-name=rv6-chg
#SBATCH --partition=cpu
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=36
#SBATCH --exclusive
#SBATCH --mem=60G
#SBATCH --output=/home/morgaoli/rv6/logs/%x_%j.log
export PATH="$HOME/.local/bin:$PATH"
cd ~/wood-defect-seg
PY=$(poetry env info -p)/bin/python
"$PY" ~/rv6/run/change_table.py 8
