#!/bin/bash
#SBATCH --job-name=rv8-look
#SBATCH --partition=cpu
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=36
#SBATCH --exclusive
#SBATCH --mem=60G
#SBATCH --output=/home/morgaoli/rv8/logs/%x_%j.log
export PATH="$HOME/.local/bin:$PATH"
cd ~/wood-defect-seg
export PY=$(poetry env info -p)/bin/python
ls data/annotation/cases | grep DUB | xargs -P 6 -I{} "$PY" ~/rv8/code/scripts/review2/relook.py ~/rv8/page {}
echo "all done $(date)"
