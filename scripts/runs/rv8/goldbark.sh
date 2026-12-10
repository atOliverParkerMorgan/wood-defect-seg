#!/bin/bash
#SBATCH --job-name=rv8-goldbark
#SBATCH --partition=cpu
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=36
#SBATCH --exclusive
#SBATCH --mem=60G
#SBATCH --output=/home/morgaoli/rv8/logs/%x_%j.log
export PATH="$HOME/.local/bin:$PATH"
cd ~/wood-defect-seg
export WOODSEG_DATA_ROOT=$PWD/data OMP_NUM_THREADS=2 PYTHONPATH=$HOME/rv8/code/src
export PY=$(poetry env info -p)/bin/python
ls data/annotation/gold_bark | xargs -P 7 -I{} "$PY" ~/rv8/code/scripts/review2/round6_gold_bark.py {} > ~/rv8/goldbark.txt 2>&1
echo "all done $(date)"
