#!/bin/bash
#SBATCH --job-name=rv7-por
#SBATCH --partition=cpu
#SBATCH --time=01:30:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --exclusive
#SBATCH --output=/home/morgaoli/rv7/logs/%x_%j.log
export PATH="$HOME/.local/bin:$PATH"
cd ~/wood-defect-seg
export WOODSEG_DATA_ROOT=$PWD/data OMP_NUM_THREADS=8 MPLBACKEND=Agg PYTHONPATH=$HOME/rv6/code/src
PY=$(poetry env info -p)/bin/python
"$PY" ~/rv7/run/round5_porosity.py DUB_36 DUB_13 DUB_18 DUB_23 DUB_8 > ~/rv7/porosity.txt 2>&1
