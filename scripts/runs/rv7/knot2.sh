#!/bin/bash
#SBATCH --job-name=rv7-knot2
#SBATCH --partition=cpu
#SBATCH --time=01:30:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --exclusive
#SBATCH --output=/home/morgaoli/rv7/logs/%x_%j.log
export PATH="$HOME/.local/bin:$PATH"
cd ~/wood-defect-seg
export WOODSEG_DATA_ROOT=$PWD/data OMP_NUM_THREADS=8 MPLBACKEND=Agg PYTHONPATH=$HOME/rv6/code/src
export KNOT_OVERRIDE='{"Z_BAND_MM": 12.0, "RIM_MM": 14.0, "D_KEEP_MM": 14.0}'
PY=$(poetry env info -p)/bin/python
"$PY" ~/rv7/run/round5_knot_probe.py DUB_39 DUB_2 > ~/rv7/knotprobe2.txt 2>&1
