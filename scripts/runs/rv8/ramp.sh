#!/bin/bash
#SBATCH --job-name=rv8-ramp
#SBATCH --partition=cpu
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --exclusive
#SBATCH --output=/home/morgaoli/rv8/logs/%x_%j.log
export PATH="$HOME/.local/bin:$PATH"
cd ~/wood-defect-seg
export WOODSEG_DATA_ROOT=$PWD/data OMP_NUM_THREADS=8 MPLBACKEND=Agg PYTHONPATH=$HOME/rv8/code/src
PY=$(poetry env info -p)/bin/python
"$PY" ~/rv8/code/scripts/review2/round6_probe.py ramp DUB_24 DUB_27 DUB_28 DUB_23 > ~/rv8/probe_ramp.txt 2>&1 &
"$PY" ~/rv8/code/scripts/review2/round6_probe.py ramp DUB_31 DUB_34 DUB_35 > ~/rv8/probe_ramp2.txt 2>&1 &
wait
