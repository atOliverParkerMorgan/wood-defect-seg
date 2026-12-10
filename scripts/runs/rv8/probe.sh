#!/bin/bash
#SBATCH --job-name=rv8-probe
#SBATCH --partition=cpu
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --exclusive
#SBATCH --output=/home/morgaoli/rv8/logs/%x_%j.log
export PATH="$HOME/.local/bin:$PATH"
cd ~/wood-defect-seg
export WOODSEG_DATA_ROOT=$PWD/data OMP_NUM_THREADS=8 MPLBACKEND=Agg PYTHONPATH=$HOME/rv8/code/src
PY=$(poetry env info -p)/bin/python
"$PY" ~/rv8/code/scripts/review2/round6_probe.py bark DUB_23 DUB_24 DUB_27 DUB_28 DUB_31 DUB_34 DUB_25 DUB_26 DUB_30 DUB_35 > ~/rv8/probe_bark.txt 2>&1 &
"$PY" ~/rv8/code/scripts/review2/round6_probe.py voids DUB_23 DUB_25 DUB_24 DUB_28 DUB_34 DUB_26 DUB_35 > ~/rv8/probe_voids.txt 2>&1 &
wait
