#!/bin/bash
#SBATCH --job-name=rv15-ed
#SBATCH --partition=cpu
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=30G
#SBATCH --exclusive
#SBATCH --output=/home/morgaoli/rv15/logs/%x_%j.log
export PATH="$HOME/.local/bin:$PATH"; cd ~/wood-defect-seg; PY=$(poetry env info -p)/bin/python; export PYTHONPATH=$HOME/rv15/code/src
while read c z; do L=~/rv15/r12lab/$c.nii.gz; if [ -f "$L" ]; then export LABELS="$L"; else unset LABELS; fi; MPLBACKEND=Agg "$PY" ~/rv15/r12/edge_strips.py "$c" "$z" ~/rv15/edges; done < "$1"
