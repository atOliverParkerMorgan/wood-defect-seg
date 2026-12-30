#!/bin/bash
#SBATCH --job-name=rv15-secs
#SBATCH --partition=cpu
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=30G
#SBATCH --exclusive
#SBATCH --output=/home/morgaoli/rv15/logs/%x_%j.log
# one job, items one after another: "CASE z,z,.." per line on stdin file $1
export PATH="$HOME/.local/bin:$PATH"; cd ~/wood-defect-seg; PY=$(poetry env info -p)/bin/python
while read c z; do MPLBACKEND=Agg "$PY" ~/rv15/r12/secs.py "$c" "$z" ~/rv15/secs; done < "$1"
