#!/bin/bash
# Flat faces on all logs, in one job. L=<label dir> O=<out> sbatch faces13.sh   (amd: one job of mine at a time)
#SBATCH --job-name=r13-faces
#SBATCH --partition=amd
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=160G
#SBATCH --output=/home/morgaoli/r13/logs/%x_%j.log
export PATH="$HOME/.local/bin:$PATH" OMP_NUM_THREADS=1; cd ~/wood-defect-seg
export PY=$(poetry env info -p)/bin/python L=${L:-$HOME/rv15/after} O=${O:-$HOME/r13/faces}
ls data/annotation/cases | grep DUB_ | sort -V | xargs -P 31 -I{} bash -c 'LABELS=$L/{}.nii.gz "$PY" ~/r13/faces13.py {} $O'
echo "== done $(date)"
