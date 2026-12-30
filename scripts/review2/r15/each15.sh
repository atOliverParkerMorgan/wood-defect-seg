#!/bin/bash
# One script over the logs in one amd job. T=<script.py> O=<out> [L=<label dir>] [CASES="DUB_14 ..."] sbatch each15.sh
#SBATCH --job-name=r15-each
#SBATCH --partition=amd
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=300G
#SBATCH --output=/home/morgaoli/r15/logs/%x_%j.log
export PATH="$HOME/.local/bin:$PATH" OMP_NUM_THREADS=1 MPLBACKEND=Agg; cd ~/wood-defect-seg
export PY=$(poetry env info -p)/bin/python L=${L:-$HOME/r14b/after} O T; mkdir -p $O
echo ${CASES:-$(ls data/annotation/cases | grep DUB_ | sort -V)} | tr ' ' '\n' | xargs -P 31 -I{} bash -c 'LABELS=$L/{}.nii.gz "$PY" ~/r15/$T {} $O'
echo "== done $(date)"
