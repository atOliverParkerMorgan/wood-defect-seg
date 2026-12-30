#!/bin/bash
# The round-15 audit and the sheets of all logs in one job. L=<label dir> O=<out> sbatch audit15.sh   (amd: one job of mine at a time)
#SBATCH --job-name=r15-audit
#SBATCH --partition=amd
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=300G
#SBATCH --output=/home/morgaoli/r15/logs/%x_%j.log
export PATH="$HOME/.local/bin:$PATH" OMP_NUM_THREADS=1 MPLBACKEND=Agg; cd ~/wood-defect-seg
export PY=$(poetry env info -p)/bin/python L=${L:-$HOME/r14b/after} O=${O:-$HOME/r15/audit}
ls data/annotation/cases | grep DUB_ | sort -V | xargs -P 31 -I{} bash -c 'LABELS=$L/{}.nii.gz "$PY" ~/r15/audit15.py {} $O; LABELS=$L/{}.nii.gz "$PY" ~/r15/sheet15.py {} $O'
echo "== done $(date)"
