#!/bin/bash
# scan15.py and the flat faces of all logs in one job. L=<label dir> O=<out> sbatch scan15.sh
#SBATCH --job-name=r15-scan
#SBATCH --partition=amd
#SBATCH --time=00:40:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=300G
#SBATCH --output=/home/morgaoli/r15/logs/%x_%j.log
export PATH="$HOME/.local/bin:$PATH" OMP_NUM_THREADS=1 MPLBACKEND=Agg; cd ~/wood-defect-seg
export PY=$(poetry env info -p)/bin/python L=${L:-$HOME/r14b/after} O=${O:-$HOME/r15/scan}
ls data/annotation/cases | grep DUB_ | sort -V | xargs -P 31 -I{} bash -c 'LABELS=$L/{}.nii.gz "$PY" ~/r15/scan15.py {} $O; LABELS=$L/{}.nii.gz "$PY" ~/r13/faces13.py {} $O/faces'
echo "== done $(date)"
