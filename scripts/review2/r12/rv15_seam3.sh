#!/bin/bash
# Round 12: the faint seam as a CT valley (seam3.py) on ~/rv15/after -> ~/rv15/seam3. CASES="DUB_16 ..." sbatch rv15_seam3.sh
#SBATCH --job-name=rv15-seam3
#SBATCH --partition=cpu
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --exclusive
#SBATCH --output=/home/morgaoli/rv15/logs/%x_%j.log
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd ~/wood-defect-seg
PY=$(poetry env info -p)/bin/python
for case in $CASES; do
  echo "== $case $(date)"
  LABELS=~/rv15/after/$case.nii.gz MPLBACKEND=Agg OMP_NUM_THREADS=4 "$PY" ~/rv15/r12/seam3.py "$case" ~/rv15/seam3
done
echo "== done $(date)"
