#!/bin/bash
# Crops where CASES changed class A -> B against the 2026-11-14 backup (diff_points.py + crops_at.py), one exclusive node.
#SBATCH --job-name=rv8-dcrop
#SBATCH --partition=cpu
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=16
#SBATCH --exclusive
#SBATCH --mem=60G
#SBATCH --output=/home/morgaoli/rv8/logs/%x_%j.log
export PATH="$HOME/.local/bin:$PATH"
cd ~/wood-defect-seg
export WOODSEG_DATA_ROOT=$PWD/data PYTHONPATH=$HOME/rv8/code/src
PY=$(poetry env info -p)/bin/python
for c in $CASES; do
  P=$("$PY" ~/rv8/code/scripts/review2/diff_points.py ~/rv8/final_before/$c.nii.gz data/annotation/cases/$c/final/$c.nii.gz ${A:-4} ${B:-1} ${N:-6})
  "$PY" ~/rv8/code/scripts/review2/crops_at.py data/annotation/cases/$c/final/$c.nii.gz $c ~/rv8/crops/d${A:-4}${B:-1}_$c.npz $(echo $P | tr + " ") &
done
wait
