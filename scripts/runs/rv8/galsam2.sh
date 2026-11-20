#!/bin/bash
#SBATCH --job-name=rv8-galsam2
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
mkdir -p ~/rv8/galsam2
"$PY" ~/rv8/code/scripts/review2/round6_gallery_samples.py DUB_26 ~/rv8/galsam2 45 ~/rv8/final_before/DUB_26.nii.gz &
"$PY" ~/rv8/code/scripts/review2/round6_gallery_samples.py DUB_25 ~/rv8/galsam2 45 ~/rv8/final_before/DUB_25.nii.gz &
wait
