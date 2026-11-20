#!/bin/bash
#SBATCH --job-name=rv8-galsam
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
mkdir -p ~/rv8/galsam
"$PY" ~/rv8/code/scripts/review2/round6_gallery_samples.py DUB_23 ~/rv8/galsam 80 &
"$PY" ~/rv8/code/scripts/review2/round6_gallery_samples.py DUB_19 ~/rv8/galsam 60 &
wait
"$PY" ~/rv8/code/scripts/review2/round6_gallery_samples.py DUB_10 ~/rv8/galsam 40 &
"$PY" ~/rv8/code/scripts/review2/round6_gallery_samples.py DUB_16 ~/rv8/galsam 60 &
wait
