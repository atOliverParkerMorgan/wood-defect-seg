#!/bin/bash
# Round 6: voids.galleries dry run on the 31 logs of the release, in ONE job on the amd node (xargs).
#SBATCH --job-name=rv8-galdry
#SBATCH --partition=amd
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=480G
#SBATCH --output=/home/morgaoli/rv8/logs/%x_%j.log
export PATH="$HOME/.local/bin:$PATH"
cd ~/wood-defect-seg
export WOODSEG_DATA_ROOT=$PWD/data OMP_NUM_THREADS=4 MPLBACKEND=Agg PYTHONPATH=$HOME/rv8/code/src
export PY=$(poetry env info -p)/bin/python
ls data/annotation/cases | grep DUB | xargs -P 8 -I{} sh -c "\"\$PY\" ~/rv8/code/scripts/review2/round6_galleries_dry.py {} 2>~/rv8/logs/galdry_{}.err" > ~/rv8/galdry.jsonl
echo "all done $(date)"
