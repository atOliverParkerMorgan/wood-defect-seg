#!/bin/bash
#SBATCH --job-name=rv8-rampall
#SBATCH --partition=cpu
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=36
#SBATCH --exclusive
#SBATCH --mem=60G
#SBATCH --output=/home/morgaoli/rv8/logs/%x_%j.log
export PATH="$HOME/.local/bin:$PATH"
cd ~/wood-defect-seg
export WOODSEG_DATA_ROOT=$PWD/data OMP_NUM_THREADS=2 MPLBACKEND=Agg PYTHONPATH=$HOME/rv8/code/src
export PY=$(poetry env info -p)/bin/python
ls data/annotation/cases | grep DUB | xargs -P 6 -I{} sh -c "\"\$PY\" ~/rv8/code/scripts/review2/round6_probe_c.py rampall {}:/home/morgaoli/rv8/final_before/{}.bark.layer_refined.nii.gz > ~/rv8/logs/rampall_{}.txt 2>&1"
cat ~/rv8/logs/rampall_*.txt > ~/rv8/rampall.txt; echo "all done $(date)"
