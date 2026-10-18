#!/bin/bash
#SBATCH --job-name=void-dry
#SBATCH --partition=cpu
#SBATCH --time=01:00:00
#SBATCH --mem=30G
#SBATCH --cpus-per-task=2
#SBATCH --array=0-30%10
#SBATCH --output=/home/morgaoli/review_probe/logs/dry_%A_%a.log
export PATH="$HOME/.local/bin:$PATH"
cd ~/wood-defect-seg
export WOODSEG_DATA_ROOT=$PWD/data PYTHONPATH=$HOME/wood-defect-seg-review/src MPLBACKEND=Agg
PY=$(poetry env info -p)/bin/python
$PY ~/review_probe/void_dry.py "$SLURM_ARRAY_TASK_ID"
