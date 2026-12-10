#!/bin/bash
#SBATCH --job-name=rv4-hdbg
#SBATCH --partition=serial
#SBATCH --time=00:25:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --output=/home/morgaoli/rv4/logs/%x_%j.log
export PATH="$HOME/.local/bin:$PATH"
cd ~/wood-defect-seg
export WOODSEG_DATA_ROOT=$PWD/data PYTHONPATH=$HOME/wood-defect-seg-review2/src
$(poetry env info -p)/bin/python ~/rv4/run/hint_debug.py DUB_13 1532
