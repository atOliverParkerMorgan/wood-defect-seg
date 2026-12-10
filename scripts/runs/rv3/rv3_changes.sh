#!/bin/bash
#SBATCH --job-name=rv3-changes
#SBATCH --partition=amd
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=200G
#SBATCH --output=/home/morgaoli/rv3/logs/%x_%j.log
export PATH="$HOME/.local/bin:$PATH"
cd ~/wood-defect-seg
$(poetry env info -p)/bin/python ~/rv3/run/change_table.py
