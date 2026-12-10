#!/bin/bash
#SBATCH --job-name=rv3-insdiag
#SBATCH --partition=serial
#SBATCH --time=00:25:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=40G
#SBATCH --output=/home/morgaoli/rv3/logs/%x_%j.log
export PATH="$HOME/.local/bin:$PATH"
cd ~/wood-defect-seg
$(poetry env info -p)/bin/python ~/rv3/run/ins_diag.py DUB_22 DUB_14 DUB_23
