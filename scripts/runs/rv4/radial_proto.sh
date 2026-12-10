#!/bin/bash
#SBATCH --job-name=rv5-radial
#SBATCH --partition=serial
#SBATCH --time=00:25:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=40G
#SBATCH --output=/home/morgaoli/rv4/logs/%x_%j.log
export PATH="$HOME/.local/bin:$PATH"
PY=$(cd ~/wood-defect-seg && poetry env info -p)/bin/python
cd ~/wood-defect-seg
"$PY" ~/rv4/run/radial_proto.py ~/rv4/radial DUB_16 176 DUB_13 46 DUB_16 156
