#!/bin/bash
#SBATCH --job-name=v2-goldpin
#SBATCH --partition=serial
#SBATCH --time=00:25:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=30G
#SBATCH --output=/home/morgaoli/v2/logs/%x_%j.log
cd ~/wood-defect-seg
PY=$(~/.local/bin/poetry env info -p)/bin/python
G=data/raw/labels_final_v10
SRC=$G OUT=$HOME/v2/gold_pin $PY ~/rv15/r12/pinholes.py run $(ls $G/*.nii.gz | xargs -n1 basename | sed s/.nii.gz//)
