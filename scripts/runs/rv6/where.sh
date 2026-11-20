#!/bin/bash
#SBATCH --job-name=rv6-where
#SBATCH --partition=amd
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --output=/home/morgaoli/rv6/logs/%x_%j.log
cd ~/wood-defect-seg
PY=$(~/.local/bin/poetry env info -p)/bin/python
$PY ~/rv6/run/where.py DUB_13 5 0
$PY ~/rv6/run/where.py DUB_30 0 3
