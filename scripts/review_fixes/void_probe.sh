#!/bin/bash
#SBATCH --job-name=void-probe
#SBATCH --partition=cpu
#SBATCH --time=00:40:00
#SBATCH --mem=20G
#SBATCH --cpus-per-task=1
#SBATCH --array=0-51%12
#SBATCH --output=/home/morgaoli/review_probe/logs/%A_%a.log
export PATH="$HOME/.local/bin:$PATH"
cd ~/wood-defect-seg
PY=$(poetry env info -p)/bin/python
$PY ~/review_probe/void_probe.py "$SLURM_ARRAY_TASK_ID"
