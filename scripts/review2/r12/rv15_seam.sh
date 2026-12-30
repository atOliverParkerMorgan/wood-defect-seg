#!/bin/bash
# Round 12: the seam inside the bark on the seam logs (seam.py) on ~/rv15/after. CASES env, one log per task.
#SBATCH --job-name=rv15-seam
#SBATCH --partition=cpu
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --exclusive
#SBATCH --output=/home/morgaoli/rv15/logs/%x_%A_%a.log
export PATH="$HOME/.local/bin:$PATH"; cd ~/wood-defect-seg; PY=$(poetry env info -p)/bin/python
read -ra C <<< "$CASES"; case=${C[$SLURM_ARRAY_TASK_ID]}
export LABELS=~/rv15/after/$case.nii.gz
MPLBACKEND=Agg OMP_NUM_THREADS=4 "$PY" ~/rv15/r12/seam.py "$case" ~/rv15/seam
