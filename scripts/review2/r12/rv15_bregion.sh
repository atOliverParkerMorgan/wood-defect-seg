#!/bin/bash
#SBATCH --job-name=rv15-br
#SBATCH --partition=cpu
#SBATCH --time=00:40:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=40G
#SBATCH --exclusive
#SBATCH --output=/home/morgaoli/rv15/logs/%x_%A_%a.log
# local_fix.py, one log per task: CASES env (space separated), array index -> case
export PATH="$HOME/.local/bin:$PATH"; cd ~/wood-defect-seg; PY=$(poetry env info -p)/bin/python
read -ra C <<< "$CASES"; case=${C[$SLURM_ARRAY_TASK_ID]}
L=~/rv15/r12lab/$case.nii.gz; [ -f "$L" ] && export LABELS="$L"
MPLBACKEND=Agg "$PY" ~/rv15/r12/bark_region.py "$case" ~/rv15/r12/bark_regions.json ~/rv15/bregion
