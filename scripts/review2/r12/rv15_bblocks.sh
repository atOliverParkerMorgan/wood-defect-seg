#!/bin/bash
# bark_blocks.py for the logs listed in bark_steps.json (array index -> log with steps)
#SBATCH --job-name=rv15-bb
#SBATCH --partition=cpu
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --exclusive
#SBATCH --output=/home/morgaoli/rv15/logs/%x_%A_%a.log
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd ~/wood-defect-seg
PY=$(poetry env info -p)/bin/python
S=~/rv15/bark_steps.json
case=$(python3 -c "import json; d=json.load(open('$S')); print(sorted(k for k,v in d.items() if v)[$SLURM_ARRAY_TASK_ID])")
L=~/rv15/r12lab/$case.nii.gz; [ -f "$L" ] && export LABELS="$L"
MPLBACKEND=Agg OMP_NUM_THREADS=4 "$PY" ~/rv15/r12/bark_blocks.py "$case" "$S" ~/rv15/bblocks
