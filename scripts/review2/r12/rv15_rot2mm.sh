#!/bin/bash
# Round 12: crack next to rot is rot (rot2mm.py) on ~/rv15/after -> ~/rv15/rot2mm. sbatch --array=0-30%10 rv15_rot2mm.sh
#SBATCH --job-name=rv15-rot2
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
case=$(python3 -c "import os; r='data/annotation/cases'; print(sorted(d for d in os.listdir(r) if os.path.exists(f'{r}/{d}/meta.json'))[$SLURM_ARRAY_TASK_ID])")
L=~/rv15/after/$case.nii.gz
[ -f "$L" ] && export LABELS="$L"
echo "== $case ${LABELS:-build} $(date)"
MPLBACKEND=Agg OMP_NUM_THREADS=4 "$PY" ~/rv15/r12/rot2mm.py "$case" ~/rv15/rot2mm
echo "== done $case $(date)"
