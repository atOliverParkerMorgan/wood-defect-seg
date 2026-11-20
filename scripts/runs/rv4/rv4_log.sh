#!/bin/bash
# Review 2 round 3 (2026-10-29): one log per task, a node to itself (two of the user's jobs on a node kill each other
# when one ends). Bark refine, rebuild (pins last), insect check.
#SBATCH --job-name=rv4-log
#SBATCH --partition=cpu
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --exclusive
#SBATCH --array=0-30
#SBATCH --output=/home/morgaoli/rv4/logs/%x_%a.log
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd ~/wood-defect-seg
export WOODSEG_DATA_ROOT=$PWD/data OMP_NUM_THREADS=4 MPLBACKEND=Agg PYTHONPATH=$HOME/wood-defect-seg-review2/src
PY=$(poetry env info -p)/bin/python; WS=$(dirname "$PY")/wood-seg
i=$SLURM_ARRAY_TASK_ID
case=$(python3 -c "import os; r='data/annotation/cases'; print(sorted(d for d in os.listdir(r) if os.path.exists(f'{r}/{d}/meta.json'))[$i])")
echo "== $case $(date)"
mkdir -p ~/rv4/final_before
for f in layer_refined.nii.gz refine.json; do   # the round-2 refined layer, before bark-refine replaces it
  [ -e ~/rv4/final_before/$case.bark.$f ] || [ -e ~/rv4/final_before/$case.bark.NOT_ROUND2 ] || cp -p data/annotation/cases/$case/bark/$f ~/rv4/final_before/$case.bark.$f 2>/dev/null
done
"$WS" annotate bark-refine --only "$case" 2>&1 | grep -v Warning | tail -2 || { echo "REFINE FAILED $case"; exit 1; }
"$PY" ~/rv4/run/rv_apply.py "$i" || { echo "APPLY FAILED $case"; exit 1; }
"$PY" ~/rv4/run/insect_check.py "$case"
python3 -c "import json; d=json.load(open('data/annotation/cases/$case/pins.json')); r=d['pins']; print('PINS $case', len(r), 'ok', sum(x['ok'] for x in r), 'by rules', sum(x['ok_by_rules'] for x in r))" 2>/dev/null || echo "PINS $case none"
echo "== done $case $(date)"
