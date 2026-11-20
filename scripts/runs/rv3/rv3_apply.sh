#!/bin/bash
# Review 2 round 2, rerun after 9c18e08 (only a hole gets the void rim): rebuild (pins last), insect check. The refined
# bark layer is unchanged, so bark-refine does not run again.
#SBATCH --job-name=rv3-apply
#SBATCH --partition=cpu
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --exclusive
#SBATCH --array=0-30
#SBATCH --output=/home/morgaoli/rv3/logs/%x_%a.log
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd ~/wood-defect-seg
export WOODSEG_DATA_ROOT=$PWD/data OMP_NUM_THREADS=4 MPLBACKEND=Agg PYTHONPATH=$HOME/wood-defect-seg-review2/src
PY=$(poetry env info -p)/bin/python
i=$SLURM_ARRAY_TASK_ID
case=$(python3 -c "import os; r='data/annotation/cases'; print(sorted(d for d in os.listdir(r) if os.path.exists(f'{r}/{d}/meta.json'))[$i])")
echo "== $case $(date)"
"$PY" ~/rv3/run/rv_apply.py "$i" || { echo "APPLY FAILED $case"; exit 1; }
"$PY" ~/rv3/run/insect_check.py "$case"
python3 -c "import json; d=json.load(open('data/annotation/cases/$case/pins.json')); r=d['pins']; print('PINS $case', len(r), 'ok', sum(x['ok'] for x in r), 'by rules', sum(x['ok_by_rules'] for x in r))" 2>/dev/null || echo "PINS $case none"
python3 -c "import json; s=json.load(open('data/annotation/cases/$case/background.json'))['stats']; print('RIM $case', s['voids'].get('hole'), s['voids'].get('hole_rim'), 'grow', s['reconcile']['grow'])"
echo "== done $case $(date)"
