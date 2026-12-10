#!/bin/bash
# Round 5 (2026-11-14): one log per task, a node to itself. Back up (once), bark-refine where the log has new bark or
# wood drawings (REFINE, comma list), rebuild (crack mouths, pins last), insect check, pin summary.
#   CASES=DUB_4,DUB_2 REFINE=DUB_4,DUB_2 sbatch --array=0-1 rv8_log.sh      (CASES=all: the 31 logs)
#SBATCH --job-name=rv8-log
#SBATCH --partition=cpu
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --exclusive
#SBATCH --output=/home/morgaoli/rv8/logs/%x_%A_%a.log
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd ~/wood-defect-seg
export WOODSEG_DATA_ROOT=$PWD/data OMP_NUM_THREADS=4 MPLBACKEND=Agg PYTHONPATH=$HOME/rv8/code/src
PY=$(poetry env info -p)/bin/python; WS=$(dirname "$PY")/wood-seg
i=$SLURM_ARRAY_TASK_ID
if [ "${CASES:-all}" = all ]; then
  case=$(python3 -c "import os; r='data/annotation/cases'; print(sorted(d for d in os.listdir(r) if os.path.exists(f'{r}/{d}/meta.json'))[$i])")
else
  case=$(echo "$CASES" | tr ',' '\n' | sed -n "$((i+1))p")
fi
[ -n "$case" ] || { echo "no case at $i in CASES=${CASES:-all}"; exit 1; }
echo "== $case $(date)"
bash ~/rv8/run/rv8_backup.sh "$case" || exit 1
if echo ",${REFINE:-}," | grep -q ",$case,"; then
  "$WS" annotate bark-refine --only "$case" 2>&1 | grep -v Warning | tail -1 | cut -c1-400 || { echo "REFINE FAILED $case"; exit 1; }
fi
"$PY" ~/rv8/run/rv8_apply.py "$case" || { echo "APPLY FAILED $case"; exit 1; }
"$PY" ~/rv8/run/insect_check.py "$case"
python3 -c "import json; d=json.load(open('data/annotation/cases/$case/pins.json')); r=d['pins']; print('PINS $case', len(r), 'ok', sum(x['ok'] for x in r), 'by rules', sum(x['ok_by_rules'] for x in r))" 2>/dev/null || echo "PINS $case none"
echo "== done $case $(date)"
