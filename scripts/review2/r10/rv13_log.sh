#!/bin/bash
# Round 10 (2026-12-02): one log per task, a node to itself. Back up (once), bark-refine where REFINE lists the log
# (comma list), rebuild (pins last), insect check, pin summary, bark coverage of the new labels.
#   CASES=DUB_18,DUB_13 REFINE=DUB_18,DUB_13 sbatch --array=0-1 rv13_log.sh      (CASES=all: the 31 logs)
#SBATCH --job-name=rv13-log
#SBATCH --partition=cpu
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --exclusive
#SBATCH --output=/home/morgaoli/rv13/logs/%x_%A_%a.log
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd ~/wood-defect-seg
CODE=${CODE:-$HOME/rv13/code}
export WOODSEG_DATA_ROOT=$PWD/data OMP_NUM_THREADS=4 MPLBACKEND=Agg PYTHONPATH=$CODE/src RUN_HOME=rv13
PY=$(poetry env info -p)/bin/python; WS=$(dirname "$PY")/wood-seg
R=$CODE/scripts/review2/r10; R9=$CODE/scripts/review2/r9
i=$SLURM_ARRAY_TASK_ID
if [ "${CASES:-all}" = all ]; then
  case=$(python3 -c "import os; r='data/annotation/cases'; print(sorted(d for d in os.listdir(r) if os.path.exists(f'{r}/{d}/meta.json'))[$i])")
else
  case=$(echo "$CASES" | tr ',:+' '\n\n\n' | sed -n "$((i+1))p")
fi
[ -n "$case" ] || { echo "no case at $i in CASES=${CASES:-all}"; exit 1; }
echo "== $case $(date) code $CODE"
bash $R/rv13_backup.sh "$case" || exit 1
if echo ",${REFINE:-}," | tr ':+' ',,' | grep -q ",$case,"; then
  "$WS" annotate bark-refine --only "$case" 2>&1 | grep -v Warning | tail -1 | cut -c1-600 || { echo "REFINE FAILED $case"; exit 1; }
fi
"$PY" $R/rv13_apply.py "$case" || { echo "APPLY FAILED $case"; exit 1; }
"$PY" $R9/insect_check.py "$case"
python3 -c "import json; d=json.load(open('data/annotation/cases/$case/pins.json')); r=d['pins']; print('PINS $case', len(r), 'ok', sum(x['ok'] for x in r), 'by rules', sum(x['ok_by_rules'] for x in r))" 2>/dev/null || echo "PINS $case none"
mkdir -p ~/rv13/cov/new_in && ln -sf $PWD/data/annotation/cases/$case/final/$case.nii.gz ~/rv13/cov/new_in/$case.nii.gz
"$PY" $CODE/scripts/review2/bark_coverage.py ~/rv13/cov/new_in ~/rv13/cov/new "$case"
echo "== done $case $(date)"
