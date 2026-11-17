#!/bin/bash
# Rebuild one log (index $1) with the current code and check its insect damage; no crack rerun.
set -uo pipefail
cd ~/wood-defect-seg
i=$1
case=$(python3 -c "import os; r='data/annotation/cases'; print(sorted(d for d in os.listdir(r) if os.path.exists(f'{r}/{d}/meta.json'))[$i])")
"$PY" ~/review_fix/rv_apply.py "$i" || { echo "APPLY FAILED $case"; exit 1; }
"$PY" ~/review_fix/insect_check.py "$case"
echo "== done $case"
