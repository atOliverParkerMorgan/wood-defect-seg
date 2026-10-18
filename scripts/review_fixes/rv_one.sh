#!/bin/bash
# One log (index $1): crack rerun on the logs with insect from the crack codes, then rebuild + diff.
set -uo pipefail
cd ~/wood-defect-seg
WS=$(dirname "$PY")/wood-seg
i=$1
case=$(python3 -c "import os; r='data/annotation/cases'; print(sorted(d for d in os.listdir(r) if os.path.exists(f'{r}/{d}/meta.json'))[$i])")
if [[ " DUB_14 DUB_16 DUB_17 DUB_18 DUB_20 DUB_22 DUB_23 DUB_36 DUB_40 " == *" $case "* ]]; then
  mkdir -p ~/review_fix/crack_before
  [ -d ~/review_fix/crack_before/$case ] || cp -a data/annotation/cases/$case/crack ~/review_fix/crack_before/$case
  "$WS" annotate crack --index "$i" || { echo "CRACK FAILED $case"; exit 1; }
  "$WS" annotate crack-apply --index "$i" --no-rebuild || { echo "CRACK-APPLY FAILED $case"; exit 1; }
fi
"$PY" ~/review_fix/rv_apply.py "$i" || { echo "APPLY FAILED $case"; exit 1; }
"$PY" ~/review_fix/insect_check.py "$case"
echo "== done $case"
