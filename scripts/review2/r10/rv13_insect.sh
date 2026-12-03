#!/bin/bash
# Round 10 (2026-12-02): rv13_log.sh ran insect_check.py without RUN_HOME, so the rebuilt logs were checked against the
# 2026-11-26 labels and written to round 9's ~/rv12/qa, and ~/rv13/qa kept the files of the first build. Redo both:
# ~/rv13/qa from the final labels against ~/rv13/final_before (the 2026-12-01 release), ~/rv12/qa from the 2026-12-01
# release against ~/rv12/final_before (checked against that release's provenance/qa_summary.json), then the QA summary.
#SBATCH --job-name=rv13-insect
#SBATCH --partition=cpu
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=36
#SBATCH --exclusive
#SBATCH --mem=60G
#SBATCH --output=/home/morgaoli/rv13/logs/%x_%j.log
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd ~/wood-defect-seg
CODE=${CODE:-$HOME/rv13/code_q}
export WOODSEG_DATA_ROOT=$PWD/data OMP_NUM_THREADS=2 PYTHONPATH=$CODE/src CODE
export PY=$(poetry env info -p)/bin/python
REL12=data/release/final_labels_2026-12-01
LOGS=$(python3 -c "import os; r='data/annotation/cases'; print(' '.join(sorted(d for d in os.listdir(r) if os.path.exists(f'{r}/{d}/meta.json'))))")
echo "codes changed since the 2026-12-01 release:"; find data/annotation/cases/*/crack/codes.nii.gz -newer $REL12/SHA256SUMS
echo $LOGS | tr ' ' '\n' | xargs -P 6 -I{} sh -c 'RUN_HOME=rv13 "$PY" $CODE/scripts/review2/r9/insect_check.py {} > /dev/null || echo "FAILED rv13 {}"'
echo $LOGS | tr ' ' '\n' | xargs -P 6 -I{} sh -c "RUN_HOME=rv12 INSECT_AFTER=$REL12/logs \"\$PY\" \$CODE/scripts/review2/r9/insect_check.py {} > /dev/null || echo 'FAILED rv12 {}'"
python3 - "$REL12/provenance/qa_summary.json" <<'PY'
import json, sys, os
ref = json.load(open(sys.argv[1]))["logs"]
bad = 0
for n, row in sorted(ref.items()):
    want = row.get("insect") or {}
    got = json.load(open(os.path.expanduser(f"~/rv12/qa/{n}.insect.json")))
    diff = {k: (v, got.get(k)) for k, v in want.items() if got.get(k) != v}
    if diff: bad += 1; print("rv12 restore differs", n, diff)
print("rv12 restore:", len(ref) - bad, "of", len(ref), "logs match the 2026-12-01 release's qa_summary")
PY
FINAL_RUN_HOME=$HOME/rv13 python3 $CODE/scripts/final_labels/qa_summary.py > ~/rv13/logs/post36/qa_summary2.log 2>&1
head -1 ~/rv13/logs/post36/qa_summary2.log | cut -c1-300
echo "all done $(date)"
