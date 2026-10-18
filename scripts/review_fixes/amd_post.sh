#!/bin/bash
# After the rot-rule fix (f784b5d): rebuild the logs where the void step called air rot under the old rule, the
# gold chain again (build + score), then renders, audit, QA, human diff and the crack review page. One job.
#SBATCH --job-name=rv-post
#SBATCH --partition=amd
#SBATCH --time=14:00:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=420G
#SBATCH --output=/home/morgaoli/review_fix/logs/%x_%j.log
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd ~/wood-defect-seg
export WOODSEG_DATA_ROOT=$PWD/data OMP_NUM_THREADS=2 MPLBACKEND=Agg PYTHONPATH=$HOME/wood-defect-seg-review/src
export PY=$(poetry env info -p)/bin/python
WS=$(dirname "$PY")/wood-seg
L=~/review_fix/logs/post; mkdir -p $L
export L WS
echo "start $(date)"
# logs whose background.json says the void step made rot of air (kind 'rot' > 0) and no rulings explain it all
IDX=$(python3 - <<'PY'
import json, os
r = "data/annotation/cases"
names = sorted(d for d in os.listdir(r) if os.path.exists(f"{r}/{d}/meta.json"))
out = []
for i, n in enumerate(names):
    try:
        v = json.load(open(f"{r}/{n}/background.json"))["stats"].get("voids", {})
    except Exception:
        continue
    if v.get("rot", 0) or v.get("hollow_knot", 0):
        out.append(str(i))
print(" ".join(out))
PY
)
echo "rebuild logs: $IDX"
gold() {
  rm -rf data/raw/labels_final_v2 data/annotation/final_gold_v2
  seq 0 20 | xargs -P 4 -I{} sh -c '"$WS" annotate final-gold --index {} --out data/raw/labels_final_v2 --report data/annotation/final_gold_v2 --gold-crack data/annotation/gold_crack_v2 > $L/goldbuild_{}.log 2>&1'
  seq 0 20 | xargs -P 4 -I{} sh -c '"$WS" annotate final-score --index {} --final data/raw/labels_final_v2 --out data/annotation/final_gold_v2 > $L/goldscore_{}.log 2>&1'
  "$WS" annotate final-score-report --out data/annotation/final_gold_v2 > $L/goldreport.log 2>&1
  echo "gold done $(date)"
}
logs() {
  for i in $IDX; do echo $i; done | xargs -P 8 -I{} sh -c 'bash ~/review_fix/rv_rebuild_one.sh {} > $L/log_{}.log 2>&1'
  echo "logs done $(date)"
}
gold & G=$!
logs & Lg=$!
wait $G $Lg
seq 0 51 | xargs -P 12 -I{} sh -c '"$PY" ~/review_fix/review_render.py {} > $L/render_{}.log 2>&1'
echo "renders done $(date)"
rm -rf ~/review_fix/audit
seq 0 30 | xargs -P 12 -I{} sh -c '"$PY" ~/review_fix/audit.py components {} > $L/auditc_{}.log 2>&1'
"$PY" ~/review_fix/audit.py sample > $L/audit_sample.log 2>&1
seq 0 30 | xargs -P 12 -I{} sh -c '"$PY" ~/review_fix/audit.py render {} > $L/auditr_{}.log 2>&1'
echo "audit done $(date)"
export FINAL_RUN_HOME=$HOME/review_fix GOLD_FINAL=data/raw/labels_final_v2 GOLD_PREV=data/raw/labels_final GOLD_CRACK=data/annotation/gold_crack_v2
seq 0 30 | xargs -P 12 -I{} sh -c '"$PY" ~/review_fix/qa_log.py log {} > $L/qa_log_{}.log 2>&1'
seq 0 20 | xargs -P 12 -I{} sh -c '"$PY" ~/review_fix/qa_log.py gold {} > $L/qa_gold_{}.log 2>&1'
python3 ~/review_fix/qa_summary.py > $L/qa_summary.log 2>&1
"$PY" ~/review_fix/human_diff.py $(python3 -c "import os; r='data/annotation/cases'; print(' '.join(sorted(d for d in os.listdir(r) if os.path.exists(f'{r}/{d}/meta.json'))))") > $L/human_diff.log 2>&1
"$WS" annotate crack-report > $L/crack_report.log 2>&1
echo "all done $(date)"
