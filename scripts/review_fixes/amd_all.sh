#!/bin/bash
# Everything left of the review run on the single amd node, as ONE job (two jobs of the user on one node kill each
# other when one ends): logs in parallel with the gold chain, then renders, audit and QA.
#SBATCH --job-name=rv-amd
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
L=~/review_fix/logs/amd; mkdir -p $L ~/review_fix/qa
export L WS
echo "start $(date)"

gold() {
  seq 0 20 | xargs -P 3 -I{} sh -c '"$PY" ~/review_fix/gold_crack_v2.py {} > $L/goldcrack_{}.log 2>&1'
  rm -rf data/raw/labels_final_v2 data/annotation/final_gold_v2
  seq 0 20 | xargs -P 3 -I{} sh -c '"$WS" annotate final-gold --index {} --out data/raw/labels_final_v2 --report data/annotation/final_gold_v2 --gold-crack data/annotation/gold_crack_v2 > $L/goldbuild_{}.log 2>&1'
  seq 0 20 | xargs -P 3 -I{} sh -c '"$WS" annotate final-score --index {} --final data/raw/labels_final_v2 --out data/annotation/final_gold_v2 > $L/goldscore_{}.log 2>&1'
  "$WS" annotate final-score-report --out data/annotation/final_gold_v2 > $L/goldreport.log 2>&1
  echo "gold done $(date)"
}
logs() {
  seq 0 30 | xargs -P 9 -I{} sh -c 'bash ~/review_fix/rv_one.sh {} > $L/log_{}.log 2>&1'
  echo "logs done $(date)"
}
gold & G=$!
logs & Lg=$!
wait $G $Lg

# renders, audit, QA
seq 0 51 | xargs -P 12 -I{} sh -c '"$PY" ~/review_fix/review_render.py {} > $L/render_{}.log 2>&1'
echo "renders done $(date)"
seq 0 30 | xargs -P 12 -I{} sh -c '"$PY" ~/review_fix/audit.py components {} > $L/auditc_{}.log 2>&1'
"$PY" ~/review_fix/audit.py sample > $L/audit_sample.log 2>&1
seq 0 30 | xargs -P 12 -I{} sh -c '"$PY" ~/review_fix/audit.py render {} > $L/auditr_{}.log 2>&1'
echo "audit done $(date)"
export FINAL_RUN_HOME=$HOME/review_fix GOLD_FINAL=data/raw/labels_final_v2 GOLD_PREV=data/raw/labels_final GOLD_CRACK=data/annotation/gold_crack_v2
seq 0 30 | xargs -P 12 -I{} sh -c '"$PY" ~/review_fix/qa_log.py log {} > $L/qa_log_{}.log 2>&1'
seq 0 20 | xargs -P 12 -I{} sh -c '"$PY" ~/review_fix/qa_log.py gold {} > $L/qa_gold_{}.log 2>&1'
python3 ~/review_fix/qa_summary.py > $L/qa_summary.log 2>&1
"$PY" ~/review_fix/human_diff.py $(python3 -c "import os; r='data/annotation/cases'; print(' '.join(sorted(d for d in os.listdir(r) if os.path.exists(f'{r}/{d}/meta.json'))))") > $L/human_diff.log 2>&1
echo "all done $(date)"
