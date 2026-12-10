#!/bin/bash
# Review 2 (2026-10-26): the whole rebuild as ONE job on the single amd node (two jobs of the user on one node kill each
# other when one ends). Bark trim, crack reruns on the split-section logs, gold crack v3, 31 logs, gold v3 + scores,
# page renders, QA. Code: ~/wood-defect-seg-review2 (branch review-2); data: ~/wood-defect-seg.
#SBATCH --job-name=rv2-run
#SBATCH --partition=amd
#SBATCH --time=2-00:00:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=450G
#SBATCH --output=/home/morgaoli/rv2/logs/%x_%j.log
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd ~/wood-defect-seg
export WOODSEG_DATA_ROOT=$PWD/data OMP_NUM_THREADS=2 MPLBACKEND=Agg PYTHONPATH=$HOME/wood-defect-seg-review2/src
export PY=$(poetry env info -p)/bin/python
export WS=$(dirname "$PY")/wood-seg
export L=~/rv2/logs/run R=~/rv2/run
mkdir -p $L ~/rv2/qa ~/rv2/final_before ~/rv2/crack_before
LOGS=$(python3 -c "import os; r='data/annotation/cases'; print(' '.join(sorted(d for d in os.listdir(r) if os.path.exists(f'{r}/{d}/meta.json'))))")
echo "start $(date)"

# 1. bark trim (logs, gold parts): layer_trim.nii.gz next to the approved layer
seq 0 30 | xargs -P 12 -I{} sh -c '"$WS" annotate bark-trim --index {} > $L/trim_{}.log 2>&1'
seq 0 20 | xargs -P 12 -I{} sh -c '"$WS" annotate bark-trim --gold --index {} > $L/trimg_{}.log 2>&1'
echo "trim done $(date)"

# 2. crack redraw again where a split section had made the crack Background (census 2026-10-25), and gold crack v3
crack_one() {
  c=$1
  [ -d ~/rv2/crack_before/$c ] || cp -a data/annotation/cases/$c/crack ~/rv2/crack_before/$c
  "$WS" annotate crack --only $c > $L/crack_$c.log 2>&1 && "$WS" annotate crack-apply --only $c --no-rebuild >> $L/crack_$c.log 2>&1 || echo "CRACK FAILED $c"
}
export -f crack_one
echo DUB_13 DUB_16 DUB_18 DUB_27 DUB_36 | tr ' ' '\n' | xargs -P 5 -I{} bash -c 'crack_one {}' &
CR=$!
seq 0 20 | xargs -P 6 -I{} sh -c '"$PY" $R/gold_crack_v3.py {} > $L/goldcrack_{}.log 2>&1'
wait $CR
echo "crack done $(date)"

# 3. the 31 logs (backup of the 2026-10-19 labels in ~/rv2/final_before) and the gold parts, in parallel
logs() {
  seq 0 30 | xargs -P 9 -I{} sh -c '"$PY" $R/rv_apply.py {} > $L/apply_{}.log 2>&1 || echo "APPLY FAILED {}"'
  for c in $LOGS; do "$PY" $R/insect_check.py $c > $L/insect_$c.log 2>&1; done
  echo "logs done $(date)"
}
gold() {
  rm -rf data/raw/labels_final_v3 data/annotation/final_gold_v3
  seq 0 20 | xargs -P 4 -I{} sh -c '"$WS" annotate final-gold --index {} --out data/raw/labels_final_v3 --report data/annotation/final_gold_v3 --gold-crack data/annotation/gold_crack_v3 > $L/goldbuild_{}.log 2>&1'
  seq 0 20 | xargs -P 4 -I{} sh -c '"$WS" annotate final-score --index {} --final data/raw/labels_final_v3 --out data/annotation/final_gold_v3 > $L/goldscore_{}.log 2>&1'
  "$WS" annotate final-score-report --out data/annotation/final_gold_v3 > $L/goldreport.log 2>&1
  echo "gold done $(date)"
}
logs & A=$!
gold & B=$!
wait $A $B

# 4. renders for the new review page (before = the 2026-10-19 release)
seq 0 51 | xargs -P 12 -I{} sh -c 'REVIEW_REPO=$HOME/wood-defect-seg REVIEW_OUT=$HOME/rv2/page REVIEW_BEFORE=data/release/final_labels_2026-10-19 REVIEW_GOLD_NEW=data/raw/labels_final_v3 "$PY" $HOME/wood-defect-seg-review2/scripts/review2/render.py {} > $L/render_{}.log 2>&1'
echo "renders done $(date)"

# 5. QA
export FINAL_RUN_HOME=$HOME/rv2 GOLD_FINAL=data/raw/labels_final_v3 GOLD_PREV=data/raw/labels_final_v2 GOLD_CRACK=data/annotation/gold_crack_v3
seq 0 30 | xargs -P 12 -I{} sh -c '"$PY" $R/qa_log.py log {} > $L/qa_log_{}.log 2>&1'
seq 0 20 | xargs -P 12 -I{} sh -c '"$PY" $R/qa_log.py gold {} > $L/qa_gold_{}.log 2>&1'
python3 $R/qa_summary.py > $L/qa_summary.log 2>&1
"$PY" $R/human_diff.py $LOGS > $L/human_diff.log 2>&1
echo "all done $(date)"
