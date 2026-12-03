#!/bin/bash
# Round 10 (2026-12-02), after the final run of all logs (rv13_log.sh): page renders (new = the case labels, before =
# the release of 2026-12-01, gold v10), each log's pins.json for the page, QA of the 31 logs and 21 gold parts, the pin
# regression and the per-log audit on the new labels, the change spots for the page, bark coverage. One exclusive node.
#SBATCH --job-name=rv13-post
#SBATCH --partition=cpu
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=36
#SBATCH --exclusive
#SBATCH --mem=60G
#SBATCH --output=/home/morgaoli/rv13/logs/%x_%j.log
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd ~/wood-defect-seg
CODE=${CODE:-$HOME/rv13/code_i}
export WOODSEG_DATA_ROOT=$PWD/data OMP_NUM_THREADS=2 MPLBACKEND=Agg PYTHONPATH=$CODE/src CODE RUN_HOME=rv13
export REL=data/release/final_labels_2026-12-01/logs
export PY=$(poetry env info -p)/bin/python
export L=~/rv13/logs/post R=~/rv4/run
mkdir -p $L ~/rv13/final_before
LOGS=$(python3 -c "import os; r='data/annotation/cases'; print(' '.join(sorted(d for d in os.listdir(r) if os.path.exists(f'{r}/{d}/meta.json'))))")
for c in $LOGS; do [ -e ~/rv13/qa/$c.insect.json ] || "$PY" $CODE/scripts/review2/r9/insect_check.py $c > $L/insect_$c.log 2>&1; done
rm -rf ~/rv13/page; mkdir -p ~/rv13/page/pins
seq 0 51 | xargs -P 4 -I{} sh -c 'REVIEW_REPO=$HOME/wood-defect-seg REVIEW_OUT=$HOME/rv13/page REVIEW_BEFORE=data/release/final_labels_2026-12-01 REVIEW_GOLD_NEW=data/raw/labels_final_v10 "$PY" $CODE/scripts/review2/render.py {} > $L/render_{}.log 2>&1'
echo "renders done $(date)"; grep -l Traceback $L/render_*.log
for c in $LOGS; do cp -p data/annotation/cases/$c/pins.json ~/rv13/page/pins/$c.json 2>/dev/null; done
export FINAL_RUN_HOME=$HOME/rv13 GOLD_FINAL=data/raw/labels_final_v10 GOLD_PREV=data/raw/labels_final_v10 GOLD_CRACK=data/annotation/gold_crack_v3
mkdir -p ~/rv13/qa ~/rv13/overview
seq 0 30 | xargs -P 4 -I{} sh -c '"$PY" $R/qa_log.py log {} > $L/qa_log_{}.log 2>&1'
seq 0 20 | xargs -P 4 -I{} sh -c '"$PY" $R/qa_log.py gold {} > $L/qa_gold_{}.log 2>&1'
python3 $CODE/scripts/final_labels/qa_summary.py > $L/qa_summary.log 2>&1
"$PY" $R/human_diff.py $LOGS > $L/human_diff.log 2>&1
"$PY" $CODE/scripts/review2/r9/pins_cmp.py > ~/rv13/pins_cmp.txt 2>&1
"$PY" $CODE/scripts/review2/r9/pin_regress.py ~/rv13/pin_regress.json $LOGS > $L/pinreg.log 2>&1
"$PY" $CODE/scripts/review2/r9/change_spots.py ~/rv13/spots.json $LOGS > $L/spots.log 2>&1
mkdir -p ~/rv13/audit_new ~/rv13/cov/new_in
for c in $LOGS; do echo "$PY $CODE/scripts/review2/audit_logs.py data/annotation/cases/$c/final/$c.nii.gz $c ~/rv13/audit_new > $L/audit_$c.log 2>&1"; done | xargs -P 6 -I{} sh -c '{}'
for c in $LOGS; do ln -sf $PWD/data/annotation/cases/$c/final/$c.nii.gz ~/rv13/cov/new_in/$c.nii.gz; done
"$PY" $CODE/scripts/review2/bark_coverage.py ~/rv13/cov/new_in ~/rv13/cov/new $LOGS > $L/cov.log 2>&1
grep -l Traceback $L/*.log
echo "all done $(date)"
