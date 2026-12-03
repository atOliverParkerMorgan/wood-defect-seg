#!/bin/bash
# Round 9 (2026-12-01), after the rebuilt logs (rv12_log.sh): page renders (new = the case labels, before = the release
# of 2026-11-26, gold v10), each log's pins.json for the page, QA of all 31 logs and 21 gold parts. One exclusive node.
# Logs not rebuilt this round are byte-identical to the 2026-11-26 release: their "before" is a hard link to it.
#SBATCH --job-name=rv12-post
#SBATCH --partition=cpu
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=36
#SBATCH --exclusive
#SBATCH --mem=60G
#SBATCH --output=/home/morgaoli/rv12/logs/%x_%j.log
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd ~/wood-defect-seg
CODE=${CODE:-$HOME/rv12/code_e}
export WOODSEG_DATA_ROOT=$PWD/data OMP_NUM_THREADS=2 MPLBACKEND=Agg PYTHONPATH=$CODE/src CODE RUN_HOME=rv12
export PY=$(poetry env info -p)/bin/python
export L=~/rv12/logs/post R=~/rv4/run
mkdir -p $L ~/rv12/final_before
LOGS=$(python3 -c "import os; r='data/annotation/cases'; print(' '.join(sorted(d for d in os.listdir(r) if os.path.exists(f'{r}/{d}/meta.json'))))")
for c in $LOGS; do [ -e ~/rv12/final_before/$c.nii.gz ] || ln data/release/final_labels_2026-11-26/logs/$c.nii.gz ~/rv12/final_before/$c.nii.gz; done
# insect checks a log task could not write (round 9: r9/numbers.py shadowed the stdlib for a while)
for c in $LOGS; do [ -e ~/rv12/qa/$c.insect.json ] || "$PY" $CODE/scripts/review2/r9/insect_check.py $c > $L/insect_$c.log 2>&1; done
rm -rf ~/rv12/page; mkdir -p ~/rv12/page/pins
seq 0 51 | xargs -P 4 -I{} sh -c 'REVIEW_REPO=$HOME/wood-defect-seg REVIEW_OUT=$HOME/rv12/page REVIEW_BEFORE=data/release/final_labels_2026-11-26 REVIEW_GOLD_NEW=data/raw/labels_final_v10 "$PY" $CODE/scripts/review2/render.py {} > $L/render_{}.log 2>&1'
echo "renders done $(date)"; grep -l Traceback $L/render_*.log
for c in $LOGS; do cp -p data/annotation/cases/$c/pins.json ~/rv12/page/pins/$c.json 2>/dev/null; done
export FINAL_RUN_HOME=$HOME/rv12 GOLD_FINAL=data/raw/labels_final_v10 GOLD_PREV=data/raw/labels_final_v10 GOLD_CRACK=data/annotation/gold_crack_v3
mkdir -p ~/rv12/qa ~/rv12/overview
seq 0 30 | xargs -P 4 -I{} sh -c '"$PY" $R/qa_log.py log {} > $L/qa_log_{}.log 2>&1'
seq 0 20 | xargs -P 4 -I{} sh -c '"$PY" $R/qa_log.py gold {} > $L/qa_gold_{}.log 2>&1'
python3 $R/qa_summary.py > $L/qa_summary.log 2>&1
"$PY" $R/human_diff.py $LOGS > $L/human_diff.log 2>&1
"$PY" $CODE/scripts/review2/r9/pins_cmp.py > ~/rv12/pins_cmp.txt 2>&1
echo "all done $(date)"
