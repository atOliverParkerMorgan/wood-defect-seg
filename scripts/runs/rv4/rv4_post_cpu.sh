#!/bin/bash
# Review 2 round 3: renders for the page (before = the 2026-10-27 release), each log's pins.json for the page, before/after
# sheets of the new pins and of the changes away from pins, QA. ONE job on an exclusive cpu node (the amd node was taken, 2026-10-29); 4 at a time fits 60G.
#SBATCH --job-name=rv4-post
#SBATCH --partition=cpu
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=36
#SBATCH --exclusive
#SBATCH --mem=60G
#SBATCH --output=/home/morgaoli/rv4/logs/%x_%j.log
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd ~/wood-defect-seg
export WOODSEG_DATA_ROOT=$PWD/data OMP_NUM_THREADS=2 MPLBACKEND=Agg PYTHONPATH=$HOME/wood-defect-seg-review2/src
export PY=$(poetry env info -p)/bin/python
export L=~/rv4/logs/post R=~/rv4/run
mkdir -p $L
LOGS=$(python3 -c "import os; r='data/annotation/cases'; print(' '.join(sorted(d for d in os.listdir(r) if os.path.exists(f'{r}/{d}/meta.json'))))")
rm -rf ~/rv4/page
seq 0 51 | xargs -P 4 -I{} sh -c 'REVIEW_REPO=$HOME/wood-defect-seg REVIEW_OUT=$HOME/rv4/page REVIEW_BEFORE=data/release/final_labels_2026-10-27 REVIEW_GOLD_NEW=data/raw/labels_final_v5 "$PY" $HOME/wood-defect-seg-review2/scripts/review2/render.py {} > $L/render_{}.log 2>&1'
echo "renders done $(date)"
mkdir -p ~/rv4/page/pins
for c in $LOGS; do cp -p data/annotation/cases/$c/pins.json ~/rv4/page/pins/$c.json 2>/dev/null; done
rm -rf ~/rv4/after
"$PY" $R/after_sheet.py ~/rv4/after pins DUB_2 DUB_4 DUB_10 DUB_13 DUB_14 DUB_15 DUB_16 > $L/after_pins.log 2>&1
for c in DUB_14 DUB_16 DUB_4 DUB_2 DUB_17 DUB_22 DUB_29 DUB_9; do echo $c; done | xargs -P 3 -I{} sh -c '"$PY" $R/after_sheet.py ~/rv4/after changes {} > $L/after_changes_{}.log 2>&1'
echo "sheets done $(date)"
export FINAL_RUN_HOME=$HOME/rv4 GOLD_FINAL=data/raw/labels_final_v5 GOLD_PREV=data/raw/labels_final_v4 GOLD_CRACK=data/annotation/gold_crack_v3
seq 0 30 | xargs -P 4 -I{} sh -c '"$PY" $R/qa_log.py log {} > $L/qa_log_{}.log 2>&1'
seq 0 20 | xargs -P 4 -I{} sh -c '"$PY" $R/qa_log.py gold {} > $L/qa_gold_{}.log 2>&1'
python3 $R/qa_summary.py > $L/qa_summary.log 2>&1
"$PY" $R/human_diff.py $LOGS > $L/human_diff.log 2>&1
echo "all done $(date)"
